"""Microphones: list them, open one by name, and notice when it changes or goes away.

`Microphone` delivers 80 ms chunks of 16 kHz mono float32 audio through a queue. `changed()` says when
the stream should be reopened:

- the device stopped sending audio (unplugged, iPhone disconnected);
- on macOS, the chosen device no longer exists, or, when following the system default, the default
  input moved to another device (macOS may keep the old stream alive on a different device, so silence
  alone does not reveal it). CoreAudio is asked directly, because PortAudio only sees the devices that
  existed when it started.

`reopen()` re-scans the hardware and opens the same device again if it is still there, else the default.
"""

from __future__ import annotations

import contextlib
import ctypes
import queue
import sys
import time
from ctypes import POINTER, byref, c_bool, c_char_p, c_int32, c_long, c_uint32, c_void_p
from dataclasses import dataclass
from functools import cache

import numpy as np

from aria_stt.dsp import SR

CHUNK = int(SR * 0.08)


@dataclass(frozen=True)
class InputDevice:
    index: int
    name: str
    is_default: bool


def list_inputs(refresh: bool = False) -> list[InputDevice]:
    """Input devices; `refresh=True` re-scans the hardware (only safe when no stream is open)."""
    import sounddevice as sd

    if refresh:
        sd._terminate()  # PortAudio only sees devices that existed when it was initialized
        sd._initialize()
    try:
        default = int(sd.default.device[0])
    except (TypeError, ValueError, IndexError):
        default = -1
    if default < 0:
        try:
            default = int(sd.query_devices(kind="input")["index"])
        except Exception:  # noqa: BLE001 - no input device at all
            default = -1
    return [
        InputDevice(i, d["name"], i == default)
        for i, d in enumerate(sd.query_devices())
        if d["max_input_channels"] > 0
    ]


def find_input(spec: str | int | None, devices: list[InputDevice] | None = None) -> InputDevice | None:
    """By index, exact name, or part of the name (case-insensitive). None/missing → None."""
    if spec is None or spec == "":
        return None
    devices = devices if devices is not None else list_inputs()
    if isinstance(spec, int) or str(spec).isdigit():
        return next((d for d in devices if d.index == int(spec)), None)
    exact = next((d for d in devices if d.name == spec), None)
    if exact is not None:
        return exact
    return next((d for d in devices if str(spec).lower() in d.name.lower()), None)


def default_input(devices: list[InputDevice] | None = None) -> InputDevice | None:
    devices = devices if devices is not None else list_inputs()
    return next((d for d in devices if d.is_default), devices[0] if devices else None)


# ---------------------------------------------------------------------------
# macOS: the live device list, straight from CoreAudio
# ---------------------------------------------------------------------------


class _Address(ctypes.Structure):
    _fields_ = [("selector", c_uint32), ("scope", c_uint32), ("element", c_uint32)]


def _fourcc(code: str) -> int:
    return int.from_bytes(code.encode("ascii"), "big")


class _CoreAudio:
    SYSTEM = 1  # kAudioObjectSystemObject
    UTF8 = 0x08000100  # kCFStringEncodingUTF8

    def __init__(self) -> None:
        ca = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        ca.AudioObjectGetPropertyData.argtypes = [
            c_uint32, POINTER(_Address), c_uint32, c_void_p, POINTER(c_uint32), c_void_p
        ]
        ca.AudioObjectGetPropertyData.restype = c_int32
        ca.AudioObjectGetPropertyDataSize.argtypes = [c_uint32, POINTER(_Address), c_uint32, c_void_p, POINTER(c_uint32)]
        ca.AudioObjectGetPropertyDataSize.restype = c_int32
        cf.CFStringGetCString.argtypes = [c_void_p, c_char_p, c_long, c_uint32]
        cf.CFStringGetCString.restype = c_bool
        cf.CFRelease.argtypes = [c_void_p]
        self.ca, self.cf = ca, cf

    def _get(self, obj: int, selector: str, out: ctypes._CData, size: int) -> bool:
        addr = _Address(_fourcc(selector), _fourcc("glob"), 0)
        n = c_uint32(size)
        return self.ca.AudioObjectGetPropertyData(obj, byref(addr), 0, None, byref(n), byref(out)) == 0

    def name(self, device: int) -> str | None:
        ref = c_void_p()
        if not self._get(device, "lnam", ref, ctypes.sizeof(ref)) or not ref.value:
            return None
        buf = ctypes.create_string_buffer(512)
        try:
            ok = self.cf.CFStringGetCString(ref, buf, len(buf), self.UTF8)
        finally:
            self.cf.CFRelease(ref)
        return buf.value.decode("utf-8", "replace") if ok else None

    def default_input(self) -> str | None:
        dev = c_uint32(0)
        return self.name(dev.value) if self._get(self.SYSTEM, "dIn ", dev, 4) and dev.value else None

    def device_names(self) -> set[str]:
        addr = _Address(_fourcc("dev#"), _fourcc("glob"), 0)
        size = c_uint32(0)
        if self.ca.AudioObjectGetPropertyDataSize(self.SYSTEM, byref(addr), 0, None, byref(size)) != 0:
            return set()
        ids = (c_uint32 * (size.value // 4))()
        if self.ca.AudioObjectGetPropertyData(self.SYSTEM, byref(addr), 0, None, byref(size), ids) != 0:
            return set()
        return {n for d in ids if (n := self.name(d))}


@cache
def coreaudio() -> _CoreAudio | None:
    if sys.platform != "darwin":
        return None
    try:
        return _CoreAudio()
    except (OSError, AttributeError):
        return None


# ---------------------------------------------------------------------------
# The stream
# ---------------------------------------------------------------------------


class Microphone:
    """An open input stream on one device (None = follow the system default)."""

    def __init__(self, device: InputDevice | None = None) -> None:
        self.device = device
        self._q: queue.Queue[np.ndarray] = queue.Queue()
        self._stream = None
        self._name = device.name if device is not None else ""
        self.last_audio = time.monotonic()

    @property
    def name(self) -> str:
        return self._name or "default microphone"

    def _callback(self, indata, frames, time_info, status) -> None:
        self._q.put(indata[:, 0].copy())

    def start(self) -> Microphone:
        import sounddevice as sd

        if self.device is None:
            ca = coreaudio()
            pa = default_input()
            self._name = (ca.default_input() if ca else None) or (pa.name if pa else "")
        self._stream = sd.InputStream(
            samplerate=SR,
            channels=1,
            dtype="float32",
            blocksize=CHUNK,
            device=self.device.index if self.device is not None else None,
            callback=self._callback,
        )
        self._stream.start()
        self.last_audio = time.monotonic()
        return self

    def stop(self) -> None:
        if self._stream is not None:
            with contextlib.suppress(Exception):  # the device may already be gone
                self._stream.stop()
                self._stream.close()
            self._stream = None
        while not self._q.empty():
            self._q.get_nowait()

    def read(self, timeout: float = 0.1) -> np.ndarray | None:
        try:
            chunk = self._q.get(timeout=timeout)
        except queue.Empty:
            return None
        self.last_audio = time.monotonic()
        return chunk

    def stalled(self, after: float = 2.0) -> bool:
        """True when no audio arrived for `after` seconds: the device has most likely disappeared."""
        return self._stream is not None and time.monotonic() - self.last_audio > after

    def changed(self) -> bool:
        """True when the stream should be reopened (device gone, or the system default moved)."""
        if self._stream is None:
            return False
        if self.stalled():
            return True
        ca = coreaudio()
        if ca is None:
            return False
        if self.device is not None:
            names = ca.device_names()
            return bool(names) and self.device.name not in names
        now = ca.default_input()
        return now is not None and bool(self._name) and now != self._name

    def reopen(self) -> str:
        """Closes, re-scans the hardware and reopens the same device if it still exists, else the default.

        Returns the name of the microphone now in use.
        """
        wanted = self.device.name if self.device is not None else None
        self.stop()
        devices = list_inputs(refresh=True)
        self.device = find_input(wanted, devices) if wanted else None
        if self.device is not None:
            self._name = self.device.name
        self.start()
        return self.name
