"""Interactive mode (`aria-stt` in a terminal) driven with scripted keys and a fake microphone; plus keys,
microphone-change detection and settings."""

from __future__ import annotations

import io
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from rich.console import Console

from aria_stt.dsp import SR
from aria_stt.interactive import Choice, Session, ask_path, path_entries, select
from aria_stt.microphone import InputDevice, Microphone
from aria_stt.settings import Settings
from aria_stt.terminal import parse_keys

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "runs" / "v2_emformer"
CLIP = REPO_ROOT / "data" / "bench" / "audio" / "minds14_test_0000039.flac"
HAS_ASSETS = (MODEL_DIR / "model_stream_int8.onnx").exists() and (MODEL_DIR / "model_int8.onnx").exists()
HAS_ASSETS = HAS_ASSETS and CLIP.exists() and (MODEL_DIR / "lexicon_2gram.tsv.gz").exists()
needs_assets = pytest.mark.skipif(not HAS_ASSETS, reason="needs the v2 model files and the benchmark clips")

DEVICES = [InputDevice(0, "Built-in Microphone", True), InputDevice(1, "iPhone Microphone", False)]


class Keys:
    """Scripted keys. A callable step waits until it returns True; running out of keys is an error."""

    def __init__(self, *steps: str | Callable[[], bool]) -> None:
        self.steps = list(steps)

    def read(self, timeout: float = 0.0) -> str | None:
        assert self.steps, "ran out of scripted keys"
        step = self.steps[0]
        if callable(step):
            if step():
                self.steps.pop(0)
            else:
                time.sleep(0.01)
            return None
        self.steps.pop(0)
        return step


class FakeMic:
    """Plays `audio` at 8× real time, then silence; after the audio, reports one device change."""

    def __init__(self, device: InputDevice | None, audio: np.ndarray) -> None:
        self.device, self.audio = device, audio
        self.pos, self.t0, self.switched = 0, 0.0, False
        self.name = device.name if device else DEVICES[1].name

    def start(self) -> FakeMic:
        self.t0 = time.monotonic()
        return self

    def stop(self) -> None:
        pass

    def read(self, timeout: float = 0.1) -> np.ndarray | None:
        if self.pos + 1280 > (time.monotonic() - self.t0) * SR * 8:
            time.sleep(0.005)
            return None
        chunk = self.audio[self.pos : self.pos + 1280]
        self.pos += 1280
        return np.pad(chunk, (0, 1280 - len(chunk)))

    def changed(self) -> bool:
        return not self.switched and self.pos > len(self.audio) + SR

    def reopen(self) -> str:
        self.switched, self.name = True, DEVICES[0].name
        return self.name


def _console() -> tuple[Console, io.StringIO]:
    out = io.StringIO()
    return Console(file=out, force_terminal=True, width=100, color_system=None, highlight=False), out


def _session(tmp_path: Path, keys: Keys, settings: Settings, audio: np.ndarray | None = None) -> tuple[Session, io.StringIO]:
    from aria_stt.hub import ModelStore

    ui, out = _console()
    audio = audio if audio is not None else np.random.default_rng(0).normal(0, 0.01, SR).astype(np.float32)
    session = Session(
        ui,
        keys,
        ModelStore(MODEL_DIR),
        settings,
        settings_file=tmp_path / "settings.json",
        mic_factory=lambda device: FakeMic(device, audio),
        list_inputs=lambda refresh=False: DEVICES,
        cwd=tmp_path,
    )
    return session, out


@pytest.fixture
def clipboard(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Never touch the real clipboard from tests."""
    copied: list[str] = []

    def fake_copy(text: str) -> bool:
        copied.append(text)
        return True

    monkeypatch.setattr("aria_stt.cli.copy_to_clipboard", fake_copy)
    monkeypatch.setattr("aria_stt.interactive.copy_to_clipboard", fake_copy)
    return copied


# ---------------------------------------------------------------------------
# Keys, menus, paths
# ---------------------------------------------------------------------------


def test_parse_keys() -> None:
    assert parse_keys("\x1b[A\x1b[B\x1b[C\x1b[D") == ["up", "down", "right", "left"]
    assert parse_keys("\x1bOA\x1b[3~\x1b[1;5C") == ["up", "delete", "right"]
    assert parse_keys("\x1b") == ["esc"]
    assert parse_keys("ciao è\r\t\x7f\x15") == ["c", "i", "a", "o", " ", "è", "enter", "tab", "backspace", "ctrl+u"]


def test_select_moves_wraps_and_cancels() -> None:
    ui, _ = _console()
    choices = [Choice("a", "A"), Choice("b", "B"), Choice("c", "C")]
    assert select(ui, Keys("down", "down", "enter"), choices).key == "c"
    assert select(ui, Keys("up", "enter"), choices).key == "c"  # wraps around
    assert select(ui, Keys("2", "enter"), choices).key == "b"
    assert select(ui, Keys("x", "esc"), choices) is None
    assert select(ui, Keys("r"), choices, extra_keys=("r",)).key == "key:r"


def test_path_suggestions_and_picking(tmp_path: Path) -> None:
    (tmp_path / "lezione.wav").write_bytes(b"")
    (tmp_path / "lettura.flac").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("not audio")
    (tmp_path / ".hidden.wav").write_bytes(b"")
    (tmp_path / "registrazioni").mkdir()
    (tmp_path / "registrazioni" / "chiamata.mp3").write_bytes(b"")

    labels = [e.label for e in path_entries("", tmp_path)]
    assert labels == ["this folder", "lettura.flac", "lezione.wav", "registrazioni/"]
    assert [e.label for e in path_entries("lez", tmp_path)] == ["lezione.wav"]
    assert [e.label for e in path_entries("zione", tmp_path)] == ["lezione.wav"]  # falls back to "contains"
    assert [e.label for e in path_entries("registrazioni/", tmp_path)] == ["all of registrazioni/", "chiamata.mp3"]
    assert [e.label for e in path_entries("'lettura.flac' ", tmp_path)] == ["lettura.flac"]  # dropped from Finder

    ui, _ = _console()
    assert ask_path(ui, Keys("l", "e", "z", "enter"), tmp_path) == [tmp_path / "lezione.wav"]
    assert ask_path(ui, Keys("enter"), tmp_path) == [tmp_path / "lettura.flac", tmp_path / "lezione.wav"]
    # Enter on a folder opens it; then its first entry is "all of registrazioni/"
    assert ask_path(ui, Keys("r", "enter", "enter"), tmp_path) == [tmp_path / "registrazioni" / "chiamata.mp3"]
    assert ask_path(ui, Keys("r", "tab", "down", "enter"), tmp_path) == [tmp_path / "registrazioni" / "chiamata.mp3"]
    assert ask_path(ui, Keys("x", "esc"), tmp_path) is None


# ---------------------------------------------------------------------------
# The session
# ---------------------------------------------------------------------------


@needs_assets
def test_dictate_follows_a_microphone_change_and_copies(tmp_path: Path, clipboard: list[str]) -> None:
    import soundfile as sf

    clip, _ = sf.read(CLIP, dtype="float32")
    audio = np.concatenate([np.zeros(SR // 2, np.float32), clip, np.zeros(SR * 3 // 2, np.float32)])
    out_holder: list[io.StringIO] = []
    keys = Keys("enter", lambda: "microphone: Built-in Microphone" in out_holder[0].getvalue(), "esc", "esc")
    session, out = _session(tmp_path, keys, Settings(lm="2gram"), audio=audio)
    out_holder.append(out)
    assert session.run() == 0
    text = out.getvalue()
    assert "Dictate" in text and "iPhone Microphone" in text
    assert clipboard and "denaro" in clipboard[-1] and "conto" in clipboard[-1]
    assert "copied to the clipboard" in text


@needs_assets
def test_microphone_and_language_model_choices_are_remembered(tmp_path: Path) -> None:
    keys = Keys(
        "down", "down", "enter",  # Microphone
        "down", "down", "enter",  # iPhone Microphone (after "System default")
        "down", "enter",  # Language model
        "up", "enter",  # light → 2gram
        "esc",
    )
    session, out = _session(tmp_path, keys, Settings(lm="light"))
    if session.lm != "light":
        pytest.skip("needs KenLM")
    session.run()
    assert json.loads((tmp_path / "settings.json").read_text()) == {"microphone": "iPhone Microphone", "lm": "2gram"}
    assert "Microphone: iPhone Microphone" in out.getvalue()


@needs_assets
def test_transcribe_then_copy_and_save_subtitles(tmp_path: Path, clipboard: list[str]) -> None:
    shutil.copy(CLIP, tmp_path / "call.flac")
    keys = Keys(
        "down", "enter",  # Transcribe
        "c", "a", "enter",  # call.flac
        "enter",  # Copy the text
        "down", "enter",  # Save as .srt (the cursor moved on to .txt)
        "esc", "esc",
    )
    session, out = _session(tmp_path, keys, Settings(lm="2gram"))
    session.run()
    assert "denaro" in out.getvalue()
    assert "denaro" in clipboard[-1]
    srt = (tmp_path / "call.srt").read_text()
    assert srt.startswith("1\n00:00:") and "denaro" in srt
    assert not (tmp_path / "call.txt").exists()


# ---------------------------------------------------------------------------
# Microphone changes, settings, entry point
# ---------------------------------------------------------------------------


def test_microphone_change_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeCoreAudio:
        def __init__(self) -> None:
            self.default = "iPhone Microphone"
            self.names = {"Built-in Microphone", "iPhone Microphone"}

        def default_input(self) -> str:
            return self.default

        def device_names(self) -> set[str]:
            return self.names

    ca = FakeCoreAudio()
    monkeypatch.setattr("aria_stt.microphone.coreaudio", lambda: ca)

    chosen = Microphone(DEVICES[1])
    chosen._stream = object()  # pretend it is open
    chosen.last_audio = time.monotonic()
    assert not chosen.changed()
    ca.names = {"Built-in Microphone"}  # the iPhone went away
    assert chosen.changed()

    following = Microphone(None)
    following._stream = object()
    following._name = "iPhone Microphone"
    following.last_audio = time.monotonic()
    assert not following.changed()
    ca.default = "Built-in Microphone"  # macOS moved the default input
    assert following.changed()

    silent = Microphone(DEVICES[0])
    silent._stream = object()
    silent.last_audio = time.monotonic() - 5  # no audio for 5 s
    assert silent.changed()


def test_settings_roundtrip_and_bad_files(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "settings.json"
    assert Settings.load(path) == Settings()
    Settings(microphone="iPhone Microphone", lm="light").save(path)
    assert Settings.load(path) == Settings(microphone="iPhone Microphone", lm="light")
    path.write_text('{"lm": "max", "unknown": 1}')
    assert Settings.load(path) == Settings(lm="max")
    path.write_text("{broken")
    assert Settings.load(path) == Settings()


def test_no_command_outside_a_terminal_prints_the_overview(capsys: pytest.CaptureFixture[str]) -> None:
    from aria_stt.cli import main

    assert main([]) == 0
    assert "aria-stt live" in capsys.readouterr().out
