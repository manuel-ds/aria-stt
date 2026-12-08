"""Torch-free audio front-end: audio loading, log-Mel features and the live microphone chain.

Everything the command line needs at inference time lives here, in plain numpy, so that installing
`aria-stt` does not pull in PyTorch. The training code in `audio.py` re-exports these same objects,
and `tests/test_runtime.py` checks that the numpy log-Mel matches the PyTorch one used in training.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
N_FFT = 512
WIN_LENGTH = 400  # 25 ms at 16 kHz
HOP_LENGTH = 160  # 10 ms at 16 kHz
N_MELS = 80
F_MIN = 0.0
F_MAX = 8000.0


def resample(x: np.ndarray, orig_sr: int, target_sr: int = SR) -> np.ndarray:
    """Anti-aliased FFT resampler (mono float32)."""
    x = np.asarray(x, dtype=np.float32)
    if orig_sr == target_sr or x.size == 0:
        return x.copy()
    new_len = max(1, round(len(x) * target_sr / orig_sr))
    spec = np.fft.rfft(x)
    new_spec = np.zeros(new_len // 2 + 1, dtype=spec.dtype)
    k = min(len(spec), len(new_spec))
    new_spec[:k] = spec[:k]
    y = np.fft.irfft(new_spec, n=new_len) * (new_len / len(x))
    return y.astype(np.float32)


def read_audio(path: str | Path, target_sr: int = SR) -> np.ndarray:
    """Reads any audio file supported by soundfile, converts to mono float32 at `target_sr`."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != target_sr:
        x = resample(x, sr, target_sr)
    return x


class AudioLoadError(RuntimeError):
    """Raised when a file can be read neither by soundfile nor by ffmpeg."""


def load_audio(path: str | Path, target_sr: int = SR) -> np.ndarray:
    """Like `read_audio`, with an ffmpeg fallback for formats libsndfile can't open (m4a, aac, mp4, webm…)."""
    try:
        return read_audio(path, target_sr)
    except (sf.LibsndfileError, RuntimeError, TypeError) as exc:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise AudioLoadError(
                f"can't read {Path(path).name}: this format needs ffmpeg (https://ffmpeg.org) to be installed"
            ) from exc
        cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(target_sr), "-"]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0:
            msg = proc.stderr.decode("utf-8", "replace").strip().splitlines()
            raise AudioLoadError(f"can't read {Path(path).name}: {msg[-1] if msg else 'ffmpeg failed'}") from exc
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()


# ---------------------------------------------------------------------------
# Log-Mel spectrogram
# ---------------------------------------------------------------------------


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank_np(
    sr: int = SR,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
) -> np.ndarray:
    """Triangular Mel filterbank with Slaney area normalization: shape [n_fft // 2 + 1, n_mels], float32."""
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    mel_points = np.linspace(_hz_to_mel(np.array(f_min)), _hz_to_mel(np.array(f_max)), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)

    fb = np.zeros((n_freqs, n_mels), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        up = (freqs - left) / max(center - left, 1e-12)
        down = (right - freqs) / max(right - center, 1e-12)
        tri = np.maximum(0.0, np.minimum(up, down))
        # Slaney area normalization keeps energy scale roughly flat across frequency bands
        enorm = 2.0 / max(right - left, 1e-12)
        fb[:, m] = tri * enorm
    return fb.astype(np.float32)


class LogMel:
    """Numpy twin of `audio.LogMelSpectrogram` (same STFT, filterbank, log and global normalization).

    Returns `[T, n_mels]` float32 frames for one mono waveform. Long inputs are processed in blocks so a
    one-hour file never materializes a one-hour STFT matrix.
    """

    def __init__(
        self,
        mean: np.ndarray | float = -6.0,
        std: np.ndarray | float = 2.5,
        pad_mode: str = "constant",
        n_fft: int = N_FFT,
        win_length: int = WIN_LENGTH,
        hop_length: int = HOP_LENGTH,
        n_mels: int = N_MELS,
    ) -> None:
        if pad_mode not in ("constant", "reflect"):
            raise ValueError(f"unsupported pad_mode {pad_mode!r}")
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.pad_mode = pad_mode
        # torch.hann_window is periodic and torch.stft centers a short window inside n_fft
        k = np.arange(win_length, dtype=np.float64)
        hann = 0.5 - 0.5 * np.cos(2.0 * math.pi * k / win_length)
        window = np.zeros(n_fft, dtype=np.float64)
        left = (n_fft - win_length) // 2
        window[left : left + win_length] = hann.astype(np.float32)
        self.window = window
        self.fb = mel_filterbank_np(SR, n_fft, n_mels).astype(np.float64)
        self.mean = np.broadcast_to(np.asarray(mean, dtype=np.float32), (n_mels,)).copy()
        self.std = np.maximum(np.broadcast_to(np.asarray(std, dtype=np.float32), (n_mels,)), 1e-3).astype(np.float32)

    @classmethod
    def from_stats_file(cls, path: str | Path, pad_mode: str = "constant") -> LogMel:
        import json

        stats = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(np.asarray(stats["mean"]), np.asarray(stats["std"]), pad_mode=pad_mode)

    def frames(self, x: np.ndarray) -> np.ndarray:
        """Normalized log-Mel of already-padded samples, no centering: `(len(x) - n_fft) // hop + 1` frames."""
        x = np.asarray(x, dtype=np.float32)
        if x.size < self.n_fft:
            return np.zeros((0, self.n_mels), dtype=np.float32)
        n = (x.size - self.n_fft) // self.hop_length + 1
        out = np.empty((n, self.n_mels), dtype=np.float32)
        block = 2048
        view = np.lib.stride_tricks.sliding_window_view(x, self.n_fft)[:: self.hop_length]
        for s in range(0, n, block):
            fr = view[s : s + block].astype(np.float64) * self.window
            spec = np.fft.rfft(fr, axis=-1)
            power = spec.real**2 + spec.imag**2
            mel = power @ self.fb
            out[s : s + block] = np.log(np.maximum(mel, 1e-5)).astype(np.float32)
        return (out - self.mean) / self.std

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        """Offline features of a whole clip (matches `torch.stft(center=True, pad_mode=...)`)."""
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        pad = self.n_fft // 2
        if wav.size == 0:
            return np.zeros((0, self.n_mels), dtype=np.float32)
        mode = "reflect" if self.pad_mode == "reflect" and wav.size > pad else "constant"
        return self.frames(np.pad(wav, (pad, pad), mode=mode))


class StreamingLogMelNp:
    """Numpy twin of `audio.StreamingLogMel`: push PCM chunks, get the 10 ms frames that are complete.

    Frames are identical to the offline `center=True, pad_mode="constant"` features of the whole signal.
    """

    def __init__(self, mel: LogMel) -> None:
        self.mel = mel
        self.half_fft = mel.n_fft // 2
        self._buf = np.zeros(self.half_fft, dtype=np.float32)

    def reset(self) -> None:
        self._buf = np.zeros(self.half_fft, dtype=np.float32)

    def push(self, pcm_chunk: np.ndarray) -> np.ndarray:
        chunk = np.asarray(pcm_chunk, dtype=np.float32).reshape(-1)
        if chunk.size > 0:
            self._buf = np.concatenate([self._buf, chunk])
        if self._buf.size < self.mel.n_fft:
            return np.zeros((0, self.mel.n_mels), dtype=np.float32)
        n_frames = (self._buf.size - self.mel.n_fft) // self.mel.hop_length + 1
        end = (n_frames - 1) * self.mel.hop_length + self.mel.n_fft
        frames = self.mel.frames(self._buf[:end])
        self._buf = self._buf[n_frames * self.mel.hop_length :]
        return frames

    def flush(self) -> np.ndarray:
        frames = self.push(np.zeros(self.half_fft, dtype=np.float32))
        self.reset()
        return frames


# ---------------------------------------------------------------------------
# Live microphone chain: high-pass, soft AGC and voice activity detection
# ---------------------------------------------------------------------------


def _soft_limit(x: np.ndarray, knee: float = 0.85, ceiling: float = 0.99) -> np.ndarray:
    """Linear below `knee`, smooth tanh compression above `knee` so output never hard-clips."""
    ax = np.abs(x)
    headroom = max(ceiling - knee, 1e-3)
    over = np.maximum(ax - knee, 0.0)
    limited = np.where(ax <= knee, ax, knee + headroom * np.tanh(over / headroom))
    return (np.sign(x) * limited).astype(np.float32)


class LiveAudioConditioner:
    """Stateful streaming microphone front-end: 70 Hz RC high-pass + speech-gated soft AGC.

    - Removes DC offset, 50/60 Hz hum, desk thumps, and breath pops with zero boundary clicks.
    - Gently normalizes quiet or loud microphones toward `target_rms` *only* during active speech,
      so room silence is never amplified into false triggers.
    """

    def __init__(
        self,
        sr: int = SR,
        cutoff_hz: float = 70.0,
        target_rms: float = 0.08,
        min_gain: float = 0.5,
        max_gain: float = 4.0,
        enable_agc: bool = True,
    ) -> None:
        self.sr = sr
        self.cutoff_hz = cutoff_hz
        self.alpha = float(1.0 / (1.0 + 2.0 * math.pi * cutoff_hz / sr)) if cutoff_hz > 0.0 else 1.0
        self.target_rms = target_rms
        self.min_gain = min_gain
        self.max_gain = max_gain
        self.enable_agc = enable_agc
        self._lpf_state: float | None = None
        self.gain: float = 1.0

    def reset(self) -> None:
        self._lpf_state = None
        self.gain = 1.0

    def highpass(self, chunk: np.ndarray) -> np.ndarray:
        """Exact stateful 1st-order RC high-pass filter via fast FFT linear convolution."""
        x = np.asarray(chunk, dtype=np.float64)
        n = x.size
        if n == 0 or self.cutoff_hz <= 0.0:
            return x.astype(np.float32)

        # Initialize LPF state to first sample to prevent a turn-on transient on DC-biased mics
        s0 = float(x[0]) if self._lpf_state is None else self._lpf_state
        a = self.alpha
        powers = a ** np.arange(n, dtype=np.float64)

        # Exact linear convolution of (1 - a) * x with h[k] = a^k (zero-padded to avoid wrap-around)
        n_fft = 1 << (2 * n - 1).bit_length()
        conv = np.fft.irfft(
            np.fft.rfft((1.0 - a) * x, n=n_fft) * np.fft.rfft(powers, n=n_fft),
            n=n_fft,
        )[:n]
        lpf = s0 * (a * powers) + conv
        self._lpf_state = float(lpf[-1])
        return (x - lpf).astype(np.float32)

    def apply_agc(self, chunk: np.ndarray, is_speech: bool) -> np.ndarray:
        """Applies speech-gated soft gain leveling and soft peak limiting."""
        x = np.asarray(chunk, dtype=np.float32)
        if x.size == 0:
            return x
        if self.enable_agc and is_speech:
            rms = float(np.sqrt(np.mean(x * x)))
            if rms > 1e-4:
                desired = min(self.max_gain, max(self.min_gain, self.target_rms / rms))
                # Faster attack when turning down loud audio, smoother release when boosting quiet speech
                rate = 0.28 if desired < self.gain else 0.14
                self.gain = (1.0 - rate) * self.gain + rate * desired
        return _soft_limit(x * self.gain)


class AdaptiveVAD:
    """Speech-band (300-3400 Hz) energy VAD with adaptive room-noise floor and hysteresis."""

    def __init__(
        self,
        sr: int = SR,
        min_rms: float = 0.006,
        trigger_snr: float = 2.8,
        hold_snr: float = 2.0,
        low_hz: float = 300.0,
        high_hz: float = 3400.0,
        noise_ema: float = 0.06,
    ) -> None:
        self.sr = sr
        self.min_rms = min_rms
        self.trigger_snr = trigger_snr
        self.hold_snr = hold_snr
        self.low_hz = low_hz
        self.high_hz = high_hz
        self.noise_ema = noise_ema
        self.noise_floor: float | None = None
        self.active: bool = False

    def reset(self) -> None:
        self.noise_floor = None
        self.active = False

    def speech_band_rms(self, chunk: np.ndarray) -> float:
        x = np.asarray(chunk, dtype=np.float32)
        n = x.size
        if n == 0:
            return 0.0
        # Hann window prevents low-frequency rumble from leaking sidelobes into 300-3400 Hz
        win = np.hanning(n).astype(np.float32)
        win_norm = float(np.sqrt(np.mean(win * win))) + 1e-8
        spec = np.fft.rfft(x * win)
        freqs = np.fft.rfftfreq(n, d=1.0 / self.sr)
        mask = (freqs >= self.low_hz) & (freqs <= self.high_hz)
        if not np.any(mask):
            return float(np.sqrt(np.mean(x * x)))
        # Parseval scaling for one-sided rfft (non-DC/non-Nyquist bins carry 2x power)
        power = (spec.real[mask] ** 2 + spec.imag[mask] ** 2) * 2.0
        return float(np.sqrt(np.sum(power) / (n * n)) / win_norm)

    def update(self, chunk: np.ndarray) -> tuple[bool, float]:
        """Updates VAD state on a high-passed chunk and returns `(is_speech, speech_rms)`."""
        s_rms = self.speech_band_rms(chunk)
        if self.noise_floor is None:
            self.noise_floor = min(0.02, max(0.0005, s_rms))

        trig = max(self.min_rms, self.noise_floor * self.trigger_snr)
        hold = max(self.min_rms * 0.65, self.noise_floor * self.hold_snr)

        if self.active:
            is_speech = s_rms >= hold
        else:
            is_speech = s_rms >= trig

        self.active = is_speech
        if not is_speech:
            # Adapt noise floor slowly during non-speech (and quickly downward if room quiets)
            rate = 0.15 if s_rms < self.noise_floor else self.noise_ema
            self.noise_floor = min(0.04, max(0.0005, (1.0 - rate) * self.noise_floor + rate * s_rms))

        return is_speech, s_rms
