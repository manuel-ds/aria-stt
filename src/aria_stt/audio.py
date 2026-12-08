"""Audio I/O, log-Mel spectrogram (16 kHz, 80 bands, 10 ms hop), SpecAugment, and mic augmentation.

Everything in LogMelSpectrogram is pure PyTorch (no librosa/torchaudio) so it exports cleanly to
ONNX and produces identical features in Python and in the browser.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn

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


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    sr: int = SR,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
) -> torch.Tensor:
    """Triangular Mel filterbank with Slaney area normalization: shape [n_fft // 2 + 1, n_mels]."""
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
    return torch.from_numpy(fb.astype(np.float32))


class LogMelSpectrogram(nn.Module):
    """Computes normalized 80-band log-Mel spectrograms at 10 ms hop using fixed global statistics.

    Using fixed global mean/std (rather than per-utterance normalization) ensures that a short word
    surrounded by 3 seconds of microphone silence produces the exact same features as a tightly
    trimmed clip.
    """

    def __init__(
        self,
        sr: int = SR,
        n_fft: int = N_FFT,
        win_length: int = WIN_LENGTH,
        hop_length: int = HOP_LENGTH,
        n_mels: int = N_MELS,
        f_min: float = F_MIN,
        f_max: float = F_MAX,
        mean: float = -6.0,
        std: float = 2.5,
        center: bool = True,
        pad_mode: str = "reflect",
    ):
        super().__init__()
        self.sr = sr
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.center = center
        self.pad_mode = pad_mode
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        self.register_buffer("mel_fb", mel_filterbank(sr, n_fft, n_mels, f_min, f_max), persistent=False)
        self.register_buffer("mel_mean", torch.full((n_mels,), mean, dtype=torch.float32))
        self.register_buffer("mel_std", torch.full((n_mels,), std, dtype=torch.float32))

    def set_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mel_mean.copy_(mean.to(self.mel_mean.device, dtype=torch.float32))
        self.mel_std.copy_(std.clamp_min(1e-3).to(self.mel_std.device, dtype=torch.float32))

    def frame_lengths(self, wav_lengths: torch.Tensor) -> torch.Tensor:
        """Exact number of Mel frames produced for each waveform length."""
        if self.center:
            return torch.div(wav_lengths, self.hop_length, rounding_mode="floor") + 1
        return torch.div((wav_lengths - self.n_fft).clamp_min(0), self.hop_length, rounding_mode="floor") + 1

    def forward(
        self, wav: torch.Tensor, wav_lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """wav: [B, N] float32 -> (mel [B, T, n_mels], mel_lengths [B])."""
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav_lengths is None:
            wav_lengths = torch.full((wav.shape[0],), wav.shape[1], device=wav.device, dtype=torch.long)

        spec = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=self.center,
            pad_mode=self.pad_mode,
            return_complex=True,
        )
        power = spec.real.square() + spec.imag.square()  # [B, F, T]
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb)  # [B, T, n_mels]
        log_mel = torch.log(mel.clamp_min(1e-5))
        norm = (log_mel - self.mel_mean) / self.mel_std
        mel_lengths = self.frame_lengths(wav_lengths).clamp(max=norm.shape[1])

        # Zero out padding frames so they never leak noise into convolutions
        t_idx = torch.arange(norm.shape[1], device=norm.device).unsqueeze(0)
        valid = t_idx < mel_lengths.unsqueeze(1)
        norm = norm * valid.unsqueeze(-1)
        return norm, mel_lengths


class StreamingLogMel:
    """Overlap-buffered streaming log-Mel extractor matching offline `center=True, pad_mode='constant'` STFT.

    Feeds arbitrary PCM chunks (`push`) without boundary reflection artifacts and emits exact 10 ms Mel frames
    as soon as their 512-sample STFT window is complete (only 256 samples = 16 ms lookahead).
    """

    def __init__(self, mel_fn: LogMelSpectrogram) -> None:
        self.mel_fn = mel_fn
        self.n_fft = mel_fn.n_fft
        self.hop_length = mel_fn.hop_length
        self.half_fft = mel_fn.n_fft // 2
        self._buf = np.zeros(self.half_fft, dtype=np.float32)

    def reset(self) -> None:
        self._buf = np.zeros(self.half_fft, dtype=np.float32)

    @torch.inference_mode()
    def _compute_frames(self, pcm: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(pcm).unsqueeze(0).to(self.mel_fn.window.device)
        spec = torch.stft(
            t,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.mel_fn.win_length,
            window=self.mel_fn.window,
            center=False,
            return_complex=True,
        )
        power = spec.real.square() + spec.imag.square()
        mel = torch.matmul(power.transpose(1, 2), self.mel_fn.mel_fb)
        log_mel = torch.log(mel.clamp_min(1e-5))
        return (log_mel - self.mel_fn.mel_mean) / self.mel_fn.mel_std  # [1, T, n_mels]

    def push(self, pcm_chunk: np.ndarray) -> torch.Tensor:
        """Appends a mono float32 PCM chunk and returns `[1, T_new, n_mels]` completed Mel frames."""
        chunk = np.asarray(pcm_chunk, dtype=np.float32).reshape(-1)
        if chunk.size > 0:
            self._buf = np.concatenate([self._buf, chunk])
        if self._buf.size < self.n_fft:
            return torch.empty(1, 0, self.mel_fn.n_mels, device=self.mel_fn.window.device, dtype=torch.float32)
        n_frames = (self._buf.size - self.n_fft) // self.hop_length + 1
        end = (n_frames - 1) * self.hop_length + self.n_fft
        frames = self._compute_frames(self._buf[:end])
        self._buf = self._buf[n_frames * self.hop_length :]
        return frames

    def flush(self) -> torch.Tensor:
        """Pads `n_fft // 2` trailing zeros and emits the final frames (matches offline `center=True, pad_mode='constant'`)."""
        frames = self.push(np.zeros(self.half_fft, dtype=np.float32))
        self.reset()
        return frames


class SpecAugment(nn.Module):
    """Vectorized time and frequency masking on log-Mel spectrograms (Conformer-S / NeMo policy)."""

    def __init__(
        self,
        num_time_masks: int = 10,
        max_time_ratio: float = 0.05,
        max_time_frames: int = 100,
        num_freq_masks: int = 2,
        max_freq_bins: int = 27,
    ):
        super().__init__()
        self.num_time_masks = num_time_masks
        self.max_time_ratio = max_time_ratio
        self.max_time_frames = max_time_frames
        self.num_freq_masks = num_freq_masks
        self.max_freq_bins = max_freq_bins

    def forward(self, mel: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mel
        bsz, t_max, n_mels = mel.shape
        device = mel.device
        out = mel.clone()

        if self.num_time_masks > 0 and t_max > 1:
            max_w = (lengths.float() * self.max_time_ratio).clamp(min=1.0, max=float(self.max_time_frames))
            # Sample [B, M] widths and start positions entirely on-device (zero CPU-GPU syncs)
            widths = (torch.rand(bsz, self.num_time_masks, device=device) * (max_w.unsqueeze(1) + 1.0)).long()
            max_start = (lengths.unsqueeze(1) - widths).clamp_min(1)
            starts = (torch.rand(bsz, self.num_time_masks, device=device) * max_start.float()).long()
            ends = starts + widths
            t_grid = torch.arange(t_max, device=device)[None, None, :]  # [1, 1, T]
            t_mask = ((t_grid >= starts.unsqueeze(-1)) & (t_grid < ends.unsqueeze(-1))).any(dim=1)  # [B, T]
            out = out.masked_fill(t_mask.unsqueeze(-1), 0.0)

        if self.num_freq_masks > 0 and n_mels > 1:
            f_cap = min(self.max_freq_bins, n_mels - 1)
            f_widths = torch.randint(0, f_cap + 1, (bsz, self.num_freq_masks), device=device)
            f_max_start = (n_mels - f_widths).clamp_min(1)
            f_starts = (torch.rand(bsz, self.num_freq_masks, device=device) * f_max_start.float()).long()
            f_ends = f_starts + f_widths
            f_grid = torch.arange(n_mels, device=device)[None, None, :]  # [1, 1, F]
            f_mask = ((f_grid >= f_starts.unsqueeze(-1)) & (f_grid < f_ends.unsqueeze(-1))).any(dim=1)  # [B, F]
            out = out.masked_fill(f_mask.unsqueeze(1), 0.0)

        return out


def _bandpass_fft(x: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    """Smooth frequency-domain bandpass to simulate laptop, webcam, or phone microphones."""
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
    mask = np.ones_like(freqs, dtype=np.float32)
    if low_hz > 0:
        trans = max(40.0, low_hz * 0.35)
        ramp = np.clip((freqs - (low_hz - trans)) / (2.0 * trans), 0.0, 1.0)
        mask *= 0.5 - 0.5 * np.cos(math.pi * ramp)
    if high_hz < sr / 2.0:
        trans = max(200.0, (sr / 2.0 - high_hz) * 0.25)
        ramp = np.clip(((high_hz + trans) - freqs) / (2.0 * trans), 0.0, 1.0)
        mask *= 0.5 - 0.5 * np.cos(math.pi * ramp)
    return np.fft.irfft(spec * mask, n=len(x)).astype(np.float32)


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Cheap room-like 1/f noise fallback when no external noise clip is provided."""
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    noise = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    rms = float(np.sqrt(np.mean(noise**2)) + 1e-8)
    return noise / rms


def augment_waveform(
    wav: np.ndarray,
    sr: int = SR,
    rng: np.random.Generator | None = None,
    noise_clip: np.ndarray | None = None,
    p_speed: float = 0.5,
    p_bandpass: float = 0.35,
    p_noise: float = 0.5,
    p_pad: float = 0.5,
) -> np.ndarray:
    """Real-world microphone augmentation: speed, bandpass mic shaping, gain, noise, silence padding."""
    rng = rng or np.random.default_rng()
    x = np.asarray(wav, dtype=np.float32).copy()
    if x.size == 0:
        return x

    # 1. Speed perturbation (0.9x - 1.1x)
    if rng.random() < p_speed:
        rate = float(rng.choice([0.9, 0.95, 1.05, 1.1]))
        new_len = max(1, round(len(x) / rate))
        old_idx = np.linspace(0.0, len(x) - 1, new_len, dtype=np.float32)
        x = np.interp(old_idx, np.arange(len(x), dtype=np.float32), x).astype(np.float32)

    # 2. Random leading / trailing silence padding (teaches the model real pauses)
    if rng.random() < p_pad:
        lead = int(rng.uniform(0.0, 0.45) * sr)
        trail = int(rng.uniform(0.0, 0.45) * sr)
        x = np.pad(x, (lead, trail), mode="constant")

    # 3. Microphone frequency shaping (phone / laptop / webcam roll-off)
    if rng.random() < p_bandpass:
        low_hz = float(rng.uniform(80.0, 320.0))
        high_hz = float(rng.uniform(3400.0, 7600.0))
        x = _bandpass_fft(x, sr, low_hz, high_hz)

    # 4. Random microphone gain (-12 dB to +6 dB, roughly centered near clean speech)
    gain_db = float(rng.uniform(-12.0, 6.0))
    x = x * float(10.0 ** (gain_db / 20.0))

    # 5. Additive background noise at random SNR (6 - 26 dB)
    if rng.random() < p_noise:
        sig_rms = float(np.sqrt(np.mean(x**2)))
        if sig_rms > 1e-5:
            if noise_clip is not None and len(noise_clip) > 0:
                if len(noise_clip) < len(x):
                    reps = math.ceil(len(x) / len(noise_clip))
                    n = np.tile(noise_clip, reps)[: len(x)]
                else:
                    start = int(rng.integers(0, len(noise_clip) - len(x) + 1))
                    n = noise_clip[start : start + len(x)]
                n_rms = float(np.sqrt(np.mean(n**2)) + 1e-8)
                n = n / n_rms
            else:
                n = _pink_noise(len(x), rng)
            snr_db = float(rng.uniform(6.0, 26.0))
            noise_rms = sig_rms / float(10.0 ** (snr_db / 20.0))
            x = x + n * noise_rms

    return np.clip(x, -1.0, 1.0).astype(np.float32)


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
