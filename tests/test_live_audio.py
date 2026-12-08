"""Tests for streaming microphone conditioning (HPF, soft AGC), adaptive VAD, and CLI pre-roll."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from aria_stt.audio import SR, AdaptiveVAD, LiveAudioConditioner
from aria_stt.ctc import GreedyDecoder
from aria_stt.dsp import LogMel
from aria_stt.engine import LiveRecognizer, StreamState


def test_highpass_matches_exact_recurrence_and_is_chunk_invariant():
    rng = np.random.default_rng(42)
    x = (0.35 + 0.1 * rng.standard_normal(SR)).astype(np.float32)

    # Exact scalar recurrence reference: m[n] = a*m[n-1] + (1-a)*x[n], y[n] = x[n] - m[n]
    cond_ref = LiveAudioConditioner(cutoff_hz=70.0)
    a = cond_ref.alpha
    m = float(x[0])
    ref = np.empty_like(x, dtype=np.float64)
    for i, v in enumerate(x.astype(np.float64)):
        m = a * m + (1.0 - a) * v
        ref[i] = v - m

    # One-shot FFT-based highpass
    y_full = cond_ref.highpass(x)
    assert np.max(np.abs(y_full - ref.astype(np.float32))) < 1e-5

    # Chunked 80 ms streaming highpass must match one-shot identically
    cond_stream = LiveAudioConditioner(cutoff_hz=70.0)
    chunks = [cond_stream.highpass(x[i : i + 1280]) for i in range(0, len(x), 1280)]
    y_stream = np.concatenate(chunks)
    assert np.max(np.abs(y_stream - y_full)) < 1e-5


def test_highpass_removes_dc_and_hum_preserves_voice():
    t = np.arange(SR, dtype=np.float32) / SR
    dc_plus_hum = 0.4 + 0.2 * np.sin(2.0 * np.pi * 40.0 * t)
    voice_1khz = 0.1 * np.sin(2.0 * np.pi * 1000.0 * t)

    cond = LiveAudioConditioner(cutoff_hz=70.0)
    y_hum = cond.highpass(dc_plus_hum)
    assert abs(float(np.mean(y_hum[SR // 4 :]))) < 1e-3
    hum_rms = float(np.sqrt(np.mean(y_hum[SR // 4 :] ** 2)))
    assert hum_rms < 0.09  # > 50% attenuated at 40 Hz (raw sine RMS ~0.141)

    cond.reset()
    y_voice = cond.highpass(voice_1khz)
    in_rms = float(np.sqrt(np.mean(voice_1khz[SR // 4 :] ** 2)))
    out_rms = float(np.sqrt(np.mean(y_voice[SR // 4 :] ** 2)))
    assert out_rms / in_rms > 0.98


def test_soft_agc_speech_gated_and_never_clips():
    cond = LiveAudioConditioner(target_rms=0.08, min_gain=0.5, max_gain=4.0, enable_agc=True)
    quiet_room = np.full(1280, 0.0005, dtype=np.float32)

    # Silence must never change gain
    for _ in range(10):
        cond.apply_agc(quiet_room, is_speech=False)
    assert cond.gain == 1.0

    # Quiet speech should smoothly boost gain toward target_rms (clamped <= max_gain)
    t = np.arange(1280, dtype=np.float32) / SR
    quiet_speech = 0.02 * np.sin(2.0 * np.pi * 600.0 * t)  # RMS ~0.014
    for _ in range(25):
        out = cond.apply_agc(quiet_speech, is_speech=True)
    assert 2.5 < cond.gain <= 4.0
    assert float(np.sqrt(np.mean(out * out))) > 0.04

    # Sudden shout must be soft-limited strictly below 1.0
    shout = 1.8 * np.sin(2.0 * np.pi * 600.0 * t)
    out_shout = cond.apply_agc(shout, is_speech=True)
    assert float(np.max(np.abs(out_shout))) <= 0.995


def test_adaptive_vad_rejects_rumble_and_detects_speech_band():
    vad = AdaptiveVAD(min_rms=0.006)
    t = np.arange(1280, dtype=np.float32) / SR

    # Pure 40 Hz desk rumble (outside 300-3400 Hz speech band) must not trigger VAD
    rumble = 0.10 * np.sin(2.0 * np.pi * 40.0 * t)
    is_speech, s_rms = vad.update(rumble)
    assert not is_speech
    assert s_rms < 0.002

    # Steady room noise adapts noise_floor without triggering
    rng = np.random.default_rng(7)
    for _ in range(15):
        noise = (0.004 * rng.standard_normal(1280)).astype(np.float32)
        is_speech, _ = vad.update(noise)
        assert not is_speech

    # Speech-band tone clearly above noise floor triggers immediately
    voice = (0.04 * np.sin(2.0 * np.pi * 800.0 * t) + 0.004 * rng.standard_normal(1280)).astype(np.float32)
    is_speech, _ = vad.update(voice)
    assert is_speech


def test_live_recognizer_preroll_preserves_audio_before_vad_trigger():
    """LiveRecognizer feeds the 320 ms pre-roll into the streaming Mel before the onset chunk."""
    recorded_mels: list[np.ndarray] = []

    class _FakeInput:
        def __init__(self, name: str, shape: list[int], typ: str = "tensor(float)") -> None:
            self.name = name
            self.shape = shape
            self.type = typ

    class _FakeSession:
        def get_inputs(self):
            return [_FakeInput("mel_chunk", [1, 64, 80]), _FakeInput("cache_0", [1, 4, 8])]

        def run(self, _outputs, feed):
            recorded_mels.append(feed["mel_chunk"].copy())
            return [np.zeros((1, 6, 32), dtype=np.float32), np.zeros((1, 4, 8), dtype=np.float32)]

    fake_model = SimpleNamespace(stream=_FakeSession(), mel=LogMel(pad_mode="constant"), tokens=["<blank>"] * 32)
    fake_model.new_stream = lambda: StreamState(fake_model)  # type: ignore[arg-type]
    rec = LiveRecognizer(fake_model, GreedyDecoder(["<blank>"] * 32), pause_sec=0.85, pre_roll_sec=0.32)  # type: ignore[arg-type]

    t = np.arange(1280, dtype=np.float32) / SR
    # 5 quiet chunks (400 ms, pre-roll keeps the last 320 ms = 4 chunks)
    for _ in range(5):
        assert not rec.feed(np.zeros(1280, dtype=np.float32)).speaking
    # 4 voiced chunks (320 ms) -> with 320 ms pre-roll = 640 ms (>= 64 mel frames -> triggers 1 step)
    voiced = (0.08 * np.sin(2.0 * np.pi * 900.0 * t)).astype(np.float32)
    for _ in range(4):
        rec.feed(voiced)
    rec.finish()  # closes the utterance: pads the tail and runs the first real step

    # recorded_mels[0] is the warm-up; recorded_mels[1] is the first real chunk (pre-roll + onset)
    assert len(recorded_mels) >= 2
    first_real = recorded_mels[1][0]  # [64, 80]
    # Without pre-roll, 320 ms of voice alone is only ~32 mel frames (wouldn't reach 64 frames).
    # With it, the leading ~28 frames are quiet pre-roll and frames ~34..60 carry the voice.
    lead_peak = float(np.max(first_real[:20]))
    voice_peak = float(np.max(first_real[35:60]))
    assert voice_peak > lead_peak + 1.5
