"""Tests for Mel spectrogram, global normalization, SpecAugment, and microphone augmentation."""

import numpy as np
import torch

from aria_stt.audio import (
    HOP_LENGTH,
    N_MELS,
    SR,
    LogMelSpectrogram,
    SpecAugment,
    augment_waveform,
    mel_filterbank,
    resample,
)


def test_mel_filterbank_shape_and_non_negative():
    fb = mel_filterbank()
    assert fb.shape == (257, N_MELS)
    assert float(fb.min()) >= 0.0
    assert float(fb.sum(dim=0).min()) > 0.0


def test_log_mel_shapes_and_padding_mask():
    mel_fn = LogMelSpectrogram()
    wav = torch.randn(2, SR * 2)  # 2 seconds
    lengths = torch.tensor([SR, SR * 2])
    mel, mel_lens = mel_fn(wav, lengths)
    assert mel.shape[0] == 2
    assert mel.shape[2] == N_MELS
    assert mel_lens[0].item() == SR // HOP_LENGTH + 1
    assert mel_lens[1].item() == (SR * 2) // HOP_LENGTH + 1
    # Padded tail of sample 0 must be strictly zero
    assert torch.all(mel[0, mel_lens[0] :, :] == 0.0)


def test_global_stats_invariant_to_trailing_silence():
    """With fixed global stats, appending 3s of silence does not shift the word's Mel features."""
    mel_fn = LogMelSpectrogram()
    rng = np.random.default_rng(0)
    word = torch.from_numpy(rng.standard_normal(SR).astype(np.float32) * 0.2)
    with_silence = torch.cat([word, torch.zeros(SR * 3)])
    m_short, _ = mel_fn(word.unsqueeze(0))
    m_long, _ = mel_fn(with_silence.unsqueeze(0))
    # Interior frames (away from right reflect-pad edge) must match closely
    diff = (m_short[0, :90] - m_long[0, :90]).abs().max().item()
    assert diff < 1e-5


def test_spec_augment_only_in_train_mode():
    aug = SpecAugment(num_time_masks=2, max_time_frames=20, num_freq_masks=2, max_freq_bins=10)
    mel = torch.ones(2, 100, N_MELS)
    lengths = torch.tensor([60, 100])
    aug.eval()
    assert torch.equal(aug(mel, lengths), mel)
    aug.train()
    torch.manual_seed(42)
    masked = aug(mel, lengths)
    assert not torch.equal(masked, mel)


def test_resample_and_mic_augmentation():
    t = np.arange(24000, dtype=np.float32) / 24000.0
    x24 = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    x16 = resample(x24, 24000, SR)
    assert len(x16) == SR
    assert np.isfinite(x16).all()

    aug = augment_waveform(x16, sr=SR, rng=np.random.default_rng(7), p_speed=1.0, p_bandpass=1.0, p_noise=1.0, p_pad=1.0)
    assert aug.dtype == np.float32
    assert aug.size > 0
    assert np.isfinite(aug).all()
    assert float(np.abs(aug).max()) <= 1.0
