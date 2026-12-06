"""Tests for FastConformer + Self-Conditioned InterCTC (shapes, masking, saving, CTC overfitting)."""

from pathlib import Path

import torch

from aria_stt.model import (
    AriaSTT,
    Config,
    count_parameters,
    load_model,
    save_model,
    subsampled_lengths,
)
from aria_stt.text import Tokenizer


def test_default_model_size_is_around_10m():
    model = AriaSTT(Config())
    n_params = count_parameters(model)
    # Default d_model=192, 12 layers, vocab=512 should be ~9-11M params (~10 MB int8)
    assert 8_000_000 <= n_params <= 12_000_000, f"Unexpected param count: {n_params:,}"


def test_subsampling_lengths_match_actual_tensor():
    cfg = Config(vocab_size=64, d_model=64, n_layers=2, n_heads=4, interctc_layers=())
    model = AriaSTT(cfg).eval()
    for t_mel in (17, 64, 100, 101, 255, 400):
        mel = torch.randn(1, t_mel, cfg.n_mels)
        lens = torch.tensor([t_mel])
        out = model(mel, lens)
        assert out["logits"].shape == (1, int(subsampled_lengths(lens).item()), cfg.vocab_size + 1)
        assert out["lengths"].item() == out["logits"].shape[1]


def test_padding_mask_invariance():
    """Appending right-padding with mel_lengths set must not alter valid output frames."""
    torch.manual_seed(0)
    cfg = Config(vocab_size=64, d_model=64, n_layers=4, n_heads=4, dropout=0.0, interctc_layers=(2,))
    model = AriaSTT(cfg).eval()

    mel_a = torch.randn(1, 64, cfg.n_mels)
    mel_padded = torch.cat([mel_a, torch.zeros(1, 32, cfg.n_mels)], dim=1)
    with torch.inference_mode():
        out_a = model(mel_a, torch.tensor([64]))
        out_p = model(mel_padded, torch.tensor([64]))

    t_valid = int(out_a["lengths"].item())
    assert out_p["lengths"].item() == t_valid
    # Every valid frame must be strictly invariant to right-padding
    max_diff = (out_a["logits"][0, :t_valid] - out_p["logits"][0, :t_valid]).abs().max().item()
    assert max_diff < 1e-4


def test_two_stage_phoneme_interctc_and_save_load(tmp_path: Path):
    cfg = Config(
        vocab_size=64,
        d_model=64,
        n_layers=6,
        n_heads=4,
        interctc_layers=(2, 4),
        phoneme_vocab_size=35,
    )
    model = AriaSTT(cfg)
    mel = torch.randn(2, 160, cfg.n_mels)
    mel_lens = torch.tensor([160, 120])
    targets = torch.tensor([1, 5, 8, 3, 2, 7, 4], dtype=torch.long)
    target_lens = torch.tensor([4, 3], dtype=torch.long)
    ph_targets = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.long)
    ph_lens = torch.tensor([5, 4], dtype=torch.long)

    loss, metrics = model.compute_loss(mel, mel_lens, targets, target_lens, ph_targets, ph_lens)
    assert torch.isfinite(loss)
    assert metrics["inter_ctc"] > 0.0
    loss.backward()

    ckpt = tmp_path / "aria_stt.safetensors"
    save_model(model, ckpt)
    reloaded = load_model(ckpt)
    with torch.inference_mode():
        a = model.eval()(mel, mel_lens)["logits"]
        b = reloaded(mel, mel_lens)["logits"]
    assert torch.allclose(a, b, atol=1e-6)


def test_phoneme_upsample_2x_and_legacy_config_compat():
    # Legacy best.json without `phoneme_upsample` must still load with default 1
    legacy = Config.from_dict({"vocab_size": 512, "phoneme_vocab_size": 51})
    assert legacy.phoneme_upsample == 1

    cfg = Config(
        vocab_size=64,
        d_model=64,
        n_layers=6,
        n_heads=4,
        interctc_layers=(2, 4),
        phoneme_vocab_size=35,
        phoneme_upsample=2,
    )
    model = AriaSTT(cfg)
    mel = torch.randn(2, 160, cfg.n_mels)
    mel_lens = torch.tensor([160, 120])
    out = model(mel, mel_lens)
    t_out = out["logits"].shape[1]
    _, p_logits, is_ph = out["inter_logits"][0]
    assert is_ph is True
    assert p_logits.shape == (2, 2 * t_out, 36)

    # 30 phonemes fit comfortably in 2 * 20 = 40 upsampled frames (impossible at 1x = 20 frames!)
    targets = torch.tensor([1, 5, 8, 3, 2, 7], dtype=torch.long)
    target_lens = torch.tensor([3, 3], dtype=torch.long)
    ph_targets = torch.arange(1, 31, dtype=torch.long).repeat(2)
    ph_lens = torch.tensor([30, 30], dtype=torch.long)
    loss, metrics = model.compute_loss(mel, mel_lens, targets, target_lens, ph_targets, ph_lens)
    assert torch.isfinite(loss)
    assert metrics["inter_ctc"] > 0.0
    loss.backward()


def test_dual_speed_encoder_shapes_padding_invariance_and_save_load(tmp_path: Path):
    """Dual-Speed (40ms layers 1..phoneme_layer -> 2x downsample -> 80ms deeper) preserves exact lengths & padding invariance."""
    torch.manual_seed(0)
    # Legacy best.json without `dual_speed` must default to False
    assert Config.from_dict({"vocab_size": 512}).dual_speed is False

    cfg = Config(
        vocab_size=64,
        d_model=64,
        n_layers=6,
        n_heads=4,
        dropout=0.0,
        interctc_layers=(2, 4),
        phoneme_vocab_size=35,
        dual_speed=True,
    )
    model = AriaSTT(cfg).eval()

    # Exact output lengths for even & odd mel lengths
    for t_mel in (17, 64, 100, 101, 255):
        mel = torch.randn(1, t_mel, cfg.n_mels)
        lens = torch.tensor([t_mel])
        out = model(mel, lens)
        assert out["logits"].shape == (1, int(subsampled_lengths(lens, stages=3).item()), cfg.vocab_size + 1)
        _, p_logits, is_ph = out["inter_logits"][0]
        assert is_ph is True
        assert p_logits.shape == (1, int(subsampled_lengths(lens, stages=2).item()), cfg.phoneme_vocab_size + 1)

    # Strict right-padding invariance across BOTH 40ms and 80ms stages (including odd 40ms length!)
    for t_mel in (64, 65, 100, 101):
        mel_a = torch.randn(1, t_mel, cfg.n_mels)
        mel_padded = torch.cat([mel_a, torch.zeros(1, 35, cfg.n_mels)], dim=1)
        with torch.inference_mode():
            out_a = model(mel_a, torch.tensor([t_mel]))
            out_p = model(mel_padded, torch.tensor([t_mel]))
        t_valid = int(out_a["lengths"].item())
        assert out_p["lengths"].item() == t_valid
        max_diff = (out_a["logits"][0, :t_valid] - out_p["logits"][0, :t_valid]).abs().max().item()
        assert max_diff < 1e-4, f"Padding leakage for t_mel={t_mel}: max_diff={max_diff}"

    # CR-CTC loss + backward + save/load roundtrip
    model.train()
    mel_a = torch.randn(2, 160, cfg.n_mels)
    mel_b = mel_a + 0.05 * torch.randn_like(mel_a)
    mel_lens = torch.tensor([160, 121])
    targets = torch.tensor([1, 5, 8, 3, 2, 7], dtype=torch.long)
    target_lens = torch.tensor([3, 3], dtype=torch.long)
    ph_targets = torch.arange(1, 29, dtype=torch.long).repeat(2)
    ph_lens = torch.tensor([28, 28], dtype=torch.long)

    loss, metrics = model.compute_cr_ctc_loss(
        mel_a, mel_b, mel_lens, targets, target_lens, ph_targets, ph_lens, cr_weight=0.2
    )
    assert torch.isfinite(loss)
    assert metrics["inter_ctc"] > 0.0
    assert metrics["cr_ctc"] > 0.0
    loss.backward()

    ckpt = tmp_path / "dual_speed.safetensors"
    save_model(model, ckpt)
    reloaded = load_model(ckpt)
    assert reloaded.c.dual_speed is True
    with torch.inference_mode():
        a = model.eval()(mel_a, mel_lens)["logits"]
        b = reloaded(mel_a, mel_lens)["logits"]
    assert torch.allclose(a, b, atol=1e-6)


def test_default_dual_speed_model_size_is_under_12m():
    model = AriaSTT(Config(vocab_size=1024, phoneme_vocab_size=51, dual_speed=True))
    n_params = count_parameters(model)
    assert 9_000_000 <= n_params <= 12_500_000, f"Unexpected dual-speed param count: {n_params:,}"


def test_ctc_overfit_sanity():
    """Tiny FastConformer + Self-Conditioned InterCTC must overfit 2 synthetic patterns to exact decode."""
    torch.manual_seed(0)
    tok = Tokenizer.train_char(["casa", "mare"])
    cfg = Config(vocab_size=tok.vocab_size, d_model=64, n_layers=4, n_heads=4, dropout=0.0, interctc_layers=(2,))
    model = AriaSTT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    # Two distinct fixed synthetic Mel patterns representing "casa" and "mare"
    mel = torch.randn(2, 96, cfg.n_mels)
    mel_lens = torch.tensor([96, 96])
    t1, t2 = tok.encode("casa"), tok.encode("mare")
    targets = torch.tensor(t1 + t2, dtype=torch.long)
    target_lens = torch.tensor([len(t1), len(t2)], dtype=torch.long)

    for _ in range(80):
        opt.zero_grad()
        loss, _ = model.compute_loss(mel, mel_lens, targets, target_lens)
        loss.backward()
        opt.step()

    model.eval()
    preds = model.transcribe_greedy(mel, mel_lens, tok)
    assert preds == ["casa", "mare"], f"Expected ['casa', 'mare'], got {preds}"
