"""End-to-end tests for training, silence-clip CTC loss, checkpoint resume, eval, and transcribe."""

from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from aria_stt.audio import SR
from aria_stt.dataset import prepare_dataset, write_manifest
from aria_stt.eval import evaluate_checkpoint
from aria_stt.model import AriaSTT, Config
from aria_stt.train import build_parser, train
from aria_stt.transcribe import transcribe_file


def test_mixed_speech_and_silence_ctc_loss_finite():
    """Mixed batch with normal speech clips + empty-target silence clips must backprop cleanly."""
    torch.manual_seed(0)
    cfg = Config(vocab_size=32, d_model=64, n_layers=4, n_heads=4, dropout=0.0, interctc_layers=(2,))
    model = AriaSTT(cfg)
    mel = torch.randn(3, 80, cfg.n_mels)
    mel_lens = torch.tensor([80, 64, 72])
    # Sample 0: 3 tokens; Sample 1: pure silence (0 tokens); Sample 2: 2 tokens
    targets = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    target_lens = torch.tensor([3, 0, 2], dtype=torch.long)

    loss, metrics = model.compute_loss(mel, mel_lens, targets, target_lens)
    assert torch.isfinite(loss)
    assert metrics["loss"] > 0.0
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0


def test_train_resume_eval_and_transcribe_e2e(tmp_path: Path):
    data_dir = tmp_path / "data"
    run_dir = tmp_path / "run"
    audio_dir = data_dir / "audio"
    audio_dir.mkdir(parents=True)

    rng = np.random.default_rng(1)
    phrases = ["ciao mondo", "buona giornata", "aria ascolta", "prova microfono"]
    rows = []
    for i in range(6):
        wav = (rng.standard_normal(SR * 2) * 0.1).astype(np.float32)
        rel = f"audio/s_{i}.flac"
        sf.write(str(data_dir / rel), wav, SR, format="FLAC", subtype="PCM_16")
        t = phrases[i % len(phrases)]
        rows.append(
            {
                "id": f"s_{i}",
                "audio": rel,
                "text": t,
                "raw_text": t,
                "seconds": 2.0,
                "speaker": f"spk_{i}",
                "source": "synthetic",
                "split": "train" if i < 4 else "validation",
            }
        )
    write_manifest(data_dir, rows)
    prepare_dataset(data_dir, vocab_size=48, tokenizer_mode="bpe")

    parser = build_parser()
    base_args = [
        "--data",
        str(data_dir),
        "--out",
        str(run_dir),
        "--epochs",
        "2",
        "--d-model",
        "64",
        "--n-layers",
        "4",
        "--n-heads",
        "4",
        "--interctc-layers",
        "2",
        "--batch-seconds",
        "10",
        "--workers",
        "0",
        "--device",
        "cpu",
        "--no-bf16",
        "--silence-prob",
        "0.25",
    ]
    ckpt = train(parser.parse_args(base_args))
    assert ckpt.exists()
    assert (run_dir / "last.pt").exists()
    assert (run_dir / "tokenizer.json").exists()
    assert (run_dir / "mel_stats.json").exists()
    assert len((run_dir / "metrics.jsonl").read_text().splitlines()) == 2

    # Resume for 1 more epoch with Dual-Speed? No, same architecture with CR-CTC + EMA + save-every-epoch
    train(parser.parse_args([*base_args, "--epochs", "3", "--resume", "--cr-ctc-weight", "0.2", "--ema-decay", "0.99", "--save-every-epoch"]))
    assert len((run_dir / "metrics.jsonl").read_text().splitlines()) == 3
    assert (run_dir / "epoch_03.safetensors").exists()

    # Evaluate checkpoint & write JSON report
    report_path = run_dir / "eval_val.json"
    report = evaluate_checkpoint(ckpt, data_dir, split="validation", device="cpu", threads=1, report_path=report_path)
    assert report_path.exists()
    assert report["clips"] == 2
    assert report["rtfx"] > 0.0

    # Transcribe one file directly
    text, dur, elapsed = transcribe_file(data_dir / "audio" / "s_0.flac", ckpt, device="cpu", threads=1)
    assert isinstance(text, str)
    assert abs(dur - 2.0) < 0.05
    assert elapsed > 0.0
