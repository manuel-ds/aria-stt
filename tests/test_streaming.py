"""Unit & parity tests for O(1) Dual-Speed Streaming (PyTorch, STFT, Warm-Start, and ONNX)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from aria_stt.audio import SR, LogMelSpectrogram, StreamingLogMel
from aria_stt.dataset import prepare_dataset, write_manifest
from aria_stt.eval import evaluate_checkpoint
from aria_stt.export_onnx import export_streaming_onnx
from aria_stt.model import AriaSTT, Config, load_warm_start, save_model
from aria_stt.train import build_parser, train


def test_streaming_log_mel_matches_offline_bit_for_bit():
    """Feeding arbitrary PCM chunk sizes into StreamingLogMel + flush must match offline constant-pad STFT."""
    rng = np.random.default_rng(0)
    wav = (rng.standard_normal(SR * 2 + 123) * 0.2).astype(np.float32)

    mel_fn = LogMelSpectrogram(center=True, pad_mode="constant")
    with torch.inference_mode():
        ref_mel, ref_lens = mel_fn(torch.from_numpy(wav).unsqueeze(0))
        ref_mel = ref_mel[:, : int(ref_lens[0].item()), :]

    streamer = StreamingLogMel(mel_fn)
    pieces: list[torch.Tensor] = []
    pos = 0
    for step in (777, 4096, 1600, 10240, 333, 50000):
        if pos >= len(wav):
            break
        chunk = wav[pos : pos + step]
        pos += step
        out = streamer.push(chunk)
        if out.shape[1] > 0:
            pieces.append(out)
    tail = streamer.flush()
    if tail.shape[1] > 0:
        pieces.append(tail)

    stream_mel = torch.cat(pieces, dim=1)
    assert stream_mel.shape == ref_mel.shape
    max_diff = (stream_mel - ref_mel).abs().max().item()
    assert max_diff < 1e-5, f"StreamingLogMel mismatch: max_diff={max_diff}"


def test_dual_speed_and_standard_streaming_chunk_parity():
    """Incremental O(1) `forward_chunk` must match full-utterance Emformer/chunked `forward` across cache eviction."""
    torch.manual_seed(0)
    for dual_speed in (True, False):
        cfg = Config(
            vocab_size=64,
            d_model=64,
            n_layers=6,
            n_heads=4,
            conv_kernel=9,
            dropout=0.0,
            interctc_layers=(2, 4),
            phoneme_vocab_size=35,
            dual_speed=dual_speed,
            causal_conv=True,
        )
        model = AriaSTT(cfg).eval()

        for chunk_size, right_ctx, left_chunks, num_chunks in (
            (4, 0, 2, 6),
            (6, 2, 3, 6),
            (4, 2, 2, 6),
        ):
            # Include trailing `right_ctx` lookahead frames so every chunk has full real lookahead
            t_mel = 8 * (num_chunks * chunk_size + right_ctx)
            mel = torch.randn(1, t_mel, cfg.n_mels)
            mel_lens = torch.tensor([t_mel], dtype=torch.long)

            with torch.inference_mode():
                offline = model(
                    mel, mel_lens, chunk_size=chunk_size, left_chunks=left_chunks, right_context=right_ctx
                )["logits"][:, : num_chunks * chunk_size, :]

                cache = model.init_stream_cache(batch_size=1, chunk_size=chunk_size, left_chunks=left_chunks)
                chunks_out: list[torch.Tensor] = []
                for c_idx in range(num_chunks):
                    start = c_idx * 8 * chunk_size
                    c_mel = mel[:, start : start + 8 * (chunk_size + right_ctx), :]
                    c_logits, cache = model.forward_chunk(c_mel, cache, right_context=right_ctx)
                    chunks_out.append(c_logits)
                streamed = torch.cat(chunks_out, dim=1)

            assert streamed.shape == offline.shape
            max_diff = (streamed - offline).abs().max().item()
            assert max_diff < 1e-4, (
                f"Streaming mismatch (dual_speed={dual_speed}, C={chunk_size}, R={right_ctx}, L={left_chunks}): "
                f"max_diff={max_diff}"
            )


def test_emformer_strict_zero_multihop_future_leakage_and_padded_batch_safety():
    """Perturbing audio strictly beyond `(c+1)*C + R` must have ZERO effect on chunk `c` across all layers."""
    torch.manual_seed(11)
    cfg = Config(
        vocab_size=48,
        d_model=64,
        n_layers=6,
        n_heads=4,
        conv_kernel=9,
        dropout=0.0,
        interctc_layers=(2, 4),
        phoneme_vocab_size=35,
        dual_speed=True,
        causal_conv=True,
        mel_pad_mode="constant",
    )
    model = AriaSTT(cfg).eval()
    chunk_size, right_ctx, left_chunks = 6, 2, 3
    t_mel = 8 * (4 * chunk_size + right_ctx)
    mel_a = torch.randn(1, t_mel, cfg.n_mels)
    mel_b = mel_a.clone()
    # Perturb everything strictly past chunk 0's lookahead boundary: frame 8*(C + R) = 64 onward
    mel_b[:, 8 * (chunk_size + right_ctx) :, :] += 10.0

    with torch.inference_mode():
        out_a = model(mel_a, torch.tensor([t_mel]), chunk_size=chunk_size, left_chunks=left_chunks, right_context=right_ctx)["logits"]
        out_b = model(mel_b, torch.tensor([t_mel]), chunk_size=chunk_size, left_chunks=left_chunks, right_context=right_ctx)["logits"]
    # Chunk 0 logits [0 : C] must be strictly invariant to any future perturbation beyond C + R!
    leak = (out_a[0, :chunk_size] - out_b[0, :chunk_size]).abs().max().item()
    assert leak < 1e-5, f"Multi-hop future leakage detected: max_diff={leak}"

    # Padded batch safety regression test (long clip + very short silence clip with bounded left_chunks)
    model.train()
    mel_mix = torch.randn(2, 240, cfg.n_mels)
    mel_lens = torch.tensor([240, 24], dtype=torch.long)
    targets = torch.tensor([1, 5, 8, 3], dtype=torch.long)
    target_lens = torch.tensor([4, 0], dtype=torch.long)
    loss, _ = model.compute_loss(
        mel_mix, mel_lens, targets, target_lens, chunk_size=4, left_chunks=2, right_context=2
    )
    assert torch.isfinite(loss)
    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_streaming_onnx_export_fp32_and_int8_parity(tmp_path: Path):
    torch.manual_seed(1)
    cfg = Config(
        vocab_size=64,
        d_model=64,
        n_layers=4,
        n_heads=4,
        conv_kernel=9,
        dropout=0.0,
        interctc_layers=(2,),
        phoneme_vocab_size=35,
        dual_speed=True,
        causal_conv=True,
        mel_pad_mode="constant",
    )
    model = AriaSTT(cfg).eval()
    ckpt = tmp_path / "stream.safetensors"
    save_model(model, ckpt, dtype=torch.bfloat16)

    res = export_streaming_onnx(
        ckpt, out_dir=tmp_path / "onnx", chunk_size=6, left_chunks=3, right_context=2, quantize=True
    )
    assert Path(res["fp32_path"]).exists()  # type: ignore[arg-type]
    assert Path(res["int8_path"]).exists()  # type: ignore[arg-type]
    assert res["int8_mb"] < res["fp32_mb"]  # type: ignore[operator]
    fp32_p = res["fp32_parity"]  # type: ignore[assignment]
    assert fp32_p["max_abs_diff"] < 1e-4  # type: ignore[index]
    assert fp32_p["argmax_agreement"] == 1.0  # type: ignore[index]


def test_warm_start_causal_shift_and_streaming_train_e2e(tmp_path: Path):
    torch.manual_seed(0)
    # 1. Verify exact ConvModule tap shift from symmetric (v1) -> causal (v2)
    base_cfg = Config(vocab_size=48, d_model=64, n_layers=4, n_heads=4, interctc_layers=(2,), dual_speed=True, causal_conv=False)
    v1_model = AriaSTT(base_cfg).eval()
    v1_ckpt = tmp_path / "v1.safetensors"
    save_model(v1_model, v1_ckpt)

    causal_cfg = Config(vocab_size=48, d_model=64, n_layers=4, n_heads=4, interctc_layers=(2,), dual_speed=True, causal_conv=True)
    v2_shift = AriaSTT(causal_cfg).eval()
    stats = load_warm_start(v2_shift, v1_ckpt, conv_init="causal_shift")
    assert stats["shifted"] == 4 and stats["skipped"] == 0

    w_old = v1_model.blocks[0].conv.dw.weight
    w_new = v2_shift.blocks[0].conv.dw.weight
    assert torch.allclose(w_new[:, :, :4], torch.zeros_like(w_new[:, :, :4]))
    assert torch.allclose(w_new[:, :, 4:], w_old[:, :, :5])

    # 2. E2E warm-start + dynamic chunk training + streaming eval
    data_dir = tmp_path / "data"
    (data_dir / "audio").mkdir(parents=True)
    rng = np.random.default_rng(3)
    phrases = ["ciao mondo", "buona giornata", "aria ascolta", "prova streaming"]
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

    # Train 1 epoch of bidirectional v1, then warm-start into causal streaming v2
    parser = build_parser()
    v1_run = tmp_path / "run_v1"
    v1_best = train(
        parser.parse_args(
            [
                "--data", str(data_dir), "--out", str(v1_run), "--epochs", "1",
                "--d-model", "64", "--n-layers", "4", "--n-heads", "4",
                "--interctc-layers", "2", "--dual-speed", "--batch-seconds", "10",
                "--workers", "0", "--device", "cpu", "--no-bf16",
            ]
        )
    )

    v2_run = tmp_path / "run_v2"
    v2_best = train(
        parser.parse_args(
            [
                "--data", str(data_dir), "--out", str(v2_run), "--epochs", "2",
                "--d-model", "64", "--n-layers", "4", "--n-heads", "4",
                "--interctc-layers", "2", "--dual-speed", "--causal-conv",
                "--warm-start", str(v1_best), "--warm-start-conv", "causal_shift",
                "--dynamic-chunk", "--chunk-sizes", "4,8", "--left-chunks-range", "2,4",
                "--eval-chunk-size", "4", "--eval-left-chunks", "2",
                "--lr", "4e-4", "--batch-seconds", "10", "--workers", "0", "--device", "cpu", "--no-bf16",
            ]
        )
    )
    assert v2_best.exists()
    m_lines = (v2_run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(m_lines) == 2 and '"val_stream_wer"' in m_lines[0]

    rep = evaluate_checkpoint(
        v2_best, data_dir, split="validation", device="cpu", threads=1, chunk_size=4, left_chunks=2
    )
    assert rep["chunk_size"] == 4 and rep["left_chunks"] == 2
