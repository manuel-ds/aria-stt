"""Comprehensive unit & integration tests for the Stateless Transducer (RNN-T) module."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from aria_stt.audio import SR
from aria_stt.dataset import prepare_dataset, write_manifest
from aria_stt.decode import TransducerDecoder
from aria_stt.eval import evaluate_checkpoint
from aria_stt.model import AriaSTT, Config, count_parameters, load_model, save_model
from aria_stt.text import BLANK_ID, Tokenizer
from aria_stt.train import build_parser, train
from aria_stt.transcribe import transcribe_file
from aria_stt.transducer import (
    StatelessPredictor,
    TransducerJoiner,
    compute_rnnt_with_silence,
    rnnt_loss_pure_pytorch,
    unpack_flat_targets,
)


def _brute_force_rnnt_nll(logits: torch.Tensor, target: list[int], t_len: int) -> torch.Tensor:
    """Exact sum over all C(t_len - 1 + U, U) monotonic alignments on a tiny lattice."""
    u_len = len(target)
    logp = F.log_softmax(logits, dim=-1)  # [T, U+1, V+1]
    # Every path has (t_len - 1) right moves (blank) and u_len up moves (emit), ending with final blank at (t_len-1, u_len)
    moves = [0] * (t_len - 1) + [1] * u_len
    path_scores = []
    for perm in set(itertools.permutations(moves)):
        t = u = 0
        sc = logits.new_zeros(())
        for m in perm:
            if m == 0:
                sc = sc + logp[t, u, BLANK_ID]
                t += 1
            else:
                sc = sc + logp[t, u, target[u]]
                u += 1
        sc = sc + logp[t_len - 1, u_len, BLANK_ID]
        path_scores.append(sc)
    return -torch.logsumexp(torch.stack(path_scores), dim=0)


def test_rnnt_loss_matches_brute_force_and_passes_gradcheck():
    torch.manual_seed(42)
    # Batch of 2 with different (T_b, U_b), including edge case T=1, U=1 in a separate check
    logits = torch.randn(2, 4, 4, 6, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[2, 5, 1], [3, 4, 0]], dtype=torch.long)
    t_lens = torch.tensor([4, 3], dtype=torch.long)
    u_lens = torch.tensor([3, 2], dtype=torch.long)

    nll = rnnt_loss_pure_pytorch(logits, targets, t_lens, u_lens, blank=BLANK_ID)
    ref0 = _brute_force_rnnt_nll(logits[0], [2, 5, 1], 4)
    ref1 = _brute_force_rnnt_nll(logits[1], [3, 4], 3)
    assert torch.allclose(nll[0], ref0, atol=1e-10)
    assert torch.allclose(nll[1], ref1, atol=1e-10)

    # Exact float64 numerical gradient verification
    def fn(x: torch.Tensor) -> torch.Tensor:
        return rnnt_loss_pure_pytorch(x, targets, t_lens, u_lens, blank=BLANK_ID).sum()

    assert torch.autograd.gradcheck(fn, (logits,), eps=1e-6, atol=1e-5)

    # Edge case: T=1, U=1
    logits_1 = torch.randn(1, 1, 2, 5, dtype=torch.float64, requires_grad=True)
    tgt_1 = torch.tensor([[3]], dtype=torch.long)
    nll_1 = rnnt_loss_pure_pytorch(logits_1, tgt_1, torch.tensor([1]), torch.tensor([1]))
    assert torch.allclose(nll_1[0], _brute_force_rnnt_nll(logits_1[0], [3], 1), atol=1e-10)


def test_stateless_predictor_causal_step_parity_and_padding_invariance():
    """Batch forward(add_bos=True) must match single-step forward_step() bit-for-bit and ignore right-padding."""
    torch.manual_seed(0)
    for ctx_size in (1, 2, 3):
        pred = StatelessPredictor(vocab_size=64, pred_dim=32, context_size=ctx_size, dropout=0.0).eval()
        seq = [7, 19, 3, 42]
        # Pad with arbitrary garbage tokens after len(seq) to ensure strict causality
        padded = torch.tensor([seq + [61, 55, 12]], dtype=torch.long)
        with torch.inference_mode():
            batch_out = pred(padded, add_bos=True)[0]  # [U_pad + 1, 32]
            bos = [BLANK_ID] * ctx_size
            for u in range(len(seq) + 1):
                win = (bos + seq[:u])[-ctx_size:]
                step_out = pred.forward_step(torch.tensor([win], dtype=torch.long))[0]
                assert torch.allclose(batch_out[u], step_out, atol=1e-6), f"Mismatch at ctx={ctx_size}, u={u}"


def test_compute_rnnt_with_silence_and_microchunk_equivalence():
    """Micro-chunking the 4D joiner tensor must produce identical loss & gradients, including silence items."""
    torch.manual_seed(7)
    pred = StatelessPredictor(vocab_size=32, pred_dim=32, context_size=2, dropout=0.0)
    joiner = TransducerJoiner(d_model=48, pred_dim=32, joiner_dim=40, vocab_size=32, dropout=0.0)
    hidden = torch.randn(4, 12, 48, requires_grad=True)
    out_lens = torch.tensor([12, 9, 10, 8], dtype=torch.long)
    # Item 1 is pure silence (0 targets)
    targets = torch.tensor([1, 5, 9, 2, 8, 3, 7], dtype=torch.long)
    target_lens = torch.tensor([3, 0, 2, 2], dtype=torch.long)

    unpacked = unpack_flat_targets(targets, torch.tensor([3, 2, 2]))
    assert unpacked.tolist() == [[1, 5, 9], [2, 8, 0], [3, 7, 0]]

    loss_full = compute_rnnt_with_silence(pred, joiner, hidden, out_lens, targets, target_lens, max_joint_elems=10**9)
    loss_chunk = compute_rnnt_with_silence(pred, joiner, hidden, out_lens, targets, target_lens, max_joint_elems=1)
    assert torch.isfinite(loss_full)
    assert torch.allclose(loss_full, loss_chunk, atol=1e-5)
    loss_chunk.backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all() and hidden.grad.abs().sum() > 0


def test_hybrid_transducer_param_budget_and_legacy_config_compat():
    # Old best.json without transducer fields must load with transducer=False
    legacy = Config.from_dict({"vocab_size": 1024, "dual_speed": True})
    assert legacy.transducer is False

    base = AriaSTT(Config(vocab_size=1024, phoneme_vocab_size=51, dual_speed=True, transducer=False))
    hybrid = AriaSTT(Config(vocab_size=1024, phoneme_vocab_size=51, dual_speed=True, transducer=True))
    extra = count_parameters(hybrid) - count_parameters(base)
    # Predictor (~271k) + Joiner (~362k) ~= 633k params (~0.63 MB int8)
    assert 550_000 <= extra <= 750_000, f"Unexpected transducer param overhead: {extra:,}"
    assert count_parameters(hybrid) <= 12_500_000


def test_hybrid_transducer_overfit_greedy_beam_and_save_load(tmp_path: Path):
    """Tiny Dual-Speed Hybrid Stateless Transducer must overfit 2 synthetic patterns to exact greedy & beam=4 decode."""
    torch.manual_seed(0)
    tok = Tokenizer.train_char(["casa", "mare"])
    cfg = Config(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_layers=4,
        n_heads=4,
        dropout=0.0,
        interctc_layers=(2,),
        dual_speed=True,
        transducer=True,
        transducer_pred_dim=48,
        transducer_joiner_dim=64,
        transducer_context_size=2,
    )
    model = AriaSTT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    mel = torch.randn(2, 96, cfg.n_mels)
    mel_lens = torch.tensor([96, 96])
    t1, t2 = tok.encode("casa"), tok.encode("mare")
    targets = torch.tensor(t1 + t2, dtype=torch.long)
    target_lens = torch.tensor([len(t1), len(t2)], dtype=torch.long)

    for _ in range(130):
        opt.zero_grad()
        loss, metrics = model.compute_loss(mel, mel_lens, targets, target_lens, ctc_weight=0.3)
        assert metrics["rnnt"] > 0.0
        loss.backward()
        opt.step()

    model.eval()
    greedy_preds = model.transcribe_transducer(mel, mel_lens, tok, beam_size=1)
    beam_preds = model.transcribe_transducer(mel, mel_lens, tok, beam_size=4)
    ctc_preds = model.transcribe_greedy(mel, mel_lens, tok)
    assert greedy_preds == ["casa", "mare"], f"Transducer greedy got {greedy_preds}"
    assert beam_preds == ["casa", "mare"], f"Transducer beam=4 got {beam_preds}"
    assert ctc_preds == ["casa", "mare"], f"Shared CTC head got {ctc_preds}"

    # Verify CR-CTC + Hybrid Transducer forward/backward
    model.train()
    cr_loss, cr_m = model.compute_cr_ctc_loss(mel, mel + 0.02 * torch.randn_like(mel), mel_lens, targets, target_lens)
    assert torch.isfinite(cr_loss) and cr_m["rnnt"] > 0.0 and cr_m["cr_ctc"] > 0.0
    cr_loss.backward()

    # Save / reload roundtrip preserves exact Transducer outputs
    ckpt = tmp_path / "hybrid.safetensors"
    save_model(model.eval(), ckpt)
    reloaded = load_model(ckpt)
    assert reloaded.c.transducer is True
    assert reloaded.transcribe_transducer(mel, mel_lens, tok, beam_size=4) == ["casa", "mare"]

    # Direct TransducerDecoder sanity on zero-length edge case
    dec = TransducerDecoder(tok, beam_size=4)
    out = reloaded(mel[:1], torch.tensor([96]))
    assert dec.decode_hidden(reloaded, out["hidden"], torch.tensor([0])) == [""]  # type: ignore[arg-type]


def test_hybrid_transducer_train_eval_transcribe_e2e(tmp_path: Path):
    data_dir = tmp_path / "data"
    run_dir = tmp_path / "run_tr"
    audio_dir = data_dir / "audio"
    audio_dir.mkdir(parents=True)

    rng = np.random.default_rng(7)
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
    args = [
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
        "--dual-speed",
        "--transducer",
        "--transducer-pred-dim",
        "48",
        "--transducer-joiner-dim",
        "64",
        "--cr-ctc-weight",
        "0.2",
        "--ema-decay",
        "0.99",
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
    ckpt = train(parser.parse_args(args))
    assert ckpt.exists()
    metrics_lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(metrics_lines) == 2
    assert '"val_ctc_wer"' in metrics_lines[0] and '"train_rnnt"' in metrics_lines[0]

    # Evaluate in all 3 modes: transducer greedy, transducer beam=4, and CTC greedy
    rep_g = evaluate_checkpoint(
        ckpt, data_dir, split="validation", device="cpu", threads=1, decode_mode="transducer", transducer_beam=1
    )
    rep_b = evaluate_checkpoint(
        ckpt, data_dir, split="validation", device="cpu", threads=1, decode_mode="transducer", transducer_beam=4
    )
    rep_c = evaluate_checkpoint(ckpt, data_dir, split="validation", device="cpu", threads=1, decode_mode="ctc")
    assert rep_g["decode_mode"] == "transducer" and rep_g["beam_width"] == 1
    assert rep_b["decode_mode"] == "transducer" and rep_b["beam_width"] == 4
    assert rep_c["decode_mode"] == "ctc" and rep_c["beam_width"] == 1

    # Transcribe auto-uses transducer
    text, dur, elapsed = transcribe_file(data_dir / "audio" / "s_0.flac", ckpt, device="cpu", threads=1)
    assert isinstance(text, str) and abs(dur - 2.0) < 0.05 and elapsed > 0.0
