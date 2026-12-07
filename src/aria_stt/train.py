"""Training loop for Aria-STT (FastConformer + Self-Conditioned InterCTC).

Usage:
    uv run python -m aria_stt.train --data data/pilot --out runs/pilot_v0 --epochs 40
    uv run python -m aria_stt.train --data data/pilot --out runs/pilot_v0 --resume

Saves inside `--out`:
  best.safetensors / best.json  best validation WER checkpoint (inference-ready)
  last.pt                       full resumable checkpoint (model + optimizer + epoch)
  tokenizer.json / mel_stats.json  copies so the run directory is 100% self-contained
  metrics.jsonl                 per-epoch train/val loss, WER, CER, lr, elapsed seconds
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from aria_stt.audio import LogMelSpectrogram, SpecAugment
from aria_stt.dataset import (
    LengthBucketBatchSampler,
    SpeechDataset,
    collate_batch,
    load_mel_stats,
    read_manifest,
)
from aria_stt.decode import TransducerDecoder
from aria_stt.model import (
    AriaSTT,
    Config,
    count_parameters,
    load_warm_start,
    save_model,
)
from aria_stt.text import Tokenizer, corpus_cer, corpus_wer
from aria_stt.transducer import compute_rnnt_with_silence


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    progress = min(1.0, (step - warmup_steps) / max(total_steps - warmup_steps, 1))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _load_or_build_phoneme_vocab(data_dir: Path, out_dir: Path) -> dict[str, int]:
    """Loads persisted `phoneme_vocab.json` if present, otherwise builds from train split and saves it."""
    for candidate in (out_dir / "phoneme_vocab.json", data_dir / "phoneme_vocab.json"):
        if candidate.exists():
            vocab = {str(k): int(v) for k, v in json.loads(candidate.read_text(encoding="utf-8")).items()}
            out_path = out_dir / "phoneme_vocab.json"
            if candidate != out_path:
                out_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=1), encoding="utf-8")
            return vocab
    rows = read_manifest(data_dir)
    syms = sorted({p for r in rows if r["split"] == "train" and not r.get("discarded") for p in r.get("phonemes", [])})
    vocab = {p: i + 1 for i, p in enumerate(syms)}  # 0 reserved for CTC blank
    if vocab:
        payload = json.dumps(vocab, ensure_ascii=False, indent=1)
        (data_dir / "phoneme_vocab.json").write_text(payload, encoding="utf-8")
        (out_dir / "phoneme_vocab.json").write_text(payload, encoding="utf-8")
    return vocab


@torch.inference_mode()
def evaluate_split(
    model: AriaSTT,
    mel_fn: LogMelSpectrogram,
    loader: DataLoader,
    tokenizer: Tokenizer,
    device: torch.device,
    use_bf16: bool = False,
    chunk_size: int | None = None,
    left_chunks: int | None = None,
    right_context: int = 0,
) -> dict:
    model.eval()
    refs: list[str] = []
    hyps: list[str] = []
    ctc_hyps: list[str] = []
    total_loss = 0.0
    n_batches = 0
    is_transducer = bool(model.c.transducer and model.predictor is not None and model.joiner is not None)
    rnnt_dec = TransducerDecoder(tokenizer, beam_size=1) if is_transducer else None

    for batch in loader:
        wav = batch["wav"].to(device, non_blocking=True)
        wav_lens = batch["wav_lengths"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        target_lens = batch["target_lengths"].to(device, non_blocking=True)

        mel, mel_lens = mel_fn(wav, wav_lens)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                mel,
                mel_lens,
                chunk_size=chunk_size,
                left_chunks=left_chunks,
                right_context=right_context,
            )
            logits: torch.Tensor = out["logits"]  # type: ignore[assignment]
            out_lens: torch.Tensor = out["lengths"]  # type: ignore[assignment]
            if is_transducer and rnnt_dec is not None:
                hidden: torch.Tensor = out["hidden"]  # type: ignore[assignment]
                loss = compute_rnnt_with_silence(
                    model.predictor, model.joiner, hidden, out_lens, targets, target_lens  # type: ignore[arg-type]
                )
                preds = rnnt_dec.decode_hidden(model, hidden, out_lens)
                pred_ids = logits.argmax(dim=-1)
                ctc_preds = [
                    tokenizer.ctc_collapse(pred_ids[b, : int(out_lens[b].item())].tolist())
                    for b in range(pred_ids.shape[0])
                ]
                ctc_hyps.extend(ctc_preds)
            else:
                loss = model._ctc_with_silence(logits, out_lens, targets, target_lens)
                pred_ids = logits.argmax(dim=-1)
                preds = [
                    tokenizer.ctc_collapse(pred_ids[b, : int(out_lens[b].item())].tolist())
                    for b in range(pred_ids.shape[0])
                ]
        total_loss += float(loss.item())
        n_batches += 1
        refs.extend(batch["texts"])
        hyps.extend(preds)

    res = {
        "loss": total_loss / max(n_batches, 1),
        "wer": corpus_wer(refs, hyps, normalize=False),
        "cer": corpus_cer(refs, hyps, normalize=False),
        "samples": list(zip(refs[:3], hyps[:3])),
        "n_clips": len(refs),
    }
    if is_transducer and ctc_hyps:
        res["ctc_wer"] = corpus_wer(refs, ctc_hyps, normalize=False)
    return res


def train(args: argparse.Namespace) -> Path:
    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.no_bf16

    tokenizer = Tokenizer.load(data_dir / "tokenizer.json")
    mel_mean, mel_std = load_mel_stats(data_dir)
    # Copy tokenizer + mel_stats into out_dir so inference only needs the run directory
    shutil.copy2(data_dir / "tokenizer.json", out_dir / "tokenizer.json")
    shutil.copy2(data_dir / "mel_stats.json", out_dir / "mel_stats.json")

    phoneme_vocab = _load_or_build_phoneme_vocab(data_dir, out_dir) if args.phoneme_interctc else None
    if args.phoneme_interctc and not phoneme_vocab:
        raise SystemExit("--phoneme-interctc requires 'phonemes' entries in manifest.jsonl.")

    train_ds = SpeechDataset(
        data_dir,
        split="train",
        tokenizer=tokenizer,
        augment=not args.no_mic_aug,
        silence_prob=args.silence_prob,
        noise_dir=args.noise_dir,
        phoneme_vocab=phoneme_vocab,
    )
    val_ds = SpeechDataset(data_dir, split=args.val_split, tokenizer=tokenizer, augment=False)
    if len(train_ds) == 0:
        raise SystemExit("Training split is empty.")
    if len(val_ds) == 0:
        val_ds = SpeechDataset(data_dir, split="train", tokenizer=tokenizer, augment=False)

    train_sampler = LengthBucketBatchSampler(
        train_ds.durations,
        max_batch_seconds=args.batch_seconds,
        max_batch_size=args.max_batch_size,
        shuffle=True,
        seed=args.seed,
    )
    val_sampler = LengthBucketBatchSampler(
        val_ds.durations,
        max_batch_seconds=args.batch_seconds,
        max_batch_size=args.max_batch_size,
        shuffle=False,
    )
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=args.workers,
        collate_fn=collate_batch,
        pin_memory=pin,
        persistent_workers=args.workers > 0,
    )
    val_workers = min(args.workers, 2)
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_sampler,
        num_workers=val_workers,
        collate_fn=collate_batch,
        pin_memory=pin,
        persistent_workers=val_workers > 0,
    )

    inter_layers = tuple(int(x) for x in args.interctc_layers.split(",") if x.strip())
    cfg = Config(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        conv_kernel=args.conv_kernel,
        dropout=args.dropout,
        interctc_layers=inter_layers,
        phoneme_vocab_size=len(phoneme_vocab) if phoneme_vocab else 0,
        phoneme_upsample=1 if args.dual_speed else (args.phoneme_upsample if phoneme_vocab else 1),
        dual_speed=args.dual_speed,
        causal_conv=args.causal_conv,
        mel_pad_mode=args.mel_pad_mode,
        transducer=args.transducer,
        transducer_pred_dim=args.transducer_pred_dim,
        transducer_joiner_dim=args.transducer_joiner_dim,
        transducer_context_size=args.transducer_context_size,
    )
    model = AriaSTT(cfg).to(device)
    if args.warm_start is not None and not (args.resume and (out_dir / "last.pt").exists()):
        ws_stats = load_warm_start(model, args.warm_start, conv_init=args.warm_start_conv, map_location=str(device))
        print(
            f"Warm-started from {args.warm_start} (conv={args.warm_start_conv}): "
            f"loaded={ws_stats['loaded']}, shifted={ws_stats['shifted']}, skipped={ws_stats['skipped']}"
        )
    ema_model: AriaSTT | None = copy.deepcopy(model).eval() if args.ema_decay > 0.0 else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)
    mel_fn = LogMelSpectrogram(pad_mode=cfg.mel_pad_mode).to(device)
    mel_fn.set_stats(mel_mean, mel_std)
    spec_aug = SpecAugment().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.98),
        weight_decay=args.weight_decay,
    )

    start_epoch = 1
    global_step = 0
    best_wer = float("inf")
    last_ckpt = out_dir / "last.pt"
    if args.resume and last_ckpt.exists():
        saved = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        if ema_model is not None and "ema_model" in saved:
            ema_model.load_state_dict(saved["ema_model"])
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch = int(saved["epoch"]) + 1
        global_step = int(saved["global_step"])
        best_wer = float(saved.get("best_wer", float("inf")))
        print(f"Resumed from {last_ckpt} at epoch {start_epoch} (best_wer={best_wer * 100:.2f}%)")

    steps_per_epoch = max(1, math.ceil(len(train_sampler) / max(args.grad_accum, 1)))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))

    chunk_choices = [int(x) for x in args.chunk_sizes.split(",") if x.strip()]
    rc_choices = [int(x) for x in args.right_context_choices.split(",") if x.strip()] or [0]
    lc_parts = [int(x) for x in args.left_chunks_range.split(",") if x.strip()]
    lc_lo, lc_hi = (lc_parts[0], lc_parts[-1]) if lc_parts else (2, 6)
    chunk_rng = random.Random(args.seed + 1337)

    tr_note = (
        f" transducer=True(ctx={cfg.transducer_context_size},pred={cfg.transducer_pred_dim},"
        f"join={cfg.transducer_joiner_dim},ctc_w={args.ctc_weight})"
        if cfg.transducer
        else ""
    )
    stream_note = (
        f" causal_conv={cfg.causal_conv} mel_pad={cfg.mel_pad_mode} dynamic_chunk={args.dynamic_chunk}"
        + (
            f"(C={chunk_choices},R={rc_choices},L={lc_lo}..{lc_hi},full={args.full_context_prob})"
            if args.dynamic_chunk
            else ""
        )
    )
    print(
        f"Aria-STT | device={device} bf16={use_bf16} | params={count_parameters(model):,} | "
        f"dual_speed={cfg.dual_speed} cr_ctc={args.cr_ctc_weight}{stream_note}{tr_note} | "
        f"train={len(train_ds)} clips ({sum(train_ds.durations) / 3600:.2f} h) | "
        f"val={len(val_ds)} clips | epochs={args.epochs} (~{total_steps} steps)"
    )

    metrics_path = out_dir / "metrics.jsonl"
    t0 = time.perf_counter()

    for epoch in range(start_epoch, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        spec_aug.train()
        optimizer.zero_grad(set_to_none=True)

        ep_loss = ep_rnnt = ep_ctc = ep_inter = ep_cr = 0.0
        n_batches = 0
        n_steps_ep = len(train_loader)

        for step_in_ep, batch in enumerate(train_loader, start=1):
            wav = batch["wav"].to(device, non_blocking=True)
            wav_lens = batch["wav_lengths"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lens = batch["target_lengths"].to(device, non_blocking=True)
            ph_tgts = batch["phoneme_targets"].to(device, non_blocking=True) if "phoneme_targets" in batch else None
            ph_lens = batch["phoneme_lengths"].to(device, non_blocking=True) if "phoneme_lengths" in batch else None

            with torch.no_grad():
                mel, mel_lens = mel_fn(wav, wav_lens)
                if args.cr_ctc_weight > 0.0:
                    mel_a = spec_aug(mel, mel_lens) if not args.no_spec_aug else mel
                    mel_b = spec_aug(mel, mel_lens) if not args.no_spec_aug else mel
                else:
                    if not args.no_spec_aug:
                        mel = spec_aug(mel, mel_lens)

            chunk_sz: int | None = None
            left_ch: int | None = None
            right_ctx = 0
            if args.dynamic_chunk and chunk_rng.random() >= args.full_context_prob:
                chunk_sz = chunk_rng.choice(chunk_choices)
                right_ctx = chunk_rng.choice(rc_choices)
                # 10% of streaming batches allow unbounded left context, 90% sample bounded O(1) left chunks
                left_ch = None if chunk_rng.random() < 0.10 else chunk_rng.randint(lc_lo, lc_hi)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if args.cr_ctc_weight > 0.0:
                    loss, m = model.compute_cr_ctc_loss(
                        mel_a,
                        mel_b,
                        mel_lens,
                        targets,
                        target_lens,
                        phoneme_targets=ph_tgts,
                        phoneme_lengths=ph_lens,
                        inter_weight=args.inter_weight,
                        cr_weight=args.cr_ctc_weight,
                        ctc_weight=args.ctc_weight,
                        chunk_size=chunk_sz,
                        left_chunks=left_ch,
                        right_context=right_ctx,
                    )
                else:
                    loss, m = model.compute_loss(
                        mel,
                        mel_lens,
                        targets,
                        target_lens,
                        phoneme_targets=ph_tgts,
                        phoneme_lengths=ph_lens,
                        inter_weight=args.inter_weight,
                        ctc_weight=args.ctc_weight,
                        chunk_size=chunk_sz,
                        left_chunks=left_ch,
                        right_context=right_ctx,
                    )
                scaled_loss = loss / args.grad_accum

            scaled_loss.backward()
            ep_loss += m["loss"]
            ep_rnnt += m["rnnt"]
            ep_ctc += m["ctc"]
            ep_inter += m["inter_ctc"]
            ep_cr += m["cr_ctc"]
            n_batches += 1

            if step_in_ep % args.grad_accum == 0 or step_in_ep == n_steps_ep:
                lr = _cosine_lr(global_step, total_steps, warmup_steps, args.lr, args.min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if ema_model is not None:
                    # Warmup-adjusted EMA decay stays responsive early and smooths late steps
                    d = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                    with torch.no_grad():
                        for pe, pm in zip(ema_model.parameters(), model.parameters()):
                            pe.lerp_(pm, 1.0 - d)
                        for be, bm in zip(ema_model.buffers(), model.buffers()):
                            be.copy_(bm)

        eval_target = ema_model if ema_model is not None else model
        val = evaluate_split(eval_target, mel_fn, val_loader, tokenizer, device, use_bf16=use_bf16)
        val_stream = (
            evaluate_split(
                eval_target,
                mel_fn,
                val_loader,
                tokenizer,
                device,
                use_bf16=use_bf16,
                chunk_size=args.eval_chunk_size,
                left_chunks=args.eval_left_chunks,
                right_context=args.eval_right_context,
            )
            if args.dynamic_chunk
            else None
        )
        elapsed = time.perf_counter() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "step": global_step,
            "lr": cur_lr,
            "train_loss": round(ep_loss / max(n_batches, 1), 4),
            "train_rnnt": round(ep_rnnt / max(n_batches, 1), 4),
            "train_ctc": round(ep_ctc / max(n_batches, 1), 4),
            "train_inter": round(ep_inter / max(n_batches, 1), 4),
            "train_cr": round(ep_cr / max(n_batches, 1), 4),
            "val_loss": round(val["loss"], 4),
            "val_wer": round(val["wer"], 4),
            "val_cer": round(val["cer"], 4),
            "elapsed_s": round(elapsed, 1),
        }
        if "ctc_wer" in val:
            row["val_ctc_wer"] = round(val["ctc_wer"], 4)
        if val_stream is not None:
            row["val_stream_wer"] = round(val_stream["wer"], 4)
            row["val_stream_cer"] = round(val_stream["cer"], 4)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        # When dynamic chunk training is active, select best checkpoint by average of offline & streaming WER
        score_wer = 0.5 * (val["wer"] + val_stream["wer"]) if val_stream is not None else val["wer"]
        is_best = score_wer < best_wer
        if is_best:
            best_wer = score_wer
            save_model(eval_target, out_dir / "best.safetensors")

        if args.save_every_epoch:
            save_model(eval_target, out_dir / f"epoch_{epoch:02d}.safetensors", dtype=torch.bfloat16)

        ckpt_state: dict[str, object] = {
            "epoch": epoch,
            "global_step": global_step,
            "best_wer": best_wer,
            "config": cfg.to_dict(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        if ema_model is not None:
            ckpt_state["ema_model"] = ema_model.state_dict()
        torch.save(ckpt_state, last_ckpt)

        star = " *" if is_best else ""
        ctc_extra = f" (CTC {val['ctc_wer'] * 100:5.2f}%)" if "ctc_wer" in val else ""
        stream_extra = f" | STRM {val_stream['wer'] * 100:5.2f}%" if val_stream is not None else ""
        print(
            f"ep {epoch:3d}/{args.epochs} | step {global_step:5d} | lr {cur_lr:.2e} | "
            f"train {row['train_loss']:.3f} | val {val['loss']:.3f} | "
            f"WER {val['wer'] * 100:5.2f}%{ctc_extra}{stream_extra} | CER {val['cer'] * 100:5.2f}% | {elapsed:6.1f}s{star}"
        )
        if epoch == 1 or epoch % args.log_samples_every == 0 or epoch == args.epochs:
            for ref, hyp in val["samples"][:2]:
                print(f"    REF : {ref}")
                print(f"    PRED: {hyp}")

    print(f"Training done. Best validation WER: {best_wer * 100:.2f}% -> {out_dir / 'best.safetensors'}")
    return out_dir / "best.safetensors"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m aria_stt.train", description="Train Aria-STT.")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--val-split", type=str, default="validation")
    p.add_argument("--noise-dir", type=Path, default=None, help="Optional folder of real noise clips (MUSAN/room).")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-seconds", type=float, default=160.0)
    p.add_argument("--max-batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=1500)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--inter-weight", type=float, default=0.3)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-layers", type=int, default=12)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--conv-kernel", type=int, default=9)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--interctc-layers", type=str, default="4,8")
    p.add_argument("--phoneme-interctc", action="store_true")
    p.add_argument("--phoneme-upsample", type=int, default=1, help="Temporal upsample for layer-4 phoneme head (e.g. 2 -> 40ms).")
    p.add_argument("--dual-speed", action="store_true", help="40ms layers 1..phoneme_layer -> 2x downsample -> 80ms deeper layers.")
    p.add_argument("--causal-conv", action="store_true", help="Causal ConvModule (left_pad=k-1) for O(1) streaming.")
    p.add_argument("--mel-pad-mode", choices=("reflect", "constant"), default="reflect", help="STFT pad mode ('constant' matches StreamingLogMel bit-for-bit).")
    p.add_argument("--warm-start", type=Path, default=None, help="Optional .safetensors checkpoint to warm-start from.")
    p.add_argument("--warm-start-conv", choices=("causal_shift", "raw", "reset"), default="causal_shift")
    p.add_argument("--dynamic-chunk", action="store_true", help="Enable Dynamic Chunk Attention with bounded left context.")
    p.add_argument("--chunk-sizes", type=str, default="6,8,12", help="Comma list of 80ms chunk sizes sampled during training.")
    p.add_argument("--right-context-choices", type=str, default="0", help="Comma list of Emformer 80ms right-context sizes (e.g. '2,2,2,0').")
    p.add_argument("--left-chunks-range", type=str, default="2,6", help="Min,max past chunks visible in streaming batches.")
    p.add_argument("--full-context-prob", type=float, default=0.25, help="Fraction of batches trained with full bidirectional context.")
    p.add_argument("--eval-chunk-size", type=int, default=6, help="80ms chunk size for streaming validation WER (default 6=480ms).")
    p.add_argument("--eval-left-chunks", type=int, default=4, help="Past chunks visible during streaming validation (default 4).")
    p.add_argument("--eval-right-context", type=int, default=0, help="80ms Emformer right-context frames for streaming validation (e.g. 2=160ms).")
    p.add_argument("--transducer", action="store_true", help="Enable Hybrid Stateless Transducer (RNN-T) + CTC/InterCTC.")
    p.add_argument("--transducer-pred-dim", type=int, default=192)
    p.add_argument("--transducer-joiner-dim", type=int, default=256)
    p.add_argument("--transducer-context-size", type=int, default=2)
    p.add_argument("--ctc-weight", type=float, default=0.3, help="CTC+InterCTC weight in Hybrid Transducer loss (default 0.3).")
    p.add_argument("--cr-ctc-weight", type=float, default=0.0, help="CR-CTC consistency KL weight (e.g. 0.2; 0 disables).")
    p.add_argument("--ema-decay", type=float, default=0.0, help="EMA weight decay (e.g. 0.9998); 0 disables EMA.")
    p.add_argument("--save-every-epoch", action="store_true", help="Save bf16 epoch_NN.safetensors for post-hoc averaging.")
    p.add_argument("--silence-prob", type=float, default=0.04)
    p.add_argument("--no-mic-aug", action="store_true")
    p.add_argument("--no-spec-aug", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-samples-every", type=int, default=5)
    p.add_argument("--resume", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
