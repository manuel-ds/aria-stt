"""Evaluation & CPU RTFx benchmarking for Aria-STT checkpoints.

Usage:
    uv run python -m aria_stt.eval --model runs/pilot_v0/best.safetensors --data data/pilot --split test
    uv run python -m aria_stt.eval --model runs/pilot_v0/best.safetensors --data data/pilot --split test --source fleurs
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from aria_stt.audio import SR, LogMelSpectrogram, read_audio
from aria_stt.dataset import load_mel_stats, read_manifest
from aria_stt.decode import CTCDecoder, TransducerDecoder
from aria_stt.model import count_parameters, load_model
from aria_stt.text import Tokenizer, cer_counts, edit_ops, wer_counts


def evaluate_checkpoint(
    model_path: Path,
    data_dir: Path,
    split: str = "test",
    source: str | None = None,
    device: str = "cpu",
    threads: int = 1,
    max_samples: int = -1,
    report_path: Path | None = None,
    lm_path: Path | None = None,
    beam_width: int = 32,
    lm_alpha: float = 0.35,
    lm_beta: float = 1.0,
    decode_mode: str = "auto",
    transducer_beam: int = 1,
    blank_penalty: float = 0.0,
    chunk_size: int | None = None,
    left_chunks: int | None = None,
    right_context: int = 0,
) -> dict:
    if device == "cpu":
        torch.set_num_threads(threads)
        if torch.get_num_interop_threads() != 1:
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass

    run_dir = model_path.parent
    tok_path = run_dir / "tokenizer.json" if (run_dir / "tokenizer.json").exists() else data_dir / "tokenizer.json"
    stats_dir = run_dir if (run_dir / "mel_stats.json").exists() else data_dir

    tokenizer = Tokenizer.load(tok_path)
    mel_mean, mel_std = load_mel_stats(stats_dir)
    model = load_model(model_path, map_location=device).to(device)
    mel_fn = LogMelSpectrogram(pad_mode=model.c.mel_pad_mode).to(device)
    mel_fn.set_stats(mel_mean, mel_std)

    use_transducer = (decode_mode == "transducer") or (
        decode_mode == "auto" and model.c.transducer and lm_path is None
    )
    if use_transducer and not model.c.transducer:
        raise SystemExit("Requested --decode-mode transducer, but checkpoint has transducer=False.")

    ctc_decoder = None if use_transducer else CTCDecoder(
        tokenizer, lm_path=lm_path, beam_width=beam_width, alpha=lm_alpha, beta=lm_beta
    )
    rnnt_decoder = (
        TransducerDecoder(tokenizer, beam_size=transducer_beam, blank_penalty=blank_penalty)
        if use_transducer
        else None
    )

    rows = [
        r
        for r in read_manifest(data_dir)
        if r["split"] == split and not r.get("discarded") and (source is None or r["source"] == source)
    ]
    if max_samples > 0:
        rows = rows[:max_samples]
    if not rows:
        raise SystemExit(f"No clips found for split={split!r}, source={source!r} in {data_dir}")

    def _decode(out: dict[str, object]) -> str:
        if rnnt_decoder is not None:
            return rnnt_decoder.decode_hidden(model, out["hidden"], out["lengths"])[0]  # type: ignore[arg-type]
        assert ctc_decoder is not None
        return ctc_decoder.decode_logits(out["logits"], out["lengths"])[0]  # type: ignore[arg-type]

    # Untimed warm-up on first 2 clips
    for r in rows[: min(2, len(rows))]:
        w = torch.from_numpy(read_audio(data_dir / r["audio"], target_sr=SR)).unsqueeze(0).to(device)
        with torch.inference_mode():
            mel, ml = mel_fn(w)
            out = model(mel, ml, chunk_size=chunk_size, left_chunks=left_chunks, right_context=right_context)
            _ = _decode(out)

    total_audio_s = 0.0
    total_infer_s = 0.0
    tot_s = tot_d = tot_i = tot_words = 0
    tot_c_edits = tot_chars = 0
    scored_rows: list[dict] = []

    for r in rows:
        wav = read_audio(data_dir / r["audio"], target_sr=SR)
        dur = len(wav) / SR
        w_t = torch.from_numpy(wav).unsqueeze(0).to(device)

        t0 = time.perf_counter()
        with torch.inference_mode():
            mel, ml = mel_fn(w_t)
            out = model(mel, ml, chunk_size=chunk_size, left_chunks=left_chunks, right_context=right_context)
            hyp = _decode(out)
        dt = time.perf_counter() - t0

        total_audio_s += dur
        total_infer_s += dt
        ref = r["text"]
        s, d, ins = edit_ops(ref.split(), hyp.split())
        w_edits, n_w = wer_counts(ref, hyp, normalize=False)
        c_edits, n_c = cer_counts(ref, hyp, normalize=False)
        tot_s += s
        tot_d += d
        tot_i += ins
        tot_words += n_w
        tot_c_edits += c_edits
        tot_chars += n_c
        scored_rows.append(
            {
                "id": r["id"],
                "source": r["source"],
                "seconds": round(dur, 3),
                "wer": round(w_edits / max(n_w, 1), 4),
                "ref": ref,
                "hyp": hyp,
            }
        )

    wer_val = (tot_s + tot_d + tot_i) / max(tot_words, 1)
    cer_val = tot_c_edits / max(tot_chars, 1)
    rtfx = total_audio_s / max(total_infer_s, 1e-9)

    worst = sorted(scored_rows, key=lambda x: x["wer"], reverse=True)[:15]
    report = {
        "model": str(model_path),
        "decode_mode": "transducer" if use_transducer else "ctc",
        "chunk_size": chunk_size,
        "left_chunks": left_chunks,
        "right_context": right_context,
        "lm": str(lm_path) if (lm_path and not use_transducer) else None,
        "beam_width": transducer_beam if use_transducer else (beam_width if lm_path else 1),
        "params": count_parameters(model),
        "split": split,
        "source": source or "all",
        "device": device,
        "threads": threads,
        "clips": len(rows),
        "audio_seconds": round(total_audio_s, 2),
        "infer_seconds": round(total_infer_s, 3),
        "rtfx": round(rtfx, 2),
        "wer": round(wer_val, 4),
        "cer": round(cer_val, 4),
        "substitutions": tot_s,
        "deletions": tot_d,
        "insertions": tot_i,
        "ref_words": tot_words,
        "worst_examples": worst,
    }

    mode_tag = f"transducer/b{transducer_beam}" if use_transducer else ("ctc+lm" if lm_path else "ctc")
    print(
        f"[{report['source']}/{split} ({mode_tag})] clips={len(rows)} | WER={wer_val * 100:.2f}% "
        f"(S={tot_s} D={tot_d} I={tot_i} / {tot_words}) | CER={cer_val * 100:.2f}% | "
        f"RTFx={rtfx:.1f}x ({device}, threads={threads})"
    )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved report -> {report_path}")
    return report


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m aria_stt.eval", description="Evaluate an Aria-STT checkpoint.")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--source", type=str, default=None, help="Restrict to one source (e.g. fleurs, mls, common_voice).")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--max-samples", type=int, default=-1)
    p.add_argument("--report", type=Path, default=None)
    p.add_argument("--lm", type=Path, default=None, help="Optional KenLM binary/ARPA 4-gram model for CTC beam search.")
    p.add_argument("--beam-width", type=int, default=32)
    p.add_argument("--lm-alpha", type=float, default=0.35)
    p.add_argument("--lm-beta", type=float, default=1.0)
    p.add_argument("--decode-mode", choices=("auto", "transducer", "ctc"), default="auto")
    p.add_argument("--transducer-beam", type=int, default=1, help="Beam size for Transducer decoding (1=greedy, 4=beam).")
    p.add_argument("--blank-penalty", type=float, default=0.0, help="Optional blank logit penalty for Transducer decoding.")
    p.add_argument("--chunk-size", type=int, default=None, help="Optional 80ms streaming chunk size (e.g. 6=480ms).")
    p.add_argument("--left-chunks", type=int, default=None, help="Optional bounded left chunks for streaming eval (e.g. 4).")
    p.add_argument("--right-context", type=int, default=0, help="Optional Emformer 80ms right-context lookahead (e.g. 2=160ms).")
    args = p.parse_args()
    evaluate_checkpoint(
        args.model,
        args.data,
        args.split,
        args.source,
        args.device,
        args.threads,
        args.max_samples,
        args.report,
        lm_path=args.lm,
        beam_width=args.beam_width,
        lm_alpha=args.lm_alpha,
        lm_beta=args.lm_beta,
        decode_mode=args.decode_mode,
        transducer_beam=args.transducer_beam,
        blank_penalty=args.blank_penalty,
        chunk_size=args.chunk_size,
        left_chunks=args.left_chunks,
        right_context=args.right_context,
    )


if __name__ == "__main__":
    main()
