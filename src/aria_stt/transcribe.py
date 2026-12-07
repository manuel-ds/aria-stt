"""Transcribe local audio files with an Aria-STT checkpoint.

Usage:
    uv run python -m aria_stt.transcribe clip.wav --model runs/pilot_v0/best.safetensors
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from aria_stt.audio import SR, LogMelSpectrogram, read_audio
from aria_stt.dataset import load_mel_stats
from aria_stt.decode import CTCDecoder, TransducerDecoder
from aria_stt.model import load_model
from aria_stt.text import Tokenizer


def transcribe_file(
    audio_path: Path,
    model_path: Path,
    device: str = "cpu",
    threads: int = 1,
    lm_path: Path | None = None,
    beam_width: int = 32,
    lm_alpha: float = 0.35,
    lm_beta: float = 1.0,
    decode_mode: str = "auto",
    transducer_beam: int = 1,
) -> tuple[str, float, float]:
    if device == "cpu":
        torch.set_num_threads(threads)
    run_dir = model_path.parent
    tokenizer = Tokenizer.load(run_dir / "tokenizer.json")
    mel_mean, mel_std = load_mel_stats(run_dir)
    model = load_model(model_path, map_location=device).to(device)
    mel_fn = LogMelSpectrogram(pad_mode=model.c.mel_pad_mode).to(device)
    mel_fn.set_stats(mel_mean, mel_std)

    use_transducer = (decode_mode == "transducer") or (
        decode_mode == "auto" and model.c.transducer and lm_path is None
    )
    ctc_decoder = None if use_transducer else CTCDecoder(
        tokenizer, lm_path=lm_path, beam_width=beam_width, alpha=lm_alpha, beta=lm_beta
    )
    rnnt_decoder = TransducerDecoder(tokenizer, beam_size=transducer_beam) if use_transducer else None

    wav = read_audio(audio_path, target_sr=SR)
    dur = len(wav) / SR
    t0 = time.perf_counter()
    with torch.inference_mode():
        mel, ml = mel_fn(torch.from_numpy(wav).unsqueeze(0).to(device))
        out = model(mel, ml)
        if rnnt_decoder is not None:
            text = rnnt_decoder.decode_hidden(model, out["hidden"], out["lengths"])[0]  # type: ignore[arg-type]
        else:
            assert ctc_decoder is not None
            text = ctc_decoder.decode_logits(out["logits"], out["lengths"])[0]  # type: ignore[arg-type]
    elapsed = time.perf_counter() - t0
    return text, dur, elapsed


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m aria_stt.transcribe", description="Transcribe Italian audio files.")
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--lm", type=Path, default=None, help="Optional KenLM binary/ARPA model for CTC beam search.")
    p.add_argument("--beam-width", type=int, default=32)
    p.add_argument("--lm-alpha", type=float, default=0.35)
    p.add_argument("--lm-beta", type=float, default=1.0)
    p.add_argument("--decode-mode", choices=("auto", "transducer", "ctc"), default="auto")
    p.add_argument("--transducer-beam", type=int, default=1)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()

    for f in args.files:
        text, dur, elapsed = transcribe_file(
            f,
            args.model,
            device=args.device,
            threads=args.threads,
            lm_path=args.lm,
            beam_width=args.beam_width,
            lm_alpha=args.lm_alpha,
            lm_beta=args.lm_beta,
            decode_mode=args.decode_mode,
            transducer_beam=args.transducer_beam,
        )
        rtfx = dur / max(elapsed, 1e-9)
        print(f"{f.name} ({dur:.2f}s in {elapsed * 1000:.0f} ms, {rtfx:.1f}x RT):")
        print(f"  {text}")


if __name__ == "__main__":
    main()
