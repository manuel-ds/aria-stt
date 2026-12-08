"""Transcribe local audio files with an Aria-STT checkpoint (.safetensors) or ONNX model (.onnx).

Supports both full-context offline inference (`model_int8.onnx` / `best.safetensors`) and
O(1) Emformer chunked streaming (`model_stream_int8.onnx`), with optional KenLM decoding.

Usage:
    uv run python -m aria_stt.transcribe clip.wav --model runs/v1_final/model_int8.onnx
    uv run python -m aria_stt.transcribe clip.wav --model runs/v1_final/model_int8.onnx --lm runs/v1_final/lm_4gram.binary
    uv run python -m aria_stt.transcribe clip.wav --model runs/v2_emformer/model_stream_int8.onnx
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from aria_stt.audio import SR, LogMelSpectrogram, StreamingLogMel, read_audio
from aria_stt.dataset import load_mel_stats
from aria_stt.decode import CTCDecoder, TransducerDecoder
from aria_stt.model import AriaSTT, Config, load_model
from aria_stt.text import Tokenizer


class _Transcriber:
    """Reusable engine that loads a checkpoint or ONNX model once across multiple files."""

    def __init__(
        self,
        model_path: Path,
        device: str = "cpu",
        threads: int = 1,
        lm_path: Path | None = None,
        beam_width: int = 32,
        lm_alpha: float = 0.35,
        lm_beta: float = 1.0,
        decode_mode: str = "auto",
        transducer_beam: int = 1,
    ) -> None:
        self.model_path = Path(model_path)
        self.device = device
        self.is_onnx = self.model_path.suffix == ".onnx"
        self.is_stream_onnx = False
        run_dir = self.model_path.parent
        self.tokenizer = Tokenizer.load(run_dir / "tokenizer.json")
        mel_mean, mel_std = load_mel_stats(run_dir)

        if self.is_onnx:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.ort_sess = ort.InferenceSession(
                str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self.cfg = self._load_config(run_dir)
            self.is_stream_onnx = self.ort_sess.get_inputs()[0].name == "mel_chunk"
            pad_mode = self.cfg.mel_pad_mode if self.cfg else ("constant" if self.is_stream_onnx else "reflect")
            self.mel_fn = LogMelSpectrogram(pad_mode=pad_mode)
            self.mel_fn.set_stats(mel_mean, mel_std)
            self.model: AriaSTT | None = None
            self.ctc_decoder: CTCDecoder | None = CTCDecoder(
                self.tokenizer, lm_path=lm_path, beam_width=beam_width, alpha=lm_alpha, beta=lm_beta
            )
            self.rnnt_decoder: TransducerDecoder | None = None
        else:
            if device == "cpu":
                torch.set_num_threads(threads)
            self.model = load_model(self.model_path, map_location=device).to(device)
            self.cfg = self.model.c
            self.mel_fn = LogMelSpectrogram(pad_mode=self.model.c.mel_pad_mode).to(device)
            self.mel_fn.set_stats(mel_mean, mel_std)
            use_transducer = (decode_mode == "transducer") or (
                decode_mode == "auto" and self.model.c.transducer and lm_path is None
            )
            self.ctc_decoder = (
                None
                if use_transducer
                else CTCDecoder(self.tokenizer, lm_path=lm_path, beam_width=beam_width, alpha=lm_alpha, beta=lm_beta)
            )
            self.rnnt_decoder = TransducerDecoder(self.tokenizer, beam_size=transducer_beam) if use_transducer else None

    @staticmethod
    def _load_config(run_dir: Path) -> Config | None:
        for name in ("best.json", "config.json"):
            p = run_dir / name
            if p.exists():
                raw = json.loads(p.read_text(encoding="utf-8"))
                valid = {k: v for k, v in raw.items() if k in Config.__dataclass_fields__}
                return Config(**valid)
        return None

    def _run_stream_onnx(self, wav: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = self.ort_sess.get_inputs()
        cache_keys = [inp.name for inp in inputs[1:]]
        # Allocate initial zero caches matching the ONNX input shapes directly
        caches: dict[str, np.ndarray] = {}
        for inp in inputs[1:]:
            shape = [int(d) if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
            dtype = np.int64 if "int64" in inp.type else np.float32
            caches[inp.name] = np.zeros(shape, dtype=dtype)

        win_mel = int(inputs[0].shape[1])
        # Default Emformer geometry: C=6 (48 mel frames), R=2 (16 mel frames -> win=64)
        right_ctx = 2 if win_mel >= 64 else 0
        step_mel = max(8, win_mel - 8 * right_ctx)

        stream_mel = StreamingLogMel(self.mel_fn)
        mels = torch.cat([stream_mel.push(wav), stream_mel.flush()], dim=1)[0].numpy()  # [T_mel, 80]
        if mels.shape[0] == 0:
            return torch.zeros(1, 0, self.tokenizer.size), torch.zeros(1, dtype=torch.long)

        # Zero-pad tail so final frames have full lookahead window
        n_steps = max(1, (mels.shape[0] + step_mel - 1) // step_mel)
        need = (n_steps - 1) * step_mel + win_mel
        if mels.shape[0] < need:
            pad = np.zeros((need - mels.shape[0], mels.shape[1]), dtype=np.float32)
            mels = np.concatenate([mels, pad], axis=0)

        chunks_out: list[np.ndarray] = []
        for s in range(n_steps):
            start = s * step_mel
            chunk = mels[start : start + win_mel][None, :, :]
            outs = self.ort_sess.run(None, {"mel_chunk": chunk, **caches})
            chunks_out.append(outs[0])
            caches = dict(zip(cache_keys, outs[1:]))

        logits_np = np.concatenate(chunks_out, axis=1)
        return torch.from_numpy(logits_np), torch.tensor([logits_np.shape[1]], dtype=torch.long)

    def transcribe(self, audio_path: Path) -> tuple[str, float, float]:
        wav = read_audio(audio_path, target_sr=SR)
        dur = len(wav) / SR
        t0 = time.perf_counter()
        if self.is_onnx:
            assert self.ctc_decoder is not None
            if self.is_stream_onnx:
                logits, lengths = self._run_stream_onnx(wav)
            else:
                with torch.inference_mode():
                    mel, ml = self.mel_fn(torch.from_numpy(wav).unsqueeze(0))
                ort_logits, ort_lens = self.ort_sess.run(
                    None, {"mel": mel.numpy(), "mel_lengths": ml.numpy()}
                )
                logits = torch.from_numpy(ort_logits)
                lengths = torch.from_numpy(ort_lens)
            text = self.ctc_decoder.decode_logits(logits, lengths)[0]
        else:
            assert self.model is not None
            with torch.inference_mode():
                mel, ml = self.mel_fn(torch.from_numpy(wav).unsqueeze(0).to(self.device))
                out = self.model(mel, ml)
                if self.rnnt_decoder is not None:
                    text = self.rnnt_decoder.decode_hidden(self.model, out["hidden"], out["lengths"])[0]  # type: ignore[arg-type]
                else:
                    assert self.ctc_decoder is not None
                    text = self.ctc_decoder.decode_logits(out["logits"], out["lengths"])[0]  # type: ignore[arg-type]
        elapsed = time.perf_counter() - t0
        return text, dur, elapsed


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
    engine = _Transcriber(
        model_path=model_path,
        device=device,
        threads=threads,
        lm_path=lm_path,
        beam_width=beam_width,
        lm_alpha=lm_alpha,
        lm_beta=lm_beta,
        decode_mode=decode_mode,
        transducer_beam=transducer_beam,
    )
    return engine.transcribe(audio_path)


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m aria_stt.transcribe", description="Transcribe Italian audio files.")
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--model", type=Path, required=True, help="Path to .safetensors or .onnx model.")
    p.add_argument("--lm", type=Path, default=None, help="Optional KenLM binary/ARPA model for CTC beam search.")
    p.add_argument("--beam-width", type=int, default=32)
    p.add_argument("--lm-alpha", type=float, default=0.35)
    p.add_argument("--lm-beta", type=float, default=1.0)
    p.add_argument("--decode-mode", choices=("auto", "transducer", "ctc"), default="auto")
    p.add_argument("--transducer-beam", type=int, default=1)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()

    engine = _Transcriber(
        model_path=args.model,
        device=args.device,
        threads=args.threads,
        lm_path=args.lm,
        beam_width=args.beam_width,
        lm_alpha=args.lm_alpha,
        lm_beta=args.lm_beta,
        decode_mode=args.decode_mode,
        transducer_beam=args.transducer_beam,
    )
    for f in args.files:
        text, dur, elapsed = engine.transcribe(f)
        rtfx = dur / max(elapsed, 1e-9)
        print(f"{f.name} ({dur:.2f}s in {elapsed * 1000:.0f} ms, {rtfx:.1f}x RT):")
        print(f"  {text}")


if __name__ == "__main__":
    main()
