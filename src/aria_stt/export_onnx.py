"""Export Aria-STT checkpoints to self-contained ONNX fp32 and dynamic int8 models.

Usage:
    uv run python -m aria_stt.export_onnx --model runs/v1_final/best.safetensors
    uv run python -m aria_stt.export_onnx --model runs/v1_final/best.safetensors --out-dir runs/v1_final/onnx
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch import nn

from aria_stt.model import AriaSTT, load_model


class _AriaCTCOnnxWrapper(nn.Module):
    """Flat-IO wrapper exposing `(mel, mel_lengths) -> (logits, lengths[, phoneme_logits])` for ONNX export.

    `phoneme_logits` is the intermediate phoneme draft (one frame every 40 ms on the dual-speed model): the
    network computes it anyway for self-conditioning, so exposing it costs nothing and leaves `logits`
    unchanged. The browser demo draws it.
    """

    def __init__(self, model: AriaSTT) -> None:
        super().__init__()
        self.model = model
        self.with_phonemes = model.phoneme_head is not None

    def forward(self, mel: torch.Tensor, mel_lengths: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.model(mel, mel_lengths)
        logits: torch.Tensor = out["logits"]  # type: ignore[assignment]
        lengths: torch.Tensor = out["lengths"]  # type: ignore[assignment]
        if not self.with_phonemes:
            return logits, lengths
        phonemes = next(t for _, t, is_phoneme in out["inter_logits"] if is_phoneme)  # type: ignore[union-attr]
        return logits, lengths, phonemes


class _AriaStreamingOnnxWrapper(nn.Module):
    """Flat-IO wrapper exposing `forward_chunk` with explicit fixed-shape O(1) caches for ONNX export."""

    def __init__(self, model: AriaSTT, right_context: int = 0) -> None:
        super().__init__()
        self.model = model
        self.right_context = right_context
        self.cache_keys = (
            ("sub1", "sub2", "down", "k_fast", "v_fast", "k_slow", "v_slow", "conv", "offset")
            if model.c.dual_speed
            else ("sub1", "sub2", "sub3", "k_slow", "v_slow", "conv", "offset")
        )

    def forward(self, mel_chunk: torch.Tensor, *cache_tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        cache = dict(zip(self.cache_keys, cache_tensors))
        logits, new_cache = self.model.forward_chunk(mel_chunk, cache, right_context=self.right_context)
        return (logits, *(new_cache[k] for k in self.cache_keys))


def _make_ort_session(onnx_path: Path, threads: int = 1) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def verify_onnx_parity(
    model: AriaSTT,
    onnx_path: Path,
    test_lengths: tuple[int, ...] = (101, 320, 640),
) -> dict[str, float]:
    """Compares PyTorch fp32 logits against an exported ONNX model across multiple mel lengths."""
    sess = _make_ort_session(onnx_path, threads=1)
    max_diff = 0.0
    mean_diffs: list[float] = []
    same_argmax = 0
    total_frames = 0

    gen = torch.Generator().manual_seed(123)
    with torch.inference_mode():
        for t_mel in test_lengths:
            mel = torch.randn(1, t_mel, model.c.n_mels, generator=gen, dtype=torch.float32)
            mel_lens = torch.tensor([t_mel], dtype=torch.long)
            pt_out = model(mel, mel_lens)
            pt_logits = pt_out["logits"].numpy()  # type: ignore[union-attr]
            pt_len = int(pt_out["lengths"].item())  # type: ignore[union-attr]

            ort_logits, ort_lens = sess.run(
                ["logits", "lengths"],
                {"mel": mel.numpy(), "mel_lengths": mel_lens.numpy()},
            )
            ort_len = int(ort_lens[0])
            if ort_len != pt_len:
                raise RuntimeError(f"Output length mismatch for T_mel={t_mel}: PyTorch={pt_len}, ONNX={ort_len}")

            diff = np.abs(pt_logits[0, :pt_len] - ort_logits[0, :pt_len])
            max_diff = max(max_diff, float(diff.max()))
            mean_diffs.append(float(diff.mean()))
            same_argmax += int((pt_logits[0, :pt_len].argmax(-1) == ort_logits[0, :pt_len].argmax(-1)).sum())
            total_frames += pt_len

    return {
        "max_abs_diff": max_diff,
        "mean_abs_diff": float(np.mean(mean_diffs)),
        "argmax_agreement": same_argmax / max(total_frames, 1),
    }


def export_onnx(
    model_path: Path,
    out_dir: Path | None = None,
    opset: int = 17,
    quantize: bool = True,
    exclude_ctc_head: bool = False,
) -> dict[str, object]:
    """Exports `model_path` (.safetensors) to `model_fp32.onnx` and (optionally) `model_int8.onnx`."""
    model_path = Path(model_path)
    out_dir = Path(out_dir) if out_dir is not None else model_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Always cast to fp32 before export (checkpoints may be stored in bf16)
    model = load_model(model_path, map_location="cpu").float().eval()
    wrapper = _AriaCTCOnnxWrapper(model).eval()

    fp32_path = out_dir / "model_fp32.onnx"
    dummy_mel = torch.randn(1, 200, model.c.n_mels, dtype=torch.float32)
    dummy_lens = torch.tensor([200], dtype=torch.long)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            wrapper,
            (dummy_mel, dummy_lens),
            str(fp32_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["mel", "mel_lengths"],
            output_names=["logits", "lengths", *(["phoneme_logits"] if wrapper.with_phonemes else [])],
            dynamic_axes={
                "mel": {0: "batch", 1: "time"},
                "mel_lengths": {0: "batch"},
                "logits": {0: "batch", 1: "t_out"},
                "lengths": {0: "batch"},
                **({"phoneme_logits": {0: "batch", 1: "t_phoneme"}} if wrapper.with_phonemes else {}),
            },
            dynamo=False,
        )

    # Ensure single self-contained ONNX file (no external .data sidecar)
    proto = onnx.load(str(fp32_path))
    onnx.checker.check_model(proto)
    onnx.save_model(proto, str(fp32_path), save_as_external_data=False)

    fp32_mb = fp32_path.stat().st_size / 1e6
    fp32_stats = verify_onnx_parity(model, fp32_path)
    print(
        f"[fp32] {fp32_path} ({fp32_mb:.2f} MB) | "
        f"max_diff={fp32_stats['max_abs_diff']:.2e}, mean_diff={fp32_stats['mean_abs_diff']:.2e}, "
        f"argmax_agree={fp32_stats['argmax_agreement'] * 100:.2f}%"
    )

    result: dict[str, object] = {
        "fp32_path": fp32_path,
        "fp32_mb": fp32_mb,
        "fp32_parity": fp32_stats,
    }

    if quantize:
        prep_path = out_dir / "_prep_tmp.onnx"
        int8_name = "model_int8_nohead.onnx" if exclude_ctc_head else "model_int8.onnx"
        int8_path = out_dir / int8_name
        try:
            quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
            src_for_quant = prep_path
        except (RuntimeError, ValueError, OSError):
            src_for_quant = fp32_path

        nodes_to_exclude: list[str] = []
        if exclude_ctc_head:
            q_proto = onnx.load(str(src_for_quant))
            nodes_to_exclude = [n.name for n in q_proto.graph.node if "ctc_head" in n.name]

        quantize_dynamic(
            model_input=str(src_for_quant),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            nodes_to_exclude=nodes_to_exclude or None,
        )
        if prep_path.exists():
            prep_path.unlink()

        int8_mb = int8_path.stat().st_size / 1e6
        int8_stats = verify_onnx_parity(model, int8_path)
        print(
            f"[int8] {int8_path} ({int8_mb:.2f} MB, {fp32_mb / max(int8_mb, 1e-6):.2f}x smaller) | "
            f"max_diff={int8_stats['max_abs_diff']:.2e}, mean_diff={int8_stats['mean_abs_diff']:.2e}, "
            f"argmax_agree={int8_stats['argmax_agreement'] * 100:.2f}%"
        )
        result.update(
            {
                "int8_path": int8_path,
                "int8_mb": int8_mb,
                "int8_parity": int8_stats,
            }
        )

    return result


def verify_streaming_onnx_parity(
    model: AriaSTT,
    onnx_path: Path,
    chunk_size: int = 6,
    left_chunks: int = 4,
    right_context: int = 2,
    num_chunks: int = 6,
) -> dict[str, float]:
    """Verifies multi-chunk sequential parity (including KV-cache eviction past `left_chunks`) vs PyTorch."""
    sess = _make_ort_session(onnx_path, threads=1)
    wrapper = _AriaStreamingOnnxWrapper(model, right_context=right_context)
    cache_keys = wrapper.cache_keys
    pt_cache = model.init_stream_cache(batch_size=1, chunk_size=chunk_size, left_chunks=left_chunks)
    ort_cache = {k: v.numpy() for k, v in pt_cache.items()}

    gen = torch.Generator().manual_seed(321)
    full_mel = torch.randn(1, 8 * (num_chunks * chunk_size + right_context), model.c.n_mels, generator=gen, dtype=torch.float32)
    max_diff = 0.0
    mean_diffs: list[float] = []
    same_argmax = 0
    total_frames = 0

    with torch.inference_mode():
        for c_idx in range(num_chunks):
            start = c_idx * 8 * chunk_size
            mel_chunk = full_mel[:, start : start + 8 * (chunk_size + right_context), :]
            pt_logits, pt_cache = model.forward_chunk(mel_chunk, pt_cache, right_context=right_context)
            ort_inputs = {"mel_chunk": mel_chunk.numpy(), **ort_cache}
            ort_outs = sess.run(None, ort_inputs)
            ort_logits = ort_outs[0]
            ort_cache = dict(zip(cache_keys, ort_outs[1:]))

            diff = np.abs(pt_logits.numpy() - ort_logits)
            max_diff = max(max_diff, float(diff.max()))
            mean_diffs.append(float(diff.mean()))
            same_argmax += int((pt_logits.numpy().argmax(-1) == ort_logits.argmax(-1)).sum())
            total_frames += pt_logits.shape[1]

    return {
        "max_abs_diff": max_diff,
        "mean_abs_diff": float(np.mean(mean_diffs)),
        "argmax_agreement": same_argmax / max(total_frames, 1),
    }


def export_streaming_onnx(
    model_path: Path,
    out_dir: Path | None = None,
    chunk_size: int = 6,
    left_chunks: int = 4,
    right_context: int = 2,
    opset: int = 17,
    quantize: bool = True,
) -> dict[str, object]:
    """Exports an O(1) causal streaming Aria-STT model (`forward_chunk`) to ONNX fp32 + int8."""
    model_path = Path(model_path)
    out_dir = Path(out_dir) if out_dir is not None else model_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(model_path, map_location="cpu").float().eval()
    if not model.c.causal_conv:
        raise ValueError("Streaming ONNX export requires a checkpoint with Config(causal_conv=True).")
    wrapper = _AriaStreamingOnnxWrapper(model, right_context=right_context).eval()
    cache_keys = wrapper.cache_keys
    init_cache = model.init_stream_cache(batch_size=1, chunk_size=chunk_size, left_chunks=left_chunks)
    dummy_chunk = torch.randn(1, 8 * (chunk_size + right_context), model.c.n_mels, dtype=torch.float32)

    fp32_path = out_dir / "model_stream_fp32.onnx"
    input_names = ["mel_chunk", *cache_keys]
    output_names = ["logits", *(f"new_{k}" for k in cache_keys)]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            wrapper,
            (dummy_chunk, *(init_cache[k] for k in cache_keys)),
            str(fp32_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamo=False,
        )

    proto = onnx.load(str(fp32_path))
    onnx.checker.check_model(proto)
    onnx.save_model(proto, str(fp32_path), save_as_external_data=False)

    fp32_mb = fp32_path.stat().st_size / 1e6
    fp32_stats = verify_streaming_onnx_parity(
        model, fp32_path, chunk_size=chunk_size, left_chunks=left_chunks, right_context=right_context
    )
    print(
        f"[stream fp32] {fp32_path} ({fp32_mb:.2f} MB) | "
        f"max_diff={fp32_stats['max_abs_diff']:.2e}, argmax_agree={fp32_stats['argmax_agreement'] * 100:.2f}%"
    )

    result: dict[str, object] = {
        "fp32_path": fp32_path,
        "fp32_mb": fp32_mb,
        "fp32_parity": fp32_stats,
    }

    if quantize:
        prep_path = out_dir / "_prep_stream_tmp.onnx"
        int8_path = out_dir / "model_stream_int8.onnx"
        try:
            quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
            src_for_quant = prep_path
        except (RuntimeError, ValueError, OSError):
            src_for_quant = fp32_path

        quantize_dynamic(
            model_input=str(src_for_quant),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )
        if prep_path.exists():
            prep_path.unlink()

        int8_mb = int8_path.stat().st_size / 1e6
        int8_stats = verify_streaming_onnx_parity(
            model, int8_path, chunk_size=chunk_size, left_chunks=left_chunks, right_context=right_context
        )
        print(
            f"[stream int8] {int8_path} ({int8_mb:.2f} MB, {fp32_mb / max(int8_mb, 1e-6):.2f}x smaller) | "
            f"max_diff={int8_stats['max_abs_diff']:.2e}, argmax_agree={int8_stats['argmax_agreement'] * 100:.2f}%"
        )
        result.update(
            {
                "int8_path": int8_path,
                "int8_mb": int8_mb,
                "int8_parity": int8_stats,
            }
        )

    return result


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m aria_stt.export_onnx", description="Export Aria-STT to ONNX fp32 + int8.")
    p.add_argument("--model", type=Path, required=True, help="Path to best.safetensors checkpoint.")
    p.add_argument("--out-dir", type=Path, default=None, help="Output folder (default: checkpoint's folder).")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--no-quantize", action="store_true", help="Export fp32 ONNX only.")
    p.add_argument("--exclude-ctc-head", action="store_true", help="Keep ctc_head in fp32 during dynamic int8 quantization.")
    p.add_argument("--streaming", action="store_true", help="Export O(1) cache-aware streaming forward_chunk graph.")
    p.add_argument("--chunk-size", type=int, default=6, help="80ms streaming core chunk size (default 6 = 480 ms).")
    p.add_argument("--left-chunks", type=int, default=4, help="Bounded past chunks in KV cache (default 4).")
    p.add_argument("--right-context", type=int, default=2, help="80ms Emformer right-context lookahead (default 2 = 160 ms).")
    args = p.parse_args()
    if args.streaming:
        export_streaming_onnx(
            args.model,
            out_dir=args.out_dir,
            chunk_size=args.chunk_size,
            left_chunks=args.left_chunks,
            right_context=args.right_context,
            opset=args.opset,
            quantize=not args.no_quantize,
        )
    else:
        export_onnx(
            args.model,
            out_dir=args.out_dir,
            opset=args.opset,
            quantize=not args.no_quantize,
            exclude_ctc_head=args.exclude_ctc_head,
        )


if __name__ == "__main__":
    main()
