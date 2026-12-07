"""Unit tests for ONNX fp32 + dynamic int8 export and numerical parity."""

from __future__ import annotations

from pathlib import Path

import torch

from aria_stt.export_onnx import export_onnx
from aria_stt.model import AriaSTT, Config, save_model


def test_export_onnx_fp32_and_int8_dual_speed(tmp_path: Path):
    torch.manual_seed(0)
    cfg = Config(
        vocab_size=64,
        d_model=64,
        n_layers=4,
        n_heads=4,
        dropout=0.0,
        interctc_layers=(2,),
        phoneme_vocab_size=35,
        dual_speed=True,
    )
    model = AriaSTT(cfg).eval()
    ckpt = tmp_path / "best.safetensors"
    # Save in bf16 (like Runpod checkpoints) to verify fp32 cast before ONNX export
    save_model(model, ckpt, dtype=torch.bfloat16)

    out_dir = tmp_path / "onnx_out"
    res = export_onnx(ckpt, out_dir=out_dir, quantize=True)

    fp32_path = Path(res["fp32_path"])  # type: ignore[arg-type]
    int8_path = Path(res["int8_path"])  # type: ignore[arg-type]
    assert fp32_path.exists()
    assert int8_path.exists()
    assert res["int8_mb"] < res["fp32_mb"]  # type: ignore[operator]
    fp32_parity = res["fp32_parity"]  # type: ignore[assignment]
    assert fp32_parity["max_abs_diff"] < 1e-4  # type: ignore[index]
    assert fp32_parity["argmax_agreement"] == 1.0  # type: ignore[index]
