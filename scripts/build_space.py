#!/usr/bin/env python3
"""Builds the static Hugging Face Space for the browser demo, and optionally uploads it.

The Space is the `web/` folder as it is, plus the model files the browser needs (the two int8 ONNX
networks, the 2-gram lexicon, tokenizer, Mel statistics, phoneme list: about 27 MB) in `model/`, with the
`model_manifest.json` that `scripts/serve_demo.py` generates on the fly written out as a file.

Usage:
    python scripts/build_space.py --out build/space                      # build only
    python scripts/build_space.py --out build/space --upload             # build and push to the Space
    python -m http.server -d build/space 8766                            # try the build locally
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
SPACE_ID = "manueldona/aria-stt"
MODEL_FILES = (
    "model_int8.onnx",
    "model_stream_int8.onnx",
    "lexicon_2gram.tsv.gz",
    "tokenizer.json",
    "mel_stats.json",
    "phoneme_vocab.json",
)

SPACE_README = """---
title: Aria-STT
emoji: 🎙️
colorFrom: gray
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Italian speech to text, live, entirely in your browser
models:
  - manueldona/aria-stt
---

# Aria-STT, in the browser

Italian speech to text that runs entirely in this page: an 11.5M-parameter streaming model (ONNX int8,
onnxruntime-web), a log-Mel front-end and a CTC beam search with a 2-gram language model, all in plain
JavaScript. Your audio never leaves your device.

Model: [manueldona/aria-stt](https://huggingface.co/manueldona/aria-stt) ·
Code: [github.com/manuel-ds/aria-stt](https://github.com/manuel-ds/aria-stt)

The example recordings come from FLEURS (Google) and MInDS-14 (PolyAI), CC BY 4.0.
"""


def _manifest_builder():
    """`_build_model_manifest` from serve_demo.py, so the Space and the local server agree."""
    spec = importlib.util.spec_from_file_location("serve_demo", REPO_ROOT / "scripts" / "serve_demo.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod._build_model_manifest


def build(model_dir: Path, out: Path) -> Path:
    missing = [n for n in (*MODEL_FILES, "best.json") if not (model_dir / n).exists()]
    if missing:
        raise SystemExit(f"missing in {model_dir}: {', '.join(missing)}")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(WEB_DIR, out, ignore=shutil.ignore_patterns(".DS_Store", "__pycache__"))
    (out / "model").mkdir()
    for name in MODEL_FILES:
        shutil.copy2(model_dir / name, out / "model" / name)
    manifest = _manifest_builder()(model_dir)
    manifest["name"] = "aria-stt-v2"
    (out / "model" / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "README.md").write_text(SPACE_README, encoding="utf-8")
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"built {out} ({total / 1e6:.1f} MB, {sum(1 for p in out.rglob('*') if p.is_file())} files)")
    return out


def upload(out: Path, space_id: str, private: bool) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(space_id, repo_type="space", space_sdk="static", private=private, exist_ok=True)
    info = api.upload_folder(
        repo_id=space_id,
        repo_type="space",
        folder_path=str(out),
        commit_message="Aria-STT browser demo",
        delete_patterns=["*"],  # the Space mirrors the build exactly
    )
    print(f"uploaded to https://huggingface.co/spaces/{space_id} ({info.oid[:8]})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model-dir", type=Path, default=REPO_ROOT / "runs" / "v2_emformer")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "build" / "space")
    p.add_argument("--upload", action="store_true", help="push the build to the Hugging Face Space")
    p.add_argument("--space", default=SPACE_ID)
    p.add_argument("--public", action="store_true", help="create the Space public (default: private)")
    args = p.parse_args()
    out = build(args.model_dir, args.out)
    if args.upload:
        upload(out, args.space, private=not args.public)


if __name__ == "__main__":
    main()
