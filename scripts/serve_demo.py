#!/usr/bin/env python3
"""Zero-dependency local HTTP server for the Aria-stt 100%-browser Web Demo.

Routes:
  /                  -> web/ static files (index.html, app.js, engine.js, mel.js, examples/, ...)
  /model/*           -> files from --model-dir (model_int8.onnx, model_stream_int8.onnx, tokenizer.json, ...)
  /model/model_manifest.json -> generated from the files found in --model-dir

Usage:
    python scripts/serve_demo.py --model-dir runs/v2_emformer --port 8765
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"


def _build_model_manifest(model_dir: Path) -> dict:
    cfg: dict = {}
    for cfg_name in ("best.json", "config.json"):
        p = model_dir / cfg_name
        if p.exists():
            cfg = json.loads(p.read_text(encoding="utf-8"))
            break

    offline_onnx = None
    for cand in ("model_int8.onnx", "model_fp32.onnx"):
        if (model_dir / cand).exists():
            offline_onnx = cand
            break

    stream_onnx = None
    for cand in ("model_stream_int8.onnx", "model_stream_fp32.onnx"):
        if (model_dir / cand).exists():
            stream_onnx = cand
            break

    lexicon = None
    lexicon_kb = 0.0
    for cand in ("lexicon_2gram.tsv.gz", "lexicon_2gram.tsv", "lexicon_1gram.tsv.gz", "lexicon_1gram.tsv"):
        if (model_dir / cand).exists():
            lexicon = cand
            lexicon_kb = round((model_dir / cand).stat().st_size / 1024.0, 1)
            break

    return {
        "name": model_dir.name,
        "offline_onnx": offline_onnx,
        "offline_mb": round((model_dir / offline_onnx).stat().st_size / 1e6, 2) if offline_onnx else None,
        "stream_onnx": stream_onnx,
        "stream_mb": round((model_dir / stream_onnx).stat().st_size / 1e6, 2) if stream_onnx else None,
        "tokenizer": "tokenizer.json",
        "mel_stats": "mel_stats.json",
        "lexicon": lexicon,
        "lexicon_kb": lexicon_kb,
        "phonemes": "phoneme_vocab.json" if (model_dir / "phoneme_vocab.json").exists() else None,
        "config": cfg,
    }


def make_handler(model_dir: Path):
    manifest_bytes = json.dumps(_build_model_manifest(model_dir), indent=2).encode("utf-8")

    class DemoHandler(BaseHTTPRequestHandler):
        def _send_bytes(self, data: bytes, content_type: str, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _send_file(self, path: Path) -> None:
            if not path.exists() or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            ctype, _ = mimetypes.guess_type(str(path))
            if path.suffix == ".js":
                ctype = "application/javascript; charset=utf-8"
            elif path.suffix == ".onnx":
                ctype = "application/octet-stream"
            elif path.suffix == ".gz":
                ctype = "application/gzip"
            elif path.suffix == ".flac":
                ctype = "audio/flac"
            elif ctype is None:
                ctype = "application/octet-stream"
            data = path.read_bytes()
            self._send_bytes(data, ctype)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            req_path = urllib.parse.unquote(parsed.path)

            if req_path == "/model/model_manifest.json":
                self._send_bytes(manifest_bytes, "application/json; charset=utf-8")
                return

            if req_path.startswith("/model/"):
                rel = req_path[len("/model/") :]
                target = (model_dir / rel).resolve()
                if not str(target).startswith(str(model_dir.resolve())):
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._send_file(target)
                return

            rel = "index.html" if req_path in ("/", "") else req_path.lstrip("/")
            target = (WEB_DIR / rel).resolve()
            if not str(target).startswith(str(WEB_DIR.resolve())):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            self._send_file(target)

        def log_message(self, format: str, *args) -> None:
            # Keep terminal output quiet except errors
            if args and str(args[1]).startswith(("4", "5")):
                super().log_message(format, *args)

    return DemoHandler


def main() -> None:
    p = argparse.ArgumentParser(description="Serve Aria-stt 100%-browser Web Demo")
    p.add_argument("--model-dir", type=Path, default=REPO_ROOT / "runs" / "v2_emformer")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    model_dir = args.model_dir.resolve()
    manifest = _build_model_manifest(model_dir)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(model_dir))
    print(f"Aria-stt Web Demo -> http://{args.host}:{args.port}")
    print(f"  Model dir : {model_dir}")
    print(f"  Offline   : {manifest['offline_onnx']} ({manifest['offline_mb']} MB)")
    print(f"  Streaming : {manifest['stream_onnx']} ({manifest['stream_mb']} MB)")
    print(f"  Lexicon   : {manifest['lexicon']} ({manifest['lexicon_kb']} KB)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
