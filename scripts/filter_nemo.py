#!/usr/bin/env python3
"""Offline agreement filter using NVIDIA NeMo `stt_it_fastconformer_hybrid_large_pc` (115M, CC-BY-4.0).

Designed to run inside an isolated virtualenv (`/workspace/nemo_venv/bin/python`) with zero
dependency on `aria_stt` so NeMo's pinned torch/lightning versions never clash with training.

Sorts train clips by duration for fast GPU batching (~400-600x RT on A40/4090), normalizes both
reference and NeMo `_pc` output identically (stripping punctuation/case and spelling digits if
`num2words` is installed), records `nemo_text` and `nemo_cer`, and marks clips with `cer > max_cer`
as `discarded="nemo_cer"`. Fully resumable.

Usage:
    /workspace/nemo_venv/bin/python scripts/filter_nemo.py \
        --data /workspace/data/v2 --sources yodas_granary_ast,voxpopuli --max-cer 0.15 --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import torch

_APOSTROPHE_RE = re.compile(r"[\u2018\u2019\u201B\u02BC`´]")
_ALLOWED_RE = re.compile(r"[^a-zàèéìòóù'\s]")
_SPACE_RE = re.compile(r"\s+")
_NUM_RE = re.compile(r"(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+))?(\s*%)?")

try:
    from num2words import num2words as _num2words
except ImportError:
    _num2words = None


def _spell_numbers(text: str) -> str:
    if _num2words is None or not any(ch.isdigit() for ch in text):
        return text

    def _repl(m: re.Match[str]) -> str:
        out = _num2words(int(m.group(1).replace(".", "")), lang="it")
        if m.group(2):
            dec = m.group(2)
            zeros = len(dec) - len(dec.lstrip("0"))
            out += " virgola " + "zero " * zeros + (_num2words(int(dec), lang="it") if dec.strip("0") else "")
        if m.group(3):
            out += " per cento"
        return f" {out.strip()} "

    try:
        return _NUM_RE.sub(_repl, text)
    except (ValueError, OverflowError):
        return text


def normalize_it(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = _spell_numbers(text)
    text = _APOSTROPHE_RE.sub("'", text)
    text = _ALLOWED_RE.sub(" ", text)
    text = re.sub(r"(^|\s)'+|'+($|\s)", " ", text)
    return _SPACE_RE.sub(" ", text).strip()


def char_cer(ref: str, hyp: str) -> float:
    a, b = list(ref), list(hyp)
    n, m = len(a), len(b)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m] / n


def write_manifest(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description="Filter Italian ASR manifest by agreement with NeMo 115M.")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--sources", type=str, default="yodas_granary_ast,voxpopuli")
    p.add_argument("--model", type=str, default="nvidia/stt_it_fastconformer_hybrid_large_pc")
    p.add_argument("--max-cer", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--save-every", type=int, default=2000)
    args = p.parse_args()

    manifest_path = args.data / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    target_sources = {s.strip() for s in args.sources.split(",") if s.strip()}

    todo = [
        i
        for i, r in enumerate(rows)
        if r["split"] == "train"
        and not r.get("discarded")
        and r["source"] in target_sources
        and "nemo_cer" not in r
    ]
    if not todo:
        print("All eligible clips already scored by NeMo.")
        return

    # Sort by duration so each GPU batch has minimal padding waste
    todo.sort(key=lambda i: float(rows[i].get("seconds", 0.0)))
    total_audio_h = sum(float(rows[i].get("seconds", 0.0)) for i in todo) / 3600.0
    print(f"Scoring {len(todo):,} clips ({total_audio_h:.2f}h) from {sorted(target_sources)} with {args.model}...")

    import nemo.collections.asr as nemo_asr

    asr = nemo_asr.models.ASRModel.from_pretrained(args.model)
    if torch.cuda.is_available():
        asr = asr.cuda()
    asr = asr.eval()

    t0 = time.perf_counter()
    done = 0
    done_sec = 0.0
    discarded_counts: Counter[str] = Counter()
    kept_counts: Counter[str] = Counter()

    for start in range(0, len(todo), args.batch_size):
        chunk = todo[start : start + args.batch_size]
        paths = [str(args.data / rows[i]["audio"]) for i in chunk]
        hyps = asr.transcribe(paths, batch_size=len(paths), verbose=False)
        texts = [h.text if hasattr(h, "text") else str(h) for h in hyps]

        for i, raw_hyp in zip(chunk, texts):
            r = rows[i]
            ref_norm = normalize_it(r["text"])
            hyp_norm = normalize_it(raw_hyp)
            cer = char_cer(ref_norm, hyp_norm)
            r["nemo_text"] = hyp_norm
            r["nemo_cer"] = round(cer, 4)
            if cer > args.max_cer or len(hyp_norm) < 2:
                r["discarded"] = "nemo_cer"
                discarded_counts[r["source"]] += 1
            else:
                kept_counts[r["source"]] += 1
            done_sec += float(r.get("seconds", 0.0))

        done += len(chunk)
        if done % args.save_every < args.batch_size or done == len(todo):
            write_manifest(manifest_path, rows)
            dt = max(time.perf_counter() - t0, 1e-6)
            rtfx = done_sec / dt
            print(
                f"  [{done:,}/{len(todo):,}] {done_sec / 3600:.2f}h / {total_audio_h:.2f}h "
                f"({rtfx:.0f}x RT) | kept={dict(kept_counts)} discarded={dict(discarded_counts)}",
                flush=True,
            )

    print("NeMo agreement filtering complete.")
    for src in sorted(target_sources):
        kept_h = sum(
            float(r["seconds"])
            for r in rows
            if r["split"] == "train" and r["source"] == src and not r.get("discarded")
        ) / 3600.0
        disc_h = sum(
            float(r["seconds"])
            for r in rows
            if r["split"] == "train" and r["source"] == src and r.get("discarded") == "nemo_cer"
        ) / 3600.0
        print(f"  {src:20s}: kept {kept_h:6.2f}h | discarded {disc_h:6.2f}h")


if __name__ == "__main__":
    main()
