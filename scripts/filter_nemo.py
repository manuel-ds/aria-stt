#!/usr/bin/env python3
"""Fast direct-PyTorch offline agreement filter using NVIDIA NeMo 115M (CC-BY-4.0).

Uses a multi-worker PyTorch DataLoader (reading FLACs in parallel across 16 CPU workers) and
calls `asr.preprocessor` (fp32) + `asr.encoder` + `asr.ctc_decoder` (bf16) directly on GPU —
eliminating NeMo Lhotse DataLoader restart overhead (~1,000-2,000x RT on Blackwell/4090!).

Appends lightweight JSONL rows to `<data>/nemo_scores.jsonl` every few thousand clips (100%
resumable, avoids rewriting the 585 MB manifest.jsonl over network storage), then atomically
merges all scores into `manifest.jsonl` once at the end.

Usage:
    /tmp/nemo_venv/bin/python scripts/filter_nemo.py \
        --data /workspace/data/v2 --sources yodas_granary_ast,voxpopuli \
        --max-cer 0.15 --batch-size 96 --num-workers 16
"""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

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


class _FlacDataset(Dataset):
    def __init__(self, data_dir: Path, rows: list[dict], indices: list[int]) -> None:
        self.data_dir = data_dir
        self.rows = rows
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int) -> tuple[int, np.ndarray]:
        row_idx = self.indices[pos]
        wav, _ = sf.read(str(self.data_dir / self.rows[row_idx]["audio"]), dtype="float32", always_2d=False)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        return row_idx, wav


def _collate(items: list[tuple[int, np.ndarray]]) -> tuple[list[int], torch.Tensor, torch.Tensor]:
    idxs = [it[0] for it in items]
    lens = torch.tensor([len(it[1]) for it in items], dtype=torch.long)
    max_len = int(lens.max().item())
    batch = torch.zeros((len(items), max_len), dtype=torch.float32)
    for i, (_, wav) in enumerate(items):
        batch[i, : len(wav)] = torch.from_numpy(wav)
    return idxs, batch, lens


def main() -> None:
    p = argparse.ArgumentParser(description="Fast NeMo 115M CTC agreement filter for Italian ASR manifests.")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--sources", type=str, default="yodas_granary_ast,voxpopuli")
    p.add_argument("--model", type=str, default="nvidia/stt_it_fastconformer_hybrid_large_pc")
    p.add_argument("--max-cer", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--log-every", type=int, default=4000)
    args = p.parse_args()

    manifest_path = args.data / "manifest.jsonl"
    scores_path = args.data / "nemo_scores.jsonl"

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    target_sources = {s.strip() for s in args.sources.split(",") if s.strip()}

    scored_map: dict[str, dict] = {}
    if scores_path.exists():
        for line in scores_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                scored_map[rec["id"]] = rec
        if scored_map:
            print(f"Resuming with {len(scored_map):,} pre-scored clips from {scores_path.name}", flush=True)

    todo = [
        i
        for i, r in enumerate(rows)
        if r["split"] == "train"
        and not r.get("discarded")
        and r["source"] in target_sources
        and "nemo_cer" not in r
        and r["id"] not in scored_map
    ]

    if todo:
        # Sort by duration so each GPU batch has minimal padding waste
        todo.sort(key=lambda i: float(rows[i].get("seconds", 0.0)))
        total_audio_h = sum(float(rows[i].get("seconds", 0.0)) for i in todo) / 3600.0
        print(
            f"Scoring {len(todo):,} clips ({total_audio_h:.2f}h) from {sorted(target_sources)} "
            f"with {args.model} (direct bf16 CTC, batch={args.batch_size}, workers={args.num_workers})...",
            flush=True,
        )

        import nemo.collections.asr as nemo_asr

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        asr = nemo_asr.models.ASRModel.from_pretrained(args.model).cuda().eval()
        tokenizer = asr.tokenizer
        blank_id = int(asr.ctc_decoder.num_classes_with_blank - 1)

        ds = _FlacDataset(args.data, rows, todo)
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            prefetch_factor=4,
            persistent_workers=args.num_workers > 0,
            collate_fn=_collate,
        )

        t0 = time.perf_counter()
        done = 0
        next_log = args.log_every
        done_sec = 0.0
        discarded_counts: Counter[str] = Counter()
        kept_counts: Counter[str] = Counter()

        with scores_path.open("a", encoding="utf-8") as sf_out, torch.inference_mode():
            for row_idxs, wavs, lens in loader:
                wavs_gpu = wavs.cuda(non_blocking=True)
                lens_gpu = lens.cuda(non_blocking=True)

                # Keep STFT/log-Mel preprocessor in fp32; run Conformer encoder + CTC head in bf16
                processed, proc_len = asr.preprocessor(input_signal=wavs_gpu, length=lens_gpu)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    encoded, enc_len = asr.encoder(audio_signal=processed, length=proc_len)
                    log_probs = asr.ctc_decoder(encoder_output=encoded)

                preds = log_probs.argmax(dim=-1).cpu()
                enc_lens = enc_len.cpu().tolist()

                for b_i, row_idx in enumerate(row_idxs):
                    r = rows[row_idx]
                    seq = preds[b_i, : int(enc_lens[b_i])]
                    collapsed = torch.unique_consecutive(seq)
                    ids = [int(x) for x in collapsed.tolist() if x != blank_id]
                    raw_hyp = tokenizer.ids_to_text(ids)

                    ref_norm = normalize_it(r["text"])
                    hyp_norm = normalize_it(raw_hyp)
                    cer = char_cer(ref_norm, hyp_norm)
                    disc = "nemo_cer" if (cer > args.max_cer or len(hyp_norm) < 2) else None
                    rec = {
                        "id": r["id"],
                        "nemo_text": hyp_norm,
                        "nemo_cer": round(cer, 4),
                        "discarded": disc,
                    }
                    scored_map[r["id"]] = rec
                    sf_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if disc:
                        discarded_counts[r["source"]] += 1
                    else:
                        kept_counts[r["source"]] += 1
                    done_sec += float(r.get("seconds", 0.0))

                done += len(row_idxs)
                if done >= next_log or done == len(todo):
                    sf_out.flush()
                    next_log = done + args.log_every
                    dt = max(time.perf_counter() - t0, 1e-6)
                    rtfx = done_sec / dt
                    eta_min = ((total_audio_h * 3600.0 - done_sec) / max(rtfx, 1.0)) / 60.0
                    print(
                        f"  [{done:,}/{len(todo):,}] {done_sec / 3600:.2f}h / {total_audio_h:.2f}h "
                        f"({rtfx:.0f}x RT, ETA {eta_min:.1f}m) | kept={dict(kept_counts)} discarded={dict(discarded_counts)}",
                        flush=True,
                    )
    else:
        print("All eligible clips already scored by NeMo — applying sidecar to manifest.", flush=True)

    applied = 0
    for r in rows:
        rec = scored_map.get(r["id"])
        if rec is None:
            continue
        r["nemo_text"] = rec["nemo_text"]
        r["nemo_cer"] = rec["nemo_cer"]
        if rec["discarded"]:
            r["discarded"] = rec["discarded"]
        applied += 1

    if applied > 0:
        write_manifest(manifest_path, rows)
        print(f"Merged {applied:,} NeMo scores into {manifest_path}", flush=True)

    print("NeMo agreement filtering complete.", flush=True)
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
        print(f"  {src:20s}: kept {kept_h:6.2f}h | discarded {disc_h:6.2f}h", flush=True)


if __name__ == "__main__":
    main()
