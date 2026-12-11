#!/usr/bin/env python3
"""Build compact gzipped 1-gram (~0.5 MB) or KenLM 2-gram (~1.5-2 MB) Italian lexicons for browser CTC beam search.

Modes:
  1. Unigram mode (`--input unigrams.txt` or `unigrams_freq.tsv`):
     Builds `lexicon_1gram.tsv.gz` using Zipf rank probabilities or exact corpus frequencies.
  2. 2-gram KenLM ARPA mode (`--arpa lm_2gram.arpa`):
     Reads Modified Kneser-Ney 1-gram probabilities, backoff weights, and top bigrams directly from
     a KenLM `lmplz -o 2` ARPA file and writes a compact `lexicon_2gram.tsv.gz` (~1.5-2 MB) that
     `web/ctc_decoder.js` evaluates with exact KenLM backoff math (zero WASM, zero C++!).

Usage:
    python scripts/build_lexicon.py --input runs/v1_final/unigrams.txt --out runs/v1_final/lexicon_1gram.tsv.gz
    python scripts/build_lexicon.py --arpa runs/v2_emformer/lm_2gram.arpa --out runs/v2_emformer/lexicon_2gram.tsv.gz
"""

from __future__ import annotations

import argparse
import gzip
import math
from pathlib import Path


def build_lexicon(
    input_path: Path,
    out_path: Path,
    max_words: int = 120_000,
    zipf_s: float = 1.07,
    unk_offset: float = 5.5,
) -> dict[str, float | int | str]:
    raw_lines = [line.strip() for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    entries: list[tuple[str, float]] = []
    seen: set[str] = set()

    has_counts = bool(raw_lines) and "\t" in raw_lines[0]

    if has_counts:
        counts: list[tuple[str, float]] = []
        for line in raw_lines:
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            word = parts[0].strip().lower()
            if not word or word in seen or " " in word:
                continue
            try:
                cnt = float(parts[1])
            except ValueError:
                continue
            if cnt <= 0:
                continue
            seen.add(word)
            counts.append((word, cnt))
        counts.sort(key=lambda kv: kv[1], reverse=True)
        counts = counts[:max_words]
        total = sum(c for _, c in counts) + 1.0
        entries = [(w, math.log10(c / total)) for w, c in counts]
        source = "counts"
    else:
        words: list[str] = []
        for line in raw_lines:
            word = line.split()[0].strip().lower()
            if not word or word in seen:
                continue
            seen.add(word)
            words.append(word)
            if len(words) >= max_words:
                break
        weights = [(rank + 2.7) ** (-zipf_s) for rank in range(1, len(words) + 1)]
        total = sum(weights)
        entries = [(w, math.log10(wt / total)) for w, wt in zip(words, weights)]
        source = "zipf"

    if not entries:
        raise ValueError(f"No valid lexicon words found in {input_path}")

    min_lp = min(lp for _, lp in entries)
    unk_lp = round(min_lp - unk_offset, 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = f"# format=1gram unk={unk_lp:.2f} count={len(entries)} source={source}\n"
    body = "".join(f"{w}\t{lp:.2f}\n" for w, lp in entries)
    with gzip.open(out_path, "wb", compresslevel=9) as f:
        f.write((header + body).encode("utf-8"))

    size_kb = out_path.stat().st_size / 1024.0
    return {
        "format": "1gram",
        "count": len(entries),
        "bigrams": 0,
        "source": source,
        "unk_log10p": unk_lp,
        "size_kb": round(size_kb, 1),
    }


def build_bigram_from_arpa(
    arpa_path: Path,
    out_path: Path,
    max_words: int = 200_000,
    max_bigrams: int = 200_000,
    unk_offset: float = 4.0,
) -> dict[str, float | int | str]:
    """Converts a KenLM 2-gram ARPA file into a compact gzipped TSV for `web/ctc_decoder.js`."""
    section = 0
    unigrams: list[tuple[str, float, float]] = []
    bigrams: list[tuple[str, str, float]] = []
    unk_arpa: float | None = None

    with arpa_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line == "\\1-grams:":
                section = 1
                continue
            if line == "\\2-grams:":
                section = 2
                continue
            if line.startswith("\\"):
                section = 0
                continue

            if section == 1:
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                lp = float(parts[0])
                word = parts[1].strip()
                bo = float(parts[2]) if len(parts) >= 3 else 0.0
                if word == "<unk>":
                    unk_arpa = lp
                    continue
                if word in ("<s>", "</s>"):
                    continue
                unigrams.append((word, lp, bo))
            elif section == 2:
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                lp = float(parts[0])
                pair = parts[1].strip().split(" ")
                if len(pair) != 2:
                    continue
                w1, w2 = pair
                if w1 in ("<unk>", "</s>") or w2 in ("<unk>", "<s>", "</s>"):
                    continue
                bigrams.append((w1, w2, lp))

    if not unigrams:
        raise ValueError(f"No 1-grams found in ARPA file {arpa_path}")

    # Keep highest-probability unigrams and bigrams whose constituent words are kept
    unigrams.sort(key=lambda t: t[1], reverse=True)
    unigrams = unigrams[:max_words]
    kept = {w for w, _, _ in unigrams}
    kept.add("<s>")

    # Rank bigrams by joint-like relevance `P(w2 | w1) + 0.5 * P(w1)` so common spoken pairs survive pruning
    ug_lp = {w: lp for w, lp, _ in unigrams}
    ug_lp["<s>"] = 0.0
    filtered_bg = [
        (w1, w2, lp)
        for w1, w2, lp in bigrams
        if w1 in kept and w2 in kept
    ]
    filtered_bg.sort(key=lambda t: t[2] + 0.5 * ug_lp.get(t[0], -6.0), reverse=True)
    filtered_bg = filtered_bg[:max_bigrams]

    min_lp = min(lp for _, lp, _ in unigrams)
    unk_lp = round((unk_arpa - unk_offset) if unk_arpa is not None else (min_lp - unk_offset), 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# format=2gram unk={unk_lp:.2f} count={len(unigrams)} bigrams={len(filtered_bg)} source=arpa\n", "[1]\n"]
    for w, lp, bo in unigrams:
        if abs(bo) >= 0.005:
            lines.append(f"{w}\t{lp:.2f}\t{bo:.2f}\n")
        else:
            lines.append(f"{w}\t{lp:.2f}\n")
    lines.append("[2]\n")
    for w1, w2, lp in filtered_bg:
        lines.append(f"{w1} {w2}\t{lp:.2f}\n")

    with gzip.open(out_path, "wb", compresslevel=9) as f:
        f.write("".join(lines).encode("utf-8"))

    size_kb = out_path.stat().st_size / 1024.0
    return {
        "format": "2gram",
        "count": len(unigrams),
        "bigrams": len(filtered_bg),
        "source": "arpa",
        "unk_log10p": unk_lp,
        "size_kb": round(size_kb, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build compact gzipped 1-gram or 2-gram Italian lexicon for Aria-stt")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="Path to unigrams.txt or unigrams_freq.tsv (1-gram mode)")
    src.add_argument("--arpa", type=Path, help="Path to KenLM 2-gram .arpa file (2-gram mode)")
    p.add_argument("--out", type=Path, required=True, help="Output .tsv.gz path")
    p.add_argument("--max-words", type=int, default=150_000)
    p.add_argument("--max-bigrams", type=int, default=200_000)
    p.add_argument("--zipf-s", type=float, default=1.07)
    p.add_argument("--unk-offset", type=float, default=5.5)
    args = p.parse_args()

    if args.arpa is not None:
        stats = build_bigram_from_arpa(
            arpa_path=args.arpa,
            out_path=args.out,
            max_words=args.max_words,
            max_bigrams=args.max_bigrams,
            unk_offset=args.unk_offset,
        )
    else:
        stats = build_lexicon(
            input_path=args.input,
            out_path=args.out,
            max_words=args.max_words,
            zipf_s=args.zipf_s,
            unk_offset=args.unk_offset,
        )
    print(
        f"[lexicon:{stats['format']}] {args.out}: {stats['count']:,} unigrams, "
        f"{stats['bigrams']:,} bigrams ({stats['source']}), "
        f"unk={stats['unk_log10p']}, {stats['size_kb']:.1f} KB gzipped"
    )


if __name__ == "__main__":
    main()
