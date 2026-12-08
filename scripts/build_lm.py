#!/usr/bin/env python3
"""Build Aria-STT v2 Italian KenLM language models (Light, Max) and Browser 2-gram lexicon.

Exact reproducible recipe used for Aria-STT v2:
  1. Corpus (~200M Italian words, strictly zero test-set leakage):
     - Clean `train` transcripts from `manifest.jsonl` (repeated 3x for spoken domain weighting)
     - 300,000 Italian Wikipedia articles (`wikimedia/wikipedia`, `20231101.it`) normalized with
       `aria_stt.text.normalize_text`
  2. Vocabulary:
     - Top 200,000 words saved to `unigrams.txt` (required alongside `.binary` by `pyctcdecode`)
       and `unigrams_freq.tsv`.
  3. Models (`--profiles light,max,browser`):
     - `light`:   4-gram KenLM (`--prune 0 3 7 12`, `-q 8 -b 8 trie`) -> `lm_4gram_light.binary` (~51 MiB)
     - `max`:     4-gram KenLM (`--prune 0 0 1 2`,  `-q 8 -b 8 trie`) -> `lm_4gram.binary` (~322 MiB)
     - `browser`: 2-gram KenLM (`--prune 0 3`) converted via `scripts/build_lexicon.py`
                  -> `lexicon_2gram.tsv.gz` (~2.8 MB) and `lexicon_1gram.tsv.gz` (~0.9 MB)

Requires KenLM CLI tools (`lmplz`, `build_binary`), `huggingface_hub`, and `pyarrow`.

Usage:
    python scripts/build_lm.py --manifest data/v2/manifest.jsonl --out runs/v2_emformer
    python scripts/build_lm.py --manifest data/v2/manifest.jsonl --out runs/v2_emformer --profiles light
    python scripts/build_lm.py --out runs/v2_emformer --profiles light --kenlm-bin /tmp/kenlm/build/bin
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from aria_stt.text import normalize_text

SENT_SPLIT_RE = re.compile(r"[.!?\n;]+")
WIKI_PARQUET_GLOB = "datasets/wikimedia/wikipedia/20231101.it/train-*.parquet"

PROFILE_PRUNE: dict[str, tuple[str, list[str]]] = {
    "light": ("lm_4gram_light.binary", ["0", "3", "7", "12"]),
    "max": ("lm_4gram.binary", ["0", "0", "1", "2"]),
}


def _resolve_kenlm_tool(name: str, kenlm_bin: Path | None) -> str:
    if kenlm_bin is not None:
        cand = kenlm_bin / name
        if cand.is_file():
            return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise SystemExit(
        f"KenLM binary `{name}` not found in PATH"
        + (f" or {kenlm_bin}" if kenlm_bin else "")
        + ".\nBuild KenLM CLI tools first (https://github.com/kpu/kenlm):\n"
        "  git clone --depth 1 https://github.com/kpu/kenlm.git /tmp/kenlm\n"
        "  cmake -B /tmp/kenlm/build /tmp/kenlm -DCOMPILE_TESTS=OFF -DENABLE_PYTHON=OFF\n"
        "  cmake --build /tmp/kenlm/build --target lmplz build_binary -j4\n"
        "Then pass `--kenlm-bin /tmp/kenlm/build/bin`."
    )


def build_corpus(
    corpus_path: Path,
    out_dir: Path,
    manifest_path: Path | None,
    train_repeat: int,
    wiki_articles: int,
    vocab_size: int,
) -> tuple[int, Path, Path]:
    """Writes normalized training corpus and top-K `unigrams.txt` / `unigrams_freq.tsv`."""
    counts: Counter[str] = Counter()
    n_lines = 0

    with corpus_path.open("w", encoding="utf-8") as out:
        if manifest_path is not None:
            train_lines: list[str] = []
            with manifest_path.open("r", encoding="utf-8") as mf:
                for line in mf:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    # Strictly train split only — never include validation or test splits!
                    if row.get("split") == "train" and not row.get("discarded"):
                        text = str(row.get("text", "")).strip()
                        if len(text) >= 3:
                            train_lines.append(text)
            print(f"[corpus] loaded {len(train_lines):,} clean train lines (x{train_repeat})", flush=True)
            for _ in range(train_repeat):
                for text in train_lines:
                    out.write(text + "\n")
                    counts.update(text.split())
                    n_lines += 1

        if wiki_articles > 0:
            try:
                import pyarrow.parquet as pq
                from huggingface_hub import HfFileSystem
            except ImportError as exc:
                raise SystemExit(
                    "Wikipedia streaming requires `pyarrow` and `huggingface_hub`.\n"
                    "Install with: uv pip install pyarrow huggingface_hub"
                ) from exc

            fs = HfFileSystem()
            parquets = sorted(fs.glob(WIKI_PARQUET_GLOB))
            if not parquets:
                raise SystemExit(f"No parquet shards found at {WIKI_PARQUET_GLOB}")
            print(f"[corpus] streaming up to {wiki_articles:,} Italian Wikipedia articles...", flush=True)

            seen_articles = 0
            for pq_path in parquets:
                with fs.open(pq_path, "rb") as f:
                    pf = pq.ParquetFile(f)
                    for rg in range(pf.num_row_groups):
                        tbl = pf.read_row_group(rg, columns=["text"])
                        for doc in tbl["text"].to_pylist():
                            if not doc:
                                continue
                            seen_articles += 1
                            for seg in SENT_SPLIT_RE.split(doc):
                                seg = seg.strip()
                                if len(seg) < 12 or len(seg) > 400:
                                    continue
                                norm = normalize_text(seg)
                                if len(norm) >= 6:
                                    words = norm.split()
                                    if 2 <= len(words) <= 60:
                                        out.write(norm + "\n")
                                        counts.update(words)
                                        n_lines += 1
                            if seen_articles >= wiki_articles:
                                break
                        if seen_articles >= wiki_articles:
                            break
                print(
                    f"  {pq_path.split('/')[-1]}: wiki_articles={seen_articles:,} total_lines={n_lines:,}",
                    flush=True,
                )
                if seen_articles >= wiki_articles:
                    break

    if n_lines == 0:
        raise SystemExit("Corpus is empty: pass --manifest and/or --wiki-articles > 0.")

    top = counts.most_common(vocab_size)
    freq_path = out_dir / "unigrams_freq.tsv"
    uni_path = out_dir / "unigrams.txt"
    freq_path.write_text("".join(f"{w}\t{c}\n" for w, c in top), encoding="utf-8")
    uni_path.write_text("\n".join(w for w, _ in top) + "\n", encoding="utf-8")
    size_mb = corpus_path.stat().st_size / 1e6
    print(f"[corpus] ready: {n_lines:,} lines ({size_mb:.1f} MB), {len(top):,} unigrams -> {uni_path}", flush=True)
    return n_lines, uni_path, freq_path


def _run_lmplz(
    lmplz_bin: str,
    order: int,
    prune: list[str],
    corpus_path: Path,
    unigrams_path: Path,
    arpa_path: Path,
    memory: str,
    tmp_dir: Path,
) -> None:
    cmd = [
        lmplz_bin,
        "-o",
        str(order),
        "-S",
        memory,
        "-T",
        str(tmp_dir),
        "--discount_fallback",
        "--prune",
        *prune,
        "--limit_vocab_file",
        str(unigrams_path),
    ]
    print(f"[lmplz] {' '.join(cmd)}", flush=True)
    with corpus_path.open("rb") as fin, arpa_path.open("wb") as fout:
        subprocess.run(cmd, stdin=fin, stdout=fout, check=True)


def _run_build_binary(
    build_binary_bin: str,
    arpa_path: Path,
    out_binary: Path,
    tmp_dir: Path,
) -> None:
    cmd = [
        build_binary_bin,
        "-q",
        "8",
        "-b",
        "8",
        "-T",
        str(tmp_dir),
        "trie",
        str(arpa_path),
        str(out_binary),
    ]
    print(f"[build_binary] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    print(f"[done] {out_binary} ({out_binary.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Build Aria-STT v2 Italian KenLM 4-gram and Browser 2-gram LMs.")
    p.add_argument("--out", type=Path, required=True, help="Output directory (e.g. runs/v2_emformer)")
    p.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional Aria-STT manifest.jsonl (uses clean train split only, repeated --train-repeat times)",
    )
    p.add_argument("--train-repeat", type=int, default=3, help="Oversampling factor for clean train transcripts")
    p.add_argument("--wiki-articles", type=int, default=300_000, help="Italian Wikipedia articles to stream")
    p.add_argument("--vocab-size", type=int, default=200_000, help="Top unigram vocabulary size for unigrams.txt")
    p.add_argument(
        "--profiles",
        type=str,
        default="light,max,browser",
        help="Comma-separated profiles to build: light, max, browser",
    )
    p.add_argument("--kenlm-bin", type=Path, default=None, help="Directory containing lmplz and build_binary")
    p.add_argument("--memory", type=str, default="8G", help="Sort RAM budget passed to lmplz -S (e.g. 8G, 16G)")
    p.add_argument("--tmp-dir", type=Path, default=Path(tempfile.gettempdir()), help="Scratch dir for sort/ARPA")
    p.add_argument("--keep-corpus", action="store_true", help="Keep intermediate lm_corpus_v2.txt in --tmp-dir")
    args = p.parse_args()

    profiles = [x.strip().lower() for x in args.profiles.split(",") if x.strip()]
    valid = {"light", "max", "browser"}
    unknown = [x for x in profiles if x not in valid]
    if unknown:
        raise SystemExit(f"Unknown profile(s): {unknown}. Valid choices: light, max, browser.")

    lmplz_bin = _resolve_kenlm_tool("lmplz", args.kenlm_bin)
    need_binary = any(prof in PROFILE_PRUNE for prof in profiles)
    build_binary_bin = _resolve_kenlm_tool("build_binary", args.kenlm_bin) if need_binary else ""

    args.out.mkdir(parents=True, exist_ok=True)
    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = args.tmp_dir / "lm_corpus_v2.txt"

    try:
        _, uni_path, freq_path = build_corpus(
            corpus_path=corpus_path,
            out_dir=args.out,
            manifest_path=args.manifest,
            train_repeat=args.train_repeat,
            wiki_articles=args.wiki_articles,
            vocab_size=args.vocab_size,
        )

        for prof in ("light", "max"):
            if prof not in profiles:
                continue
            fname, prune = PROFILE_PRUNE[prof]
            arpa_path = args.tmp_dir / f"lm_4gram_{prof}.arpa"
            try:
                _run_lmplz(lmplz_bin, 4, prune, corpus_path, uni_path, arpa_path, args.memory, args.tmp_dir)
                _run_build_binary(build_binary_bin, arpa_path, args.out / fname, args.tmp_dir)
            finally:
                arpa_path.unlink(missing_ok=True)

        if "browser" in profiles:
            lex_script = Path(__file__).resolve().with_name("build_lexicon.py")
            arpa_2g = args.tmp_dir / "lm_2gram.arpa"
            try:
                _run_lmplz(lmplz_bin, 2, ["0", "3"], corpus_path, uni_path, arpa_2g, args.memory, args.tmp_dir)
                subprocess.run(
                    [
                        sys.executable,
                        str(lex_script),
                        "--arpa",
                        str(arpa_2g),
                        "--out",
                        str(args.out / "lexicon_2gram.tsv.gz"),
                        "--max-words",
                        "180000",
                        "--max-bigrams",
                        "220000",
                        "--unk-offset",
                        "4.5",
                    ],
                    check=True,
                )
                subprocess.run(
                    [
                        sys.executable,
                        str(lex_script),
                        "--input",
                        str(freq_path),
                        "--out",
                        str(args.out / "lexicon_1gram.tsv.gz"),
                        "--max-words",
                        "180000",
                        "--unk-offset",
                        "5.0",
                    ],
                    check=True,
                )
            finally:
                arpa_2g.unlink(missing_ok=True)
    finally:
        if not args.keep_corpus:
            corpus_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
