"""Baseline benchmark: Aria-stt against Whisper (faster-whisper) and Vosk on the same held-out test clips.

Usage:
    # 1. the held-out test sets only (same deterministic clips as the pod runs: FLEURS and MInDS-14 in full,
    #    2h of CV / MLS / VoxPopuli test)
    uv run --group data python -m aria_stt.dataset download --out data/bench \
        --sources fleurs,minds14,mls,voxpopuli,common_voice --max-hours 0 --val-hours 0 --test-hours 2

    # 2. run engines (results are cached per clip: re-running only computes what is missing)
    uv run --group bench python -m aria_stt.bench --data data/bench \
        --engines aria:runs/v1_phonemes/best.safetensors,whisper-tiny,whisper-base,vosk-small

    # 3. tables only, from the cache
    uv run python -m aria_stt.bench --data data/bench

Every engine is scored on the same clips with the same text pipeline: numbers written in digits are spelled
out in Italian on both sides ("alle 8" -> "alle otto", "1998" -> "millenovecentonovantotto": Whisper writes
digits, Aria and Vosk write words), then aria_stt.text.normalize_text. Three views:
    clean      only clips whose raw reference has no digits or symbols: the headline number, since spelling
               out numbers, times, prices or units is never perfect
    all        every clip
    clean_na   clean, with Italian accents folded on both sides as well (closer to the Whisper / Open ASR
               Leaderboard normalizer, which strips diacritics)
Speed is measured on CPU with --threads (default 1, as in aria_stt.eval); model loading and a 2-clip warm-up
are excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import unicodedata
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

from aria_stt.audio import SR, read_audio
from aria_stt.dataset import read_manifest
from aria_stt.text import cer_counts, edit_ops, has_digits_or_symbols, normalize_text

SOURCE_ORDER = (
    "fleurs",
    "minds14",
    "mls",
    "voxpopuli",
    "common_voice",
    "yodas_granary",
    "yodas_granary_ast",
)
WHISPER_PARAMS = {
    "tiny": "39M",
    "base": "74M",
    "small": "244M",
    "medium": "769M",
    "large-v3": "1550M",
}
VOSK_URLS = {
    "vosk-small": "https://alphacephei.com/vosk/models/vosk-model-small-it-0.22.zip"
}
MODELS_DIR = Path("data/bench_models")


# ---------------------------------------------------------------------------
# Engines: each one turns a 16 kHz mono float32 waveform into raw text
# ---------------------------------------------------------------------------


class AriaEngine:
    def __init__(
        self,
        model_path: Path,
        threads: int,
        lm_path: Path | None = None,
        beam_width: int = 32,
    ) -> None:
        from aria_stt.audio import LogMelSpectrogram
        from aria_stt.dataset import load_mel_stats
        from aria_stt.decode import CTCDecoder
        from aria_stt.model import count_parameters, load_model
        from aria_stt.text import Tokenizer

        torch.set_num_threads(threads)
        run_dir = model_path.parent
        self.decoder = CTCDecoder(
            Tokenizer.load(run_dir / "tokenizer.json"),
            lm_path=lm_path,
            beam_width=beam_width,
            alpha=0.35,
            beta=1.0,
        )
        self.model = load_model(model_path, map_location="cpu").eval()
        self.mel_fn = LogMelSpectrogram(pad_mode=self.model.c.mel_pad_mode)
        self.mel_fn.set_stats(*load_mel_stats(run_dir))
        stem = model_path.stem if model_path.stem != "best" else run_dir.name
        self.name = f"aria-{stem}" + ("-lm" if lm_path else "")
        self.meta = {
            "params": f"{count_parameters(self.model) / 1e6:.1f}M",
            "decoder": "beam+LM" if lm_path else "greedy",
            "checkpoint_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest()[
                :16
            ],
        }

    def __call__(self, wav: np.ndarray) -> str:
        with torch.inference_mode():
            mel, ml = self.mel_fn(torch.from_numpy(wav).unsqueeze(0))
            out = self.model(mel, ml)
            return self.decoder.decode_logits(out["logits"], out["lengths"])[0]  # type: ignore[arg-type]


class AriaOnnxEngine:
    def __init__(
        self,
        onnx_path: Path,
        threads: int,
        lm_path: Path | None = None,
        beam_width: int = 32,
    ) -> None:
        import onnxruntime as ort

        from aria_stt.audio import LogMelSpectrogram
        from aria_stt.dataset import load_mel_stats
        from aria_stt.decode import CTCDecoder
        from aria_stt.text import Tokenizer

        torch.set_num_threads(threads)
        run_dir = onnx_path.parent
        self.decoder = CTCDecoder(
            Tokenizer.load(run_dir / "tokenizer.json"),
            lm_path=lm_path,
            beam_width=beam_width,
            alpha=0.35,
            beta=1.0,
        )
        self.mel_fn = LogMelSpectrogram()
        self.mel_fn.set_stats(*load_mel_stats(run_dir))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        mb = onnx_path.stat().st_size / 1e6
        self.name = f"aria-{run_dir.name}-{onnx_path.stem}" + ("-lm" if lm_path else "")
        self.meta = {
            "params": f"{mb:.1f} MB ONNX",
            "decoder": "beam+LM" if lm_path else "greedy (ONNX)",
            "checkpoint_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest()[:16],
        }

    def __call__(self, wav: np.ndarray) -> str:
        with torch.inference_mode():
            mel, ml = self.mel_fn(torch.from_numpy(wav).unsqueeze(0))
        logits, out_lens = self.sess.run(
            ["logits", "lengths"],
            {"mel": mel.numpy(), "mel_lengths": ml.numpy()},
        )
        return self.decoder.decode_logits(
            torch.from_numpy(logits), torch.from_numpy(out_lens)
        )[0]


class WhisperEngine:
    def __init__(self, size: str, threads: int, beam_size: int) -> None:
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            size, device="cpu", compute_type="int8", cpu_threads=threads, num_workers=1
        )
        self.beam_size = beam_size
        self.name = f"whisper-{size}"
        self.meta = {
            "params": WHISPER_PARAMS.get(size, "?"),
            "decoder": f"beam {beam_size}, int8 (faster-whisper)",
        }

    def __call__(self, wav: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            wav,
            language="it",
            task="transcribe",
            beam_size=self.beam_size,
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,
        )
        return " ".join(s.text.strip() for s in segments)


class VoskEngine:
    def __init__(self, model_dir: Path) -> None:
        import vosk

        vosk.SetLogLevel(-1)
        self._vosk = vosk
        self.model = vosk.Model(str(model_dir))
        self.name = "vosk-" + model_dir.name.removeprefix("vosk-model-")
        mb = sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file()) / 1e6
        self.meta = {"params": f"{mb:.0f} MB on disk", "decoder": "Kaldi WFST"}

    def __call__(self, wav: np.ndarray) -> str:
        rec = self._vosk.KaldiRecognizer(self.model, SR)
        pcm = (np.clip(wav, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        parts: list[str] = []
        for i in range(0, len(pcm), 8000):
            if rec.AcceptWaveform(
                pcm[i : i + 8000]
            ):  # an endpoint closes a segment: keep its text
                parts.append(json.loads(rec.Result()).get("text", ""))
        parts.append(json.loads(rec.FinalResult()).get("text", ""))
        return " ".join(p for p in parts if p)


def _ensure_vosk(name: str) -> Path:
    url = VOSK_URLS[name]
    target = MODELS_DIR / Path(url).stem
    if (target / "am").exists() or (target / "conf").exists():
        return target
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = MODELS_DIR / Path(url).name
    print(f"[vosk] downloading {url}")
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(MODELS_DIR)  # zipfile strips absolute paths and '..' components
    zip_path.unlink()
    return target


def build_engine(
    spec: str, threads: int, beam_size: int, lm_path: Path | None
) -> AriaEngine | AriaOnnxEngine | WhisperEngine | VoskEngine:
    if spec.startswith("aria-onnx:"):
        return AriaOnnxEngine(Path(spec.split(":", 1)[1]), threads, lm_path=lm_path)
    if spec.startswith("aria:"):
        return AriaEngine(Path(spec.split(":", 1)[1]), threads, lm_path=lm_path)
    if spec.startswith("whisper-"):
        return WhisperEngine(spec.removeprefix("whisper-"), threads, beam_size)
    if spec in VOSK_URLS:
        return VoskEngine(_ensure_vosk(spec))
    if spec.startswith("vosk:"):
        return VoskEngine(Path(spec.split(":", 1)[1]))
    raise SystemExit(
        f"Unknown engine {spec!r} (use aria:<best.safetensors>, whisper-<size>, vosk-small or vosk:<dir>)"
    )


# ---------------------------------------------------------------------------
# Running (cached per clip) and scoring
# ---------------------------------------------------------------------------


def test_rows(data_dir: Path) -> dict[str, list[dict]]:
    by_source: dict[str, list[dict]] = {}
    for r in read_manifest(data_dir):
        if r["split"] == "test" and not r.get("discarded"):
            by_source.setdefault(r["source"], []).append(r)
    order = {s: i for i, s in enumerate(SOURCE_ORDER)}
    return dict(sorted(by_source.items(), key=lambda kv: order.get(kv[0], 99)))


def run_engine(
    engine,
    data_dir: Path,
    rows_by_source: dict[str, list[dict]],
    out_root: Path,
    max_samples: int,
) -> None:
    out_dir = out_root / engine.name
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    old_sha = (
        json.loads(meta_path.read_text()).get("checkpoint_sha256")
        if meta_path.exists()
        else None
    )
    new_sha = engine.meta.get("checkpoint_sha256")
    if old_sha and new_sha and old_sha != new_sha:
        # Same run folder, new weights (e.g. epoch 10 -> epoch 20 of runs/v1_phonemes): never mix cached hypotheses
        raise SystemExit(
            f"{out_dir} holds results of another checkpoint (sha {old_sha}, now {new_sha}): "
            "copy the new checkpoint with its tokenizer.json and mel_stats.json into its own run folder, "
            "or move the old results away."
        )
    meta_path.write_text(json.dumps(engine.meta, indent=1))
    warm = next(iter(rows_by_source.values()))[:2]
    for r in warm:  # untimed warm-up
        engine(read_audio(data_dir / r["audio"], target_sr=SR))

    for source, rows in rows_by_source.items():
        rows = rows[:max_samples] if max_samples > 0 else rows
        cache = out_dir / f"{source}.jsonl"
        done = (
            {json.loads(line)["id"] for line in cache.open()}
            if cache.exists()
            else set()
        )
        todo = [r for r in rows if r["id"] not in done]
        if not todo:
            print(f"[{engine.name}] {source}: cached ({len(done)} clips)")
            continue
        print(
            f"[{engine.name}] {source}: {len(todo)} clips to run ({len(done)} cached)"
        )
        audio_s = infer_s = 0.0
        with cache.open("a") as f:
            for i, r in enumerate(todo, 1):
                wav = read_audio(data_dir / r["audio"], target_sr=SR)
                t0 = time.perf_counter()
                hyp = engine(wav)
                dt = time.perf_counter() - t0
                audio_s += len(wav) / SR
                infer_s += dt
                f.write(
                    json.dumps(
                        {
                            "id": r["id"],
                            "seconds": round(len(wav) / SR, 3),
                            "infer_s": round(dt, 4),
                            "hyp": hyp,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                if i % 100 == 0 or i == len(todo):
                    f.flush()
                    print(f"   {i}/{len(todo)}  {audio_s / max(infer_s, 1e-9):.1f}x RT")


_NUMBER_RE = re.compile(r"(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+))?(\s*%)?")


def spell_numbers(text: str) -> str:
    """Spells out digits in Italian words: 'alle 8' -> 'alle otto', '1.500' -> 'millecinquecento', '3,5%' -> 'tre virgola cinque per cento'."""
    from num2words import num2words

    def repl(m: re.Match) -> str:
        out = num2words(int(m.group(1).replace(".", "")), lang="it")
        if m.group(2):
            dec = m.group(2)
            zeros = len(dec) - len(dec.lstrip("0"))
            out += (
                " virgola "
                + "zero " * zeros
                + (num2words(int(dec), lang="it") if dec.strip("0") else "")
            )
        if m.group(3):
            out += " per cento"
        return f" {out.strip()} "

    return _NUMBER_RE.sub(repl, text)


def _fold(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)
    )


def score(rows: list[dict], hyps: dict[str, dict]) -> dict:
    acc = {k: [0, 0] for k in ("all", "clean", "clean_na", "cer_clean")}
    n_clips = {"all": 0, "clean": 0}
    audio_s = infer_s = 0.0
    for r in rows:
        h = hyps.get(r["id"])
        if h is None:
            continue
        raw_ref = r.get("raw_text", r["text"])
        ref, hyp = (
            normalize_text(spell_numbers(raw_ref)),
            normalize_text(spell_numbers(h["hyp"])),
        )
        clean = not has_digits_or_symbols(raw_ref)
        views = [("all", ref, hyp)]
        if clean:
            views += [("clean", ref, hyp), ("clean_na", _fold(ref), _fold(hyp))]
            c_e, c_n = cer_counts(ref, hyp, normalize=False)
            acc["cer_clean"][0] += c_e
            acc["cer_clean"][1] += c_n
            n_clips["clean"] += 1
        for view, rf, hy in views:
            s, d, i = edit_ops(rf.split(), hy.split())
            acc[view][0] += s + d + i
            acc[view][1] += len(rf.split())
        n_clips["all"] += 1
        audio_s += h["seconds"]
        infer_s += h["infer_s"]
    out = {k: 100.0 * e / n if n else float("nan") for k, (e, n) in acc.items()}
    out.update(
        clips=n_clips["all"],
        clean_clips=n_clips["clean"],
        audio_s=audio_s,
        infer_s=infer_s,
    )
    return out


def summarize(
    rows_by_source: dict[str, list[dict]], out_root: Path, threads: int
) -> str:
    engines = (
        sorted(p for p in out_root.iterdir() if p.is_dir() and any(p.glob("*.jsonl")))
        if out_root.exists()
        else []
    )
    if not engines:
        return "No cached results yet."
    sources = list(rows_by_source)
    results: dict[str, dict[str, dict]] = {}
    metas: dict[str, dict] = {}
    for e in engines:
        metas[e.name] = (
            json.loads((e / "meta.json").read_text())
            if (e / "meta.json").exists()
            else {}
        )
        for s in sources:
            cache = e / f"{s}.jsonl"
            if cache.exists():
                hyps = {h["id"]: h for h in map(json.loads, cache.open())}
                results.setdefault(e.name, {})[s] = score(rows_by_source[s], hyps)

    def cell(per_src: dict[str, dict], source: str, key: str) -> str:
        res = per_src.get(source)
        if not res or not res["clips"]:
            return "–"
        partial = "*" if res["clips"] < len(rows_by_source[source]) else ""
        return f"{res[key]:.1f}{partial}"

    lines: list[str] = []
    titles = {
        "clean": "WER % — clean (references without digits/symbols): the headline number",
        "all": "WER % — all clips (numbers spelled out on both sides)",
        "clean_na": "WER % — clean, accents folded (≈ Whisper / Open ASR Leaderboard normalization)",
        "cer_clean": "CER % — clean",
    }
    for key, title in titles.items():
        lines += [
            f"### {title}",
            "",
            "| engine | size | decoder | " + " | ".join(sources) + " | RTFx |",
            "|---|---|---|" + "---:|" * (len(sources) + 1),
        ]
        for name, per_src in results.items():
            a = sum(r["audio_s"] for r in per_src.values())
            t = sum(r["infer_s"] for r in per_src.values())
            m = metas.get(name, {})
            lines.append(
                f"| {name} | {m.get('params', '?')} | {m.get('decoder', '?')} | "
                + " | ".join(cell(per_src, s, key) for s in sources)
                + f" | {a / max(t, 1e-9):.0f}× |"
            )
        lines.append("")
    counts = " · ".join(
        f"{s}: {len(rows)} clips ({sum(1 for r in rows if not has_digits_or_symbols(r.get('raw_text', r['text'])))} clean)"
        for s, rows in rows_by_source.items()
    )
    lines += [
        f"Test clips — {counts}.",
        f"RTFx = audio seconds / compute seconds on CPU, {threads} thread(s). `*` = partial run.",
    ]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(
        prog="python -m aria_stt.bench",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data", type=Path, default=Path("data/bench"))
    p.add_argument(
        "--engines",
        type=str,
        default="",
        help="Comma list: aria:<best.safetensors>, whisper-tiny, whisper-base, vosk-small ...",
    )
    p.add_argument(
        "--sources",
        type=str,
        default="",
        help="Comma list of test sources (default: all in the manifest).",
    )
    p.add_argument("--out", type=Path, default=Path("runs/bench"))
    p.add_argument("--threads", type=int, default=1)
    p.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Whisper beam size (5 is the usual default).",
    )
    p.add_argument(
        "--lm", type=Path, default=None, help="Optional KenLM for the Aria engines."
    )
    p.add_argument(
        "--max-samples",
        type=int,
        default=-1,
        help="Per source, for a quick smoke test.",
    )
    args = p.parse_args()

    rows_by_source = test_rows(args.data)
    if args.sources:
        keep = {s.strip() for s in args.sources.split(",")}
        rows_by_source = {s: r for s, r in rows_by_source.items() if s in keep}
    if not rows_by_source:
        raise SystemExit(
            f"No test clips in {args.data}: download them first (see --help)."
        )

    for spec in filter(None, (s.strip() for s in args.engines.split(","))):
        engine = build_engine(spec, args.threads, args.beam_size, args.lm)
        run_engine(engine, args.data, rows_by_source, args.out, args.max_samples)
        del engine

    table = summarize(rows_by_source, args.out, args.threads)
    (args.out / "summary.md").parent.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.md").write_text(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
