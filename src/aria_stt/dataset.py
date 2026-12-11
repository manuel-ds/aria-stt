"""Dataset preparation, manifest I/O, length-bucketed batching, and DataLoader for Aria-stt.

CLI commands (`uv run python -m aria_stt.dataset <cmd>`):
  download      Stream public Italian Parquet datasets from Hugging Face into DATA/audio/*.flac + manifest.jsonl
  import-local  Import a local manifest/audio folder (e.g. voice/data/trial) for fast Mac experiments
  prepare       Train BPE tokenizer, compute global Mel stats, validate CTC length constraints
  phonemes      Annotate Italian phonemes on manifest.jsonl using aria-tts's MIT phonemizer (for 2-stage InterCTC)
  filter        Level-1 Teacher filter (Qwen3-ASR or Whisper) to discard noisy clips or pseudo-label
  summary       Print per-source and per-split hours, clip counts, speakers, and discard reasons

Dataset directory layout:
  DATA/manifest.jsonl   one JSON row per clip (id, audio, text, raw_text, seconds, speaker, source, split, ...)
  DATA/audio/<id>.flac  mono 16 kHz lossless FLAC audio (~4x smaller than WAV)
  DATA/tokenizer.json   compact pure-Python BPE tokenizer (blank=0)
  DATA/mel_stats.json   global fixed mean/std for the 80 Mel bands (computed on train split only)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler

from aria_stt.audio import (
    SR,
    LogMelSpectrogram,
    _pink_noise,
    augment_waveform,
    read_audio,
    resample,
)
from aria_stt.model import subsampled_lengths
from aria_stt.text import Tokenizer, cer_counts, has_digits_or_symbols, normalize_text

# Verified public, non-gated Parquet-backed Italian ASR datasets on Hugging Face
SOURCES: dict[str, dict] = {
    "common_voice": {
        "repo": "fixie-ai/common_voice_17_0",
        "config": "it",
        "splits": {"train": "train", "validation": "validation", "test": "test"},
        "text_keys": ("sentence", "text"),
        "speaker_keys": ("client_id", "speaker_id"),
    },
    "mls": {
        "repo": "facebook/multilingual_librispeech",
        "config": "italian",
        "splits": {"train": "train", "validation": "dev", "test": "test"},
        "text_keys": ("transcript", "text"),
        "speaker_keys": ("speaker_id",),
    },
    "voxpopuli": {
        "repo": "facebook/voxpopuli",
        "config": "it",
        "splits": {"train": "train", "validation": "validation", "test": "test"},
        "text_keys": ("normalized_text", "raw_text", "text"),
        "speaker_keys": ("speaker_id",),
    },
    "fleurs": {
        "repo": "google/fleurs",
        "config": "it_it",
        # FLEURS is strictly held out for evaluation (never added to train!)
        "splits": {"test": "test"},
        "text_keys": ("transcription", "raw_transcription", "text"),
        "speaker_keys": ("id",),
        "full_test": True,
    },
    "minds14": {
        "repo": "PolyAI/minds14",
        "config": "it-IT",
        # MInDS-14 (CC-BY-4.0, 8 kHz phone-like spontaneous Italian) is strictly held out for test!
        "splits": {"test": "train"},
        "text_keys": ("transcription", "text"),
        "speaker_keys": ("path",),
        "full_test": True,
    },
    "yodas_granary": {
        "repo": "espnet/yodas-granary",
        "config": "Italian",
        # Single CC-BY-3.0 YouTube/podcast split deterministically partitioned by original_audio_id (zero video leakage)
        "splits": {"train": "asr_only", "validation": "asr_only", "test": "asr_only"},
        "single_pass_split": "asr_only",
        "text_keys": ("text",),
        "speaker_keys": ("original_audio_id", "utt_id"),
        "quality_guard": True,
    },
    "yodas_granary_ast": {
        "repo": "espnet/yodas-granary",
        "config": "Italian",
        # Main ~1000h CC-BY-3.0 conversational YouTube Italian split (longer 5-18s utterances, grouped by video)
        "splits": {"train": "ast", "validation": "ast", "test": "ast"},
        "single_pass_split": "ast",
        "text_keys": ("text",),
        "speaker_keys": ("original_audio_id", "utt_id"),
        "quality_guard": True,
    },
}

MIN_SECONDS = 0.5
MAX_SECONDS = 20.0
MIN_CHARS = 2


# ---------------------------------------------------------------------------
# Manifest & metadata helpers
# ---------------------------------------------------------------------------


def read_manifest(data_dir: str | Path) -> list[dict]:
    path = Path(data_dir) / "manifest.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_manifest(data_dir: str | Path, rows: list[dict]) -> None:
    path = Path(data_dir) / "manifest.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_manifest(data_dir: str | Path, new_rows: list[dict]) -> None:
    """O(1) incremental append used during large streaming downloads (hundreds of thousands of clips)."""
    if not new_rows:
        return
    path = Path(data_dir) / "manifest.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in new_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _hash_split(group_key: str) -> str:
    """Deterministically assigns a speaker/video ID to test (1%), validation (1%), or train (98%)."""
    bucket = int.from_bytes(hashlib.md5(group_key.encode("utf-8")).digest()[:4], "little") % 1000
    if bucket < 10:
        return "test"
    if bucket < 20:
        return "validation"
    return "train"


def _is_clean_transcript(text: str, secs: float) -> bool:
    """Cheap sanity filter for in-the-wild YouTube clips (bad speaking rate or looping hallucinations)."""
    if len(text) < MIN_CHARS or secs <= 0.0:
        return False
    cps = len(text) / secs
    if cps < 3.0 or cps > 26.0:
        return False
    words = text.split()
    run = 1
    for prev, cur in itertools.pairwise(words):
        run = run + 1 if cur == prev else 1
        if run >= 4:
            return False
    return True


def save_mel_stats(data_dir: str | Path, mean: torch.Tensor, std: torch.Tensor) -> None:
    payload = {"mean": [float(v) for v in mean.tolist()], "std": [float(v) for v in std.tolist()]}
    (Path(data_dir) / "mel_stats.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")


def load_mel_stats(data_dir: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    data = json.loads((Path(data_dir) / "mel_stats.json").read_text(encoding="utf-8"))
    return torch.tensor(data["mean"], dtype=torch.float32), torch.tensor(data["std"], dtype=torch.float32)


def min_ctc_frames(target_ids: list[int]) -> int:
    """Minimum encoder frames needed by CTC for `target_ids` (counting mandatory blanks between duplicates)."""
    if not target_ids:
        return 0
    dups = sum(1 for a, b in itertools.pairwise(target_ids) if a == b)
    return len(target_ids) + dups


# ---------------------------------------------------------------------------
# Download / Import
# ---------------------------------------------------------------------------


class _AsyncFlacWriter:
    """Bounded thread pool for concurrent FLAC writes (hides network-volume open/write latency)."""

    def __init__(self, max_workers: int = 6, max_pending: int = 32):
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._pending: list[Future] = []
        self._max_pending = max_pending

    def submit(self, path: str, wav: np.ndarray) -> None:
        self._pending.append(self._pool.submit(sf.write, path, wav, SR, format="FLAC", subtype="PCM_16"))
        if len(self._pending) >= self._max_pending:
            self.flush()

    def flush(self) -> None:
        if not self._pending:
            return
        pending, self._pending = self._pending, []
        for fut in pending:
            fut.result()

    def close(self) -> None:
        self._pool.shutdown(wait=True)


def _decode_hf_audio(audio_obj: dict) -> tuple[np.ndarray, int]:
    """Decodes an HF datasets audio entry (either decoded dict with array/sampling_rate or raw bytes)."""
    if "array" in audio_obj and audio_obj["array"] is not None:
        arr = np.asarray(audio_obj["array"], dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        return arr, int(audio_obj["sampling_rate"])
    if audio_obj.get("bytes"):
        arr, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32", always_2d=True)
        return arr.mean(axis=1), int(sr)
    if audio_obj.get("path"):
        arr, sr = sf.read(audio_obj["path"], dtype="float32", always_2d=True)
        return arr.mean(axis=1), int(sr)
    raise ValueError("Unsupported HF audio object format")


def _first_field(row: dict, keys: tuple[str, ...], default: str = "") -> str:
    for k in keys:
        val = row.get(k)
        if val is not None and str(val).strip():
            return str(val).strip()
    return default


def download_sources(
    out_dir: Path,
    sources: list[str],
    train_hours_per_source: dict[str, float],
    val_hours_per_source: float = 1.5,
    test_hours_per_source: float = 2.0,
) -> list[dict]:
    """Streams public Italian HF datasets and saves mono 16 kHz FLAC clips + manifest.jsonl."""
    from datasets import Audio, load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    existing = read_manifest(out_dir)
    seen_ids = {r["id"] for r in existing}
    rows = list(existing)

    for src_name in sources:
        if src_name not in SOURCES:
            raise ValueError(f"Unknown source {src_name!r}; choose from {sorted(SOURCES)}")
        spec = SOURCES[src_name]

        # Single-pass deterministic video-grouped split (e.g. yodas_granary has one `asr_only` HF split)
        if "single_pass_split" in spec:
            hf_split = spec["single_pass_split"]
            caps = {
                "train": train_hours_per_source.get(src_name, 0.0) * 3600.0,
                "validation": val_hours_per_source * 3600.0,
                "test": test_hours_per_source * 3600.0,
            }
            acc = {
                sp: sum(r["seconds"] for r in rows if r["source"] == src_name and r["split"] == sp and not r.get("discarded"))
                for sp in ("train", "validation", "test")
            }
            if all(acc[sp] >= caps[sp] for sp in caps):
                print(
                    f"[skip] {src_name}: already have "
                    + ", ".join(f"{sp}={acc[sp] / 3600:.2f}h" for sp in ("train", "validation", "test"))
                )
                continue

            print(
                f"[download] {src_name} ({spec['repo']} / {spec['config']} / {hf_split}) -> "
                f"train={caps['train'] / 3600:.1f}h val={caps['validation'] / 3600:.1f}h test={caps['test'] / 3600:.1f}h"
            )
            for attempt in range(6):
                pending: list[dict] = []
                writer = _AsyncFlacWriter(max_workers=6, max_pending=32)
                try:
                    ds = load_dataset(spec["repo"], spec["config"], split=hf_split, streaming=True)
                    ds = ds.cast_column("audio", Audio(decode=False))
                    added = 0
                    for idx, item in enumerate(ds):
                        if all(acc[sp] >= caps[sp] for sp in caps):
                            break
                        group_key = _first_field(item, spec["speaker_keys"], default=str(idx))
                        target_split = _hash_split(group_key)
                        if acc[target_split] >= caps[target_split]:
                            continue
                        clip_id = f"{src_name}_{target_split}_{idx:07d}"
                        if clip_id in seen_ids:
                            continue
                        raw_text = _first_field(item, spec["text_keys"])
                        if target_split != "test" and has_digits_or_symbols(raw_text):
                            continue
                        text = normalize_text(raw_text)
                        if len(text) < MIN_CHARS:
                            continue
                        dur_hint = item.get("duration")
                        if dur_hint is not None and (float(dur_hint) < MIN_SECONDS or float(dur_hint) > MAX_SECONDS):
                            continue
                        try:
                            wav, sr = _decode_hf_audio(item["audio"])
                        except (ValueError, RuntimeError, OSError) as exc:
                            print(f"   [warn] skipping unreadable audio {clip_id}: {exc}")
                            continue
                        if sr != SR:
                            wav = resample(wav, sr, SR)
                        secs = len(wav) / SR
                        if secs < MIN_SECONDS or secs > MAX_SECONDS or not np.isfinite(wav).all():
                            continue
                        if spec.get("quality_guard") and not _is_clean_transcript(text, secs):
                            continue
                        if float(np.abs(wav).max()) < 1e-4:
                            continue

                        rel_audio = f"audio/{clip_id}.flac"
                        writer.submit(str(out_dir / rel_audio), wav)
                        row = {
                            "id": clip_id,
                            "audio": rel_audio,
                            "text": text,
                            "raw_text": raw_text,
                            "seconds": round(secs, 3),
                            "speaker": f"{src_name}:{group_key}",
                            "source": src_name,
                            "split": target_split,
                        }
                        rows.append(row)
                        pending.append(row)
                        seen_ids.add(clip_id)
                        acc[target_split] += secs
                        added += 1
                        if len(pending) >= 500:
                            writer.flush()
                            append_manifest(out_dir, pending)
                            pending.clear()
                            print(
                                f"   {src_name}: +{added} clips "
                                f"(tr={acc['train'] / 3600:.2f}h va={acc['validation'] / 3600:.2f}h te={acc['test'] / 3600:.2f}h)"
                            )
                    writer.flush()
                    append_manifest(out_dir, pending)
                    print(
                        f"   done {src_name}: +{added} clips "
                        f"(tr={acc['train'] / 3600:.2f}h va={acc['validation'] / 3600:.2f}h te={acc['test'] / 3600:.2f}h)"
                    )
                    break
                except Exception as exc:
                    writer.flush()
                    append_manifest(out_dir, pending)
                    if "429" in str(exc) and attempt < 5:
                        wait_s = 45 * (attempt + 1)
                        print(f"   [rate-limit 429] sleeping {wait_s}s before retrying {src_name} (attempt {attempt + 1}/5)...")
                        time.sleep(wait_s)
                        continue
                    raise
                finally:
                    writer._pool.shutdown(wait=True)
            continue

        for target_split, hf_split in spec["splits"].items():
            if target_split == "train":
                cap_hours = train_hours_per_source.get(src_name, 0.0)
            elif target_split == "validation":
                cap_hours = val_hours_per_source
            else:
                cap_hours = 999.0 if spec.get("full_test") else test_hours_per_source
            if cap_hours <= 0:
                continue

            # Count hours already present for this (source, split) so download is cleanly resumable
            acc_sec = sum(
                r["seconds"] for r in rows if r["source"] == src_name and r["split"] == target_split and not r.get("discarded")
            )
            cap_sec = cap_hours * 3600.0
            if acc_sec >= cap_sec:
                print(f"[skip] {src_name}/{target_split}: already have {acc_sec / 3600:.2f} h >= {cap_hours:.2f} h")
                continue

            print(f"[download] {src_name} ({spec['repo']} / {spec['config']} / {hf_split}) -> {target_split} (cap {cap_hours:.1f} h)")

            for attempt in range(6):
                pending = []
                writer = _AsyncFlacWriter(max_workers=6, max_pending=32)
                try:
                    ds = load_dataset(spec["repo"], spec["config"], split=hf_split, streaming=True)
                    # Decode raw audio bytes directly via libsndfile (MP3/FLAC/OGG/WAV) so we never depend on torchcodec
                    ds = ds.cast_column("audio", Audio(decode=False))

                    added = 0
                    for idx, item in enumerate(ds):
                        if acc_sec >= cap_sec:
                            break
                        clip_id = f"{src_name}_{target_split}_{idx:07d}"
                        if clip_id in seen_ids:
                            continue
                        raw_text = _first_field(item, spec["text_keys"])
                        if target_split != "test" and has_digits_or_symbols(raw_text):
                            continue
                        text = normalize_text(raw_text)
                        if len(text) < MIN_CHARS:
                            continue
                        try:
                            wav, sr = _decode_hf_audio(item["audio"])
                        except (ValueError, RuntimeError, OSError) as exc:
                            print(f"   [warn] skipping unreadable audio {clip_id}: {exc}")
                            continue
                        if sr != SR:
                            wav = resample(wav, sr, SR)
                        secs = len(wav) / SR
                        if not np.isfinite(wav).all():
                            continue
                        if not spec.get("full_test") and (secs < MIN_SECONDS or secs > MAX_SECONDS):
                            continue
                        peak = float(np.abs(wav).max())
                        if peak < 1e-4:
                            continue

                        rel_audio = f"audio/{clip_id}.flac"
                        writer.submit(str(out_dir / rel_audio), wav)
                        speaker = f"{src_name}:{_first_field(item, spec['speaker_keys'], default=str(idx))}"
                        row = {
                            "id": clip_id,
                            "audio": rel_audio,
                            "text": text,
                            "raw_text": raw_text,
                            "seconds": round(secs, 3),
                            "speaker": speaker,
                            "source": src_name,
                            "split": target_split,
                        }
                        rows.append(row)
                        pending.append(row)
                        seen_ids.add(clip_id)
                        acc_sec += secs
                        added += 1
                        if len(pending) >= 500:
                            writer.flush()
                            append_manifest(out_dir, pending)
                            pending.clear()
                            print(f"   {src_name}/{target_split}: {added} clips ({acc_sec / 3600:.2f} h)")

                    writer.flush()
                    append_manifest(out_dir, pending)
                    print(f"   done {src_name}/{target_split}: +{added} clips ({acc_sec / 3600:.2f} h total)")
                    break
                except Exception as exc:
                    writer.flush()
                    append_manifest(out_dir, pending)
                    if "429" in str(exc) and attempt < 5:
                        wait_s = 45 * (attempt + 1)
                        print(f"   [rate-limit 429] sleeping {wait_s}s before retrying {src_name}/{target_split} (attempt {attempt + 1}/5)...")
                        time.sleep(wait_s)
                        continue
                    raise
                finally:
                    writer._pool.shutdown(wait=True)
    return rows


def import_local(src_dir: Path, out_dir: Path, source_name: str = "local") -> list[dict]:
    """Imports a local Aria-style folder (`manifest.jsonl` + `clip/<id>.wav`) into Aria-stt format."""
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    src_manifest = src_dir / "manifest.jsonl"
    src_rows = [json.loads(l) for l in src_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows: list[dict] = []
    for item in src_rows:
        if item.get("discarded"):
            continue
        raw_text = item.get("text", "")
        text = normalize_text(raw_text)
        if len(text) < MIN_CHARS:
            continue
        wav_path = src_dir / "clip" / f"{item['id']}.wav"
        if not wav_path.exists():
            continue
        wav = read_audio(wav_path, target_sr=SR)
        secs = len(wav) / SR
        if secs < MIN_SECONDS or secs > MAX_SECONDS:
            continue
        clip_id = f"{source_name}_{item['id']}"
        rel_audio = f"audio/{clip_id}.flac"
        sf.write(str(out_dir / rel_audio), wav, SR, format="FLAC", subtype="PCM_16")
        row = {
            "id": clip_id,
            "audio": rel_audio,
            "text": text,
            "raw_text": raw_text,
            "seconds": round(secs, 3),
            "speaker": f"{source_name}:0",
            "source": source_name,
            "split": item.get("split", "train"),
        }
        if "phonemes" in item:
            row["phonemes"] = item["phonemes"]
        rows.append(row)

    write_manifest(out_dir, rows)
    print(f"Imported {len(rows)} clips ({sum(r['seconds'] for r in rows) / 60:.1f} min) into {out_dir}")
    return rows


# ---------------------------------------------------------------------------
# Prepare (tokenizer + global Mel stats + CTC length check + optional phonemes)
# ---------------------------------------------------------------------------


def prepare_dataset(
    data_dir: Path,
    vocab_size: int = 512,
    tokenizer_mode: str = "bpe",
    max_stats_clips: int = 4000,
    seed: int = 0,
) -> None:
    """Trains tokenizer on train split, computes global Mel stats, and validates CTC lengths."""
    rows = read_manifest(data_dir)
    if not rows:
        raise SystemExit(f"No rows in {data_dir / 'manifest.jsonl'}")

    # 0. Re-normalize text from raw_text (applies foreign diacritic folding) and filter digits/symbols on train/val
    n_digits = 0
    for r in rows:
        raw = r.get("raw_text")
        if raw is not None:
            r["text"] = normalize_text(raw)
        if r.get("discarded"):
            continue
        if r["split"] != "test" and raw is not None and has_digits_or_symbols(raw):
            r["discarded"] = "digits_or_symbols"
            n_digits += 1
        elif len(r.get("text", "")) < MIN_CHARS:
            r["discarded"] = "empty_text"
    if n_digits:
        print(f"Digits/symbols filter (train/val): {n_digits} clip(s) marked digits_or_symbols")

    train_rows = [r for r in rows if r["split"] == "train" and not r.get("discarded")]
    if not train_rows:
        raise SystemExit("No non-discarded train rows found.")

    # 1. Train tokenizer on train texts only (no test leakage)
    train_texts = [r["text"] for r in train_rows]
    tok = Tokenizer.train_char(train_texts) if tokenizer_mode == "char" else Tokenizer.train_bpe(train_texts, vocab_size=vocab_size)
    tok.save(data_dir / "tokenizer.json")
    print(f"Saved {tok.mode} tokenizer ({tok.vocab_size} tokens + blank) -> {data_dir / 'tokenizer.json'}")

    # 2. Check CTC length constraint on every clip
    n_short = 0
    mel_fn = LogMelSpectrogram(mean=0.0, std=1.0)
    for r in rows:
        if r.get("discarded"):
            continue
        ids = tok.encode(r["text"], normalize=False)
        n_samples = round(r["seconds"] * SR)
        mel_frames = int(mel_fn.frame_lengths(torch.tensor([n_samples])).item())
        enc_frames = int(subsampled_lengths(torch.tensor([mel_frames])).item())
        if enc_frames < min_ctc_frames(ids) + 1:
            r["discarded"] = "too_short_for_ctc"
            n_short += 1
    write_manifest(data_dir, rows)
    print(f"CTC length check: {n_short} clip(s) marked too_short_for_ctc")

    # 3. Compute fixed global Mel mean/std across a sample of train clips
    good_train = [r for r in rows if r["split"] == "train" and not r.get("discarded")]
    rng = random.Random(seed)
    sample = rng.sample(good_train, min(len(good_train), max_stats_clips))
    sum_vec = torch.zeros(mel_fn.n_mels, dtype=torch.float64)
    sq_vec = torch.zeros(mel_fn.n_mels, dtype=torch.float64)
    n_frames = 0
    for r in sample:
        wav = torch.from_numpy(read_audio(data_dir / r["audio"], target_sr=SR))
        mel, _ = mel_fn(wav.unsqueeze(0))  # [1, T, 80] (raw log-mel because mean=0, std=1)
        m64 = mel[0].to(torch.float64)
        sum_vec += m64.sum(dim=0)
        sq_vec += m64.square().sum(dim=0)
        n_frames += m64.shape[0]
    mean = (sum_vec / max(n_frames, 1)).to(torch.float32)
    var = (sq_vec / max(n_frames, 1) - mean.to(torch.float64).square()).clamp_min(1e-4)
    std = var.sqrt().to(torch.float32)
    save_mel_stats(data_dir, mean, std)
    print(f"Saved global Mel stats ({n_frames:,} frames from {len(sample)} train clips) -> {data_dir / 'mel_stats.json'}")


def annotate_phonemes(data_dir: Path, aria_src: Path | None = None) -> int:
    """Annotates Italian phoneme sequences on manifest.jsonl using `aria.phonemes` (from aria-tts).

    Produces compact phoneme symbols (doubles kept as a single long symbol like `tː`, word boundaries
    omitted to stay compact at 80 ms frame rate). Used for the 2-stage InterCTC ablation (layer 4 =
    phonemes -> layers 8 & 12 = BPE orthography).
    """
    import sys

    if aria_src is not None and str(aria_src) not in sys.path:
        sys.path.insert(0, str(aria_src))
    from aria.phonemes import PUNCTUATION, transcribe_sentence

    rows = read_manifest(data_dir)
    if not rows:
        raise SystemExit(f"No rows in {data_dir / 'manifest.jsonl'}")

    annotated = 0
    fallback_words = 0
    for r in rows:
        if r.get("discarded") or "phonemes" in r:
            continue
        # Collapse repeated silent 'h' (e.g. "ahha", "ohhh") to avoid geminate-empty IndexError in aria.phonemes
        clean_txt = re.sub(r"h{2,}", "h", r["text"])
        try:
            phs = transcribe_sentence(clean_txt, auto_stress=False, normalize=False)
        except (IndexError, ValueError, KeyError):
            phs = []
            for w in clean_txt.split():
                try:
                    phs.extend(transcribe_sentence(w, auto_stress=False, normalize=False))
                except (IndexError, ValueError, KeyError):
                    fallback_words += 1
        # Keep pure acoustic phonemes (base symbol + length marker for geminates; drop `|` and punctuation)
        r["phonemes"] = [p.symbol + ("ː" if p.long else "") for p in phs if p.symbol != "|" and p.symbol not in PUNCTUATION]
        annotated += 1

    write_manifest(data_dir, rows)
    vocab = sorted({p for r in rows if not r.get("discarded") for p in r.get("phonemes", [])})
    extra = f" ({fallback_words} rare words skipped)" if fallback_words else ""
    print(f"Annotated phonemes on {annotated} clips ({len(vocab)} unique phoneme symbols){extra} -> {data_dir / 'manifest.jsonl'}")
    return annotated


def export_corpus(data_dir: Path, out_path: Path, extra_yodas_texts: int = 0) -> int:
    """Exports clean normalized train-split Italian sentences (1 per line) + `unigrams.txt` for KenLM.

    Strictly excludes validation/test splits and digit-truncated lines to avoid benchmark leakage or
    corrupt n-grams. When `extra_yodas_texts > 0`, streams text-only Parquet columns from
    `espnet/yodas-granary` starting past the highest already-downloaded YODAS index (no duplicates).
    """
    rows = read_manifest(data_dir)
    lines: list[str] = []
    max_yodas_idx = -1
    for r in rows:
        if r["source"] == "yodas_granary_ast":
            parts = str(r.get("id", "")).rsplit("_", 1)
            if len(parts) == 2 and parts[1].isdigit():
                max_yodas_idx = max(max_yodas_idx, int(parts[1]))
        if r["split"] != "train" or r.get("discarded"):
            continue
        raw = r.get("raw_text")
        if raw is not None and has_digits_or_symbols(raw):
            continue
        txt = r.get("text", "")
        if len(txt) >= MIN_CHARS:
            lines.append(txt)

    if extra_yodas_texts > 0:
        seen_lines = set(lines)
        added = 0
        used_fast_parquet = False
        try:
            import pyarrow.parquet as pq
            from huggingface_hub import HfFileSystem

            fs = HfFileSystem()
            shards = sorted(fs.glob("datasets/espnet/yodas-granary/Italian/ast-*.parquet"))
            if shards:
                used_fast_parquet = True
                row_idx = 0
                want_cols = ("text", "original_audio_id", "utt_id", "duration")
                for shard in shards:
                    if added >= extra_yodas_texts:
                        break
                    with fs.open(shard, "rb") as f:
                        pf = pq.ParquetFile(f)
                        avail = set(pf.schema_arrow.names)
                        cols = [c for c in want_cols if c in avail]
                        if "text" not in cols:
                            continue
                        table = pf.read(columns=cols)
                    texts_col = table["text"].to_pylist()
                    orig_ids = table["original_audio_id"].to_pylist() if "original_audio_id" in cols else None
                    utt_ids = table["utt_id"].to_pylist() if "utt_id" in cols else None
                    durs = table["duration"].to_pylist() if "duration" in cols else None
                    for i, raw_val in enumerate(texts_col):
                        idx = row_idx
                        row_idx += 1
                        if idx <= max_yodas_idx:
                            continue
                        if added >= extra_yodas_texts:
                            break
                        gkey = (
                            str(orig_ids[i])
                            if orig_ids is not None and orig_ids[i]
                            else (str(utt_ids[i]) if utt_ids is not None and utt_ids[i] else str(idx))
                        )
                        if _hash_split(gkey) != "train":
                            continue
                        raw_txt = str(raw_val or "")
                        if has_digits_or_symbols(raw_txt):
                            continue
                        txt = normalize_text(raw_txt)
                        dur = float(durs[i] or 0.0) if durs is not None else 0.0
                        if dur > 0.0 and not _is_clean_transcript(txt, dur):
                            continue
                        if len(txt) >= MIN_CHARS and txt not in seen_lines:
                            seen_lines.add(txt)
                            lines.append(txt)
                            added += 1
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            print(f"   [warn] fast Parquet column-pruned read failed ({exc}); falling back to datasets streaming")
            used_fast_parquet = False

        if not used_fast_parquet:
            from datasets import load_dataset

            ds = load_dataset("espnet/yodas-granary", "Italian", split="ast", streaming=True)
            ds = ds.remove_columns([c for c in ds.column_names if c not in ("text", "original_audio_id", "utt_id", "duration")])
            for idx, item in enumerate(ds):
                if idx <= max_yodas_idx:
                    continue
                if added >= extra_yodas_texts:
                    break
                gkey = _first_field(item, ("original_audio_id", "utt_id"), default=str(idx))
                if _hash_split(gkey) != "train":
                    continue
                raw_txt = str(item.get("text") or "")
                if has_digits_or_symbols(raw_txt):
                    continue
                txt = normalize_text(raw_txt)
                dur = float(item.get("duration") or 0.0)
                if dur > 0.0 and not _is_clean_transcript(txt, dur):
                    continue
                if len(txt) >= MIN_CHARS and txt not in seen_lines:
                    seen_lines.add(txt)
                    lines.append(txt)
                    added += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Write sibling unigrams.txt for pyctcdecode (prevents -10 unk penalty on partial words)
    word_freq: Counter[str] = Counter()
    for line in lines:
        word_freq.update(line.split())
    min_freq = 2 if len(lines) > 5000 else 1
    unigrams = [w for w, c in word_freq.most_common() if c >= min_freq]
    uni_path = out_path.with_name("unigrams.txt")
    uni_path.write_text("\n".join(unigrams) + "\n", encoding="utf-8")
    print(f"Exported {len(lines):,} train sentences -> {out_path} ({len(unigrams):,} unigrams -> {uni_path})")
    return len(lines)


# ---------------------------------------------------------------------------
# Level-1 Teacher Filter / Pseudo-labeling
# ---------------------------------------------------------------------------


def filter_with_teacher(
    data_dir: Path,
    teacher_model: str = "openai/whisper-large-v3-turbo",
    max_cer: float = 0.15,
    batch_size: int = 16,
    device: str = "cuda",
    pseudo_label: bool = False,
    only_source: str | None = None,
) -> None:
    """Level-1 Teacher: transcribes train clips, records teacher_cer, discards noisy clips (or pseudo-labels)."""
    from transformers import pipeline

    rows = read_manifest(data_dir)
    todo_idx = [
        i
        for i, r in enumerate(rows)
        if r["split"] == "train"
        and not r.get("discarded")
        and "teacher_cer" not in r
        and (only_source is None or r["source"] == only_source)
    ]
    if not todo_idx:
        print("All eligible train clips already filtered by teacher.")
        return

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    asr = pipeline(
        "automatic-speech-recognition",
        model=teacher_model,
        device=device,
        torch_dtype=dtype,
    )
    print(f"Filtering {len(todo_idx)} clips with {teacher_model} (max_cer={max_cer}, pseudo_label={pseudo_label})...")

    discarded = 0
    for start in range(0, len(todo_idx), batch_size):
        chunk = todo_idx[start : start + batch_size]
        wavs = [read_audio(data_dir / rows[i]["audio"], target_sr=SR) for i in chunk]
        preds = asr(
            [{"raw": w, "sampling_rate": SR} for w in wavs],
            batch_size=batch_size,
            generate_kwargs={"language": "italian", "task": "transcribe"},
        )
        for i, pred in zip(chunk, preds):
            heard = normalize_text(pred["text"])
            edits, ref_len = cer_counts(rows[i]["text"], heard, normalize=False)
            cer = edits / max(ref_len, 1)
            rows[i]["teacher_text"] = heard
            rows[i]["teacher_cer"] = round(cer, 4)
            if pseudo_label:
                if len(heard) >= MIN_CHARS:
                    rows[i]["text"] = heard
                else:
                    rows[i]["discarded"] = "teacher_empty"
                    discarded += 1
            elif cer > max_cer:
                rows[i]["discarded"] = "teacher_cer"
                discarded += 1
        if (start // batch_size) % 20 == 0:
            write_manifest(data_dir, rows)
            print(f"  processed {min(start + batch_size, len(todo_idx))}/{len(todo_idx)} (discarded={discarded})")

    write_manifest(data_dir, rows)
    print(f"Teacher filter complete: {discarded}/{len(todo_idx)} discarded.")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def print_summary(data_dir: Path) -> None:
    rows = read_manifest(data_dir)
    if not rows:
        print(f"No manifest found at {data_dir / 'manifest.jsonl'}")
        return
    by_group: dict[tuple[str, str], list[dict]] = defaultdict(list)
    discards: Counter[str] = Counter()
    for r in rows:
        if r.get("discarded"):
            discards[str(r["discarded"])] += 1
        else:
            by_group[(r["split"], r["source"])].append(r)

    print(f"Dataset: {data_dir} ({len(rows)} total rows)")
    print(f"{'split':12s} {'source':14s} {'clips':>8s} {'hours':>8s} {'speakers':>9s} {'avg_s':>7s}")
    print("-" * 64)
    total_clips = 0
    total_sec = 0.0
    for (split, src), items in sorted(by_group.items()):
        secs = sum(r["seconds"] for r in items)
        spks = len({r.get("speaker", "") for r in items})
        print(f"{split:12s} {src:14s} {len(items):8d} {secs / 3600:8.2f} {spks:9d} {secs / len(items):7.2f}")
        total_clips += len(items)
        total_sec += secs
    print("-" * 64)
    print(f"{'TOTAL GOOD':27s} {total_clips:8d} {total_sec / 3600:8.2f}")
    if discards:
        print("Discarded:", dict(discards))


# ---------------------------------------------------------------------------
# PyTorch Dataset, Length-Bucketed Sampler, and Collate
# ---------------------------------------------------------------------------


class SpeechDataset(Dataset):
    """Memory-compact FLAC/WAV dataset (flat numpy arrays to avoid copy-on-write RAM bloat across workers)."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        tokenizer: Tokenizer,
        augment: bool = False,
        silence_prob: float = 0.04,
        noise_dir: str | Path | None = None,
        phoneme_vocab: dict[str, int] | None = None,
    ):
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.silence_prob = silence_prob if augment else 0.0
        self.has_phonemes = phoneme_vocab is not None

        all_rows = read_manifest(self.data_dir)
        filtered = [r for r in all_rows if r["split"] == split and not r.get("discarded")]
        self._n = len(filtered)
        self.durations = [float(r["seconds"]) for r in filtered]

        # Store metadata in contiguous numpy buffers instead of Python dicts/lists (saves ~15-20 GB across forked workers)
        self._ids = np.array([str(r["id"]).encode("utf-8") for r in filtered], dtype="S") if filtered else np.empty(0, dtype="S1")
        self._audio = np.array([str(r["audio"]).encode("utf-8") for r in filtered], dtype="S") if filtered else np.empty(0, dtype="S1")
        # Plain texts are only needed for non-augmented validation/test evaluation (omitted on augmented train to save RAM)
        self._texts: list[str] | None = None if augment else [str(r["text"]) for r in filtered]

        # Pre-tokenize BPE targets once into a flat int16 buffer + int64 offsets (removes BPE from DataLoader hot path)
        tgt_chunks: list[int] = []
        tgt_offsets = np.zeros(self._n + 1, dtype=np.int64)
        for i, r in enumerate(filtered):
            ids = tokenizer.encode(r["text"], normalize=False)
            tgt_chunks.extend(ids)
            tgt_offsets[i + 1] = len(tgt_chunks)
        self._tgt_data = np.asarray(tgt_chunks, dtype=np.int16)
        self._tgt_off = tgt_offsets

        self._ph_data: np.ndarray | None = None
        self._ph_off: np.ndarray | None = None
        if phoneme_vocab is not None:
            ph_chunks: list[int] = []
            ph_offsets = np.zeros(self._n + 1, dtype=np.int64)
            for i, r in enumerate(filtered):
                if "phonemes" in r:
                    p_ids = [phoneme_vocab[p] for p in r["phonemes"] if p in phoneme_vocab]
                    ph_chunks.extend(p_ids)
                ph_offsets[i + 1] = len(ph_chunks)
            self._ph_data = np.asarray(ph_chunks, dtype=np.int8)
            self._ph_off = ph_offsets

        self.noise_files: list[Path] = []
        if noise_dir is not None and Path(noise_dir).exists():
            self.noise_files = sorted(
                p for p in Path(noise_dir).rglob("*") if p.suffix.lower() in (".wav", ".flac", ".ogg")
            )

    def __len__(self) -> int:
        return self._n

    def _random_noise(self, rng: np.random.Generator) -> np.ndarray | None:
        if not self.noise_files:
            return None
        path = self.noise_files[int(rng.integers(0, len(self.noise_files)))]
        return read_audio(path, target_sr=SR)

    def __getitem__(self, idx: int) -> dict:
        rng = np.random.default_rng()
        # With small probability in train, emit a real-world pure-silence / room-noise clip (target = "")
        if self.silence_prob > 0.0 and rng.random() < self.silence_prob:
            dur = float(rng.uniform(0.8, 3.0))
            n = round(dur * SR)
            noise = self._random_noise(rng)
            if noise is not None and len(noise) >= n:
                start = int(rng.integers(0, len(noise) - n + 1))
                wav = noise[start : start + n]
            else:
                wav = _pink_noise(n, rng)
            level = float(10.0 ** (rng.uniform(-45.0, -22.0) / 20.0))
            wav = np.clip(wav * level, -1.0, 1.0).astype(np.float32)
            item = {
                "id": f"silence_{idx}",
                "wav": torch.from_numpy(wav),
                "target": torch.empty(0, dtype=torch.long),
                "text": "",
                "is_silence": True,
            }
            if self.has_phonemes:
                item["phoneme_target"] = torch.empty(0, dtype=torch.long)
            return item

        rel_audio = self._audio[idx].decode("utf-8")
        wav = read_audio(self.data_dir / rel_audio, target_sr=SR)
        if self.augment:
            wav = augment_waveform(wav, sr=SR, rng=rng, noise_clip=self._random_noise(rng))
        t0, t1 = int(self._tgt_off[idx]), int(self._tgt_off[idx + 1])
        target = torch.from_numpy(self._tgt_data[t0:t1].astype(np.int64))
        item = {
            "id": self._ids[idx].decode("utf-8"),
            "wav": torch.from_numpy(wav),
            "target": target,
            "text": "" if self._texts is None else self._texts[idx],
            "is_silence": False,
        }
        if self._ph_data is not None and self._ph_off is not None:
            p0, p1 = int(self._ph_off[idx]), int(self._ph_off[idx + 1])
            item["phoneme_target"] = torch.from_numpy(self._ph_data[p0:p1].astype(np.int64))
        return item


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Groups clips of similar duration up to `max_batch_seconds` to minimize padding waste."""

    def __init__(
        self,
        durations: list[float],
        max_batch_seconds: float = 120.0,
        max_batch_size: int = 32,
        shuffle: bool = True,
        seed: int = 0,
    ):
        self.durations = durations
        self.max_batch_seconds = max_batch_seconds
        self.max_batch_size = max_batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _build_batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        # Add small duration jitter before sorting so batches vary every epoch while staying length-grouped
        order = sorted(
            range(len(self.durations)),
            key=lambda i: self.durations[i] + (rng.uniform(-0.75, 0.75) if self.shuffle else 0.0),
        )
        batches: list[list[int]] = []
        batch: list[int] = []
        max_dur = 0.0
        for idx in order:
            d = max(self.durations[idx], 0.5)
            new_max = max(max_dur, d)
            if batch and (new_max * (len(batch) + 1) > self.max_batch_seconds or len(batch) >= self.max_batch_size):
                batches.append(batch)
                batch = [idx]
                max_dur = d
            else:
                batch.append(idx)
                max_dur = new_max
        if batch:
            batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        yield from self._build_batches()

    def __len__(self) -> int:
        return len(self._build_batches())


def collate_batch(items: list[dict]) -> dict:
    """Pads waveforms to max length in batch and packs CTC targets."""
    bsz = len(items)
    wav_lens = torch.tensor([len(it["wav"]) for it in items], dtype=torch.long)
    max_n = int(wav_lens.max().item())
    wavs = torch.zeros(bsz, max_n, dtype=torch.float32)
    for i, it in enumerate(items):
        wavs[i, : len(it["wav"])] = it["wav"]

    target_lens = torch.tensor([len(it["target"]) for it in items], dtype=torch.long)
    targets = torch.cat([it["target"] for it in items]) if int(target_lens.sum()) > 0 else torch.empty(0, dtype=torch.long)
    is_silence = torch.tensor([bool(it.get("is_silence", False)) for it in items], dtype=torch.bool)

    batch = {
        "ids": [it["id"] for it in items],
        "wav": wavs,
        "wav_lengths": wav_lens,
        "targets": targets,
        "target_lengths": target_lens,
        "texts": [it["text"] for it in items],
        "is_silence": is_silence,
    }
    if all("phoneme_target" in it for it in items):
        p_lens = torch.tensor([len(it["phoneme_target"]) for it in items], dtype=torch.long)
        p_tgts = torch.cat([it["phoneme_target"] for it in items]) if int(p_lens.sum()) > 0 else torch.empty(0, dtype=torch.long)
        batch["phoneme_targets"] = p_tgts
        batch["phoneme_lengths"] = p_lens
    return batch


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_source_hours(spec: str, sources: list[str], total_hours: float) -> dict[str, float]:
    if spec:
        out: dict[str, float] = {}
        for part in spec.split(","):
            k, v = part.strip().split("=")
            out[k.strip()] = float(v)
        return out
    train_sources = [s for s in sources if "train" in SOURCES[s]["splits"]]
    if not train_sources:
        return {}
    per = total_hours / len(train_sources)
    return {s: per for s in train_sources}


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m aria_stt.dataset", description="Prepare Italian ASR datasets.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download", help="Stream public Italian HF datasets to FLAC + manifest.")
    p_dl.add_argument("--out", type=Path, required=True)
    p_dl.add_argument("--sources", type=str, default="common_voice,mls,voxpopuli,fleurs")
    p_dl.add_argument("--max-hours", type=float, default=60.0, help="Total training hours split across sources.")
    p_dl.add_argument("--source-hours", type=str, default="", help="Override per-source hours, e.g. common_voice=30,mls=20.")
    p_dl.add_argument("--val-hours", type=float, default=1.5)
    p_dl.add_argument("--test-hours", type=float, default=2.0)

    p_imp = sub.add_parser("import-local", help="Import an Aria-style local dataset folder.")
    p_imp.add_argument("--src", type=Path, required=True)
    p_imp.add_argument("--out", type=Path, required=True)
    p_imp.add_argument("--name", type=str, default="local")

    p_prep = sub.add_parser("prepare", help="Train tokenizer, compute global Mel stats, validate CTC lengths.")
    p_prep.add_argument("--data", type=Path, required=True)
    p_prep.add_argument("--vocab-size", type=int, default=512)
    p_prep.add_argument("--mode", choices=("bpe", "char"), default="bpe")
    p_prep.add_argument("--max-stats-clips", type=int, default=4000)

    p_ph = sub.add_parser("phonemes", help="Annotate Italian phonemes via aria-tts (for 2-stage InterCTC ablation).")
    p_ph.add_argument("--data", type=Path, required=True)
    p_ph.add_argument("--aria-src", type=Path, default=None, help="Optional path to aria-tts/src if not pip-installed.")

    p_flt = sub.add_parser("filter", help="Level-1 Teacher filter or pseudo-labeling.")
    p_flt.add_argument("--data", type=Path, required=True)
    p_flt.add_argument("--teacher", type=str, default="openai/whisper-large-v3-turbo")
    p_flt.add_argument("--max-cer", type=float, default=0.15)
    p_flt.add_argument("--batch-size", type=int, default=16)
    p_flt.add_argument("--device", type=str, default="cuda")
    p_flt.add_argument("--pseudo-label", action="store_true")
    p_flt.add_argument("--source", type=str, default=None)

    p_sum = sub.add_parser("summary", help="Print dataset summary table.")
    p_sum.add_argument("--data", type=Path, required=True)

    p_exp = sub.add_parser("export-corpus", help="Export clean train texts for 4-gram KenLM training (zero test leakage).")
    p_exp.add_argument("--data", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, required=True)
    p_exp.add_argument("--extra-yodas", type=int, default=0, help="Optional extra CC-BY YODAS-Granary train texts (text-only).")

    args = parser.parse_args()
    if args.cmd == "download":
        sources = [s.strip() for s in args.sources.split(",") if s.strip()]
        hours_map = _parse_source_hours(args.source_hours, sources, args.max_hours)
        download_sources(args.out, sources, hours_map, args.val_hours, args.test_hours)
    elif args.cmd == "import-local":
        import_local(args.src, args.out, args.name)
    elif args.cmd == "prepare":
        prepare_dataset(args.data, vocab_size=args.vocab_size, tokenizer_mode=args.mode, max_stats_clips=args.max_stats_clips)
    elif args.cmd == "phonemes":
        annotate_phonemes(args.data, aria_src=args.aria_src)
    elif args.cmd == "filter":
        filter_with_teacher(
            args.data,
            teacher_model=args.teacher,
            max_cer=args.max_cer,
            batch_size=args.batch_size,
            device=args.device,
            pseudo_label=args.pseudo_label,
            only_source=args.source,
        )
    elif args.cmd == "summary":
        print_summary(args.data)
    elif args.cmd == "export-corpus":
        export_corpus(args.data, args.out, extra_yodas_texts=args.extra_yodas)


if __name__ == "__main__":
    main()
