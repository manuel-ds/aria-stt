"""Tests for dataset preparation, CTC length filtering, length bucketing, and silence clips."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from aria_stt.audio import SR
from aria_stt.dataset import (
    SOURCES,
    LengthBucketBatchSampler,
    SpeechDataset,
    _hash_split,
    _is_clean_transcript,
    annotate_phonemes,
    append_manifest,
    collate_batch,
    export_corpus,
    load_mel_stats,
    min_ctc_frames,
    prepare_dataset,
    read_manifest,
    write_manifest,
)
from aria_stt.text import Tokenizer


def _make_fake_dataset(root: Path, n_train: int = 8, n_val: int = 2) -> None:
    audio_dir = root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    sentences = [
        "il gatto dorme sul divano",
        "la casa sul mare è bella",
        "domani piove forte in città",
        "ci vediamo alla stazione centrale",
    ]
    rows = []
    for i in range(n_train + n_val):
        dur = 1.5 + 0.3 * (i % 4)
        wav = (rng.standard_normal(int(dur * SR)) * 0.1).astype(np.float32)
        rel = f"audio/clip_{i:03d}.flac"
        sf.write(str(root / rel), wav, SR, format="FLAC", subtype="PCM_16")
        text = sentences[i % len(sentences)]
        rows.append(
            {
                "id": f"clip_{i:03d}",
                "audio": rel,
                "text": text,
                "raw_text": text,
                "seconds": round(dur, 3),
                "speaker": f"spk_{i % 3}",
                "source": "fake",
                "split": "train" if i < n_train else "validation",
            }
        )
    # Add one impossibly short clip (0.2s for a long text) to verify CTC length filter catches it
    short_rel = "audio/clip_short.flac"
    sf.write(str(root / short_rel), np.zeros(int(0.2 * SR), dtype=np.float32), SR, format="FLAC", subtype="PCM_16")
    rows.append(
        {
            "id": "clip_short",
            "audio": short_rel,
            "text": "questa frase lunghissima non entra in due frame di uscita",
            "raw_text": "questa frase lunghissima",
            "seconds": 0.2,
            "speaker": "spk_0",
            "source": "fake",
            "split": "train",
        }
    )
    write_manifest(root, rows)


def test_min_ctc_frames():
    assert min_ctc_frames([]) == 0
    assert min_ctc_frames([1, 2, 3]) == 3
    assert min_ctc_frames([1, 2, 2, 3]) == 5  # mandatory blank between 2 and 2


def test_prepare_and_dataloader_with_silence(tmp_path: Path):
    _make_fake_dataset(tmp_path)
    prepare_dataset(tmp_path, vocab_size=64, tokenizer_mode="bpe")

    rows = read_manifest(tmp_path)
    short_row = next(r for r in rows if r["id"] == "clip_short")
    assert short_row.get("discarded") == "too_short_for_ctc"

    mean, std = load_mel_stats(tmp_path)
    assert mean.shape == (80,)
    assert std.shape == (80,)
    assert bool((std > 0).all())

    tok = Tokenizer.load(tmp_path / "tokenizer.json")
    # Force silence_prob=1.0 on one dataset to verify pure-silence batch creation
    ds_sil = SpeechDataset(tmp_path, split="train", tokenizer=tok, augment=True, silence_prob=1.0)
    batch_sil = collate_batch([ds_sil[0], ds_sil[1]])
    assert batch_sil["targets"].numel() == 0
    assert batch_sil["target_lengths"].tolist() == [0, 0]
    assert batch_sil["is_silence"].all()

    # Normal bucketed sampler covers every index exactly once per epoch
    ds = SpeechDataset(tmp_path, split="train", tokenizer=tok, augment=True, silence_prob=0.0)
    sampler = LengthBucketBatchSampler(ds.durations, max_batch_seconds=4.5, max_batch_size=4, shuffle=True)
    batches = list(sampler)
    seen = sorted(i for b in batches for i in b)
    assert seen == list(range(len(ds)))
    batch = collate_batch([ds[i] for i in batches[0]])
    assert batch["wav"].shape[0] == len(batches[0])
    assert int(batch["target_lengths"].sum().item()) == batch["targets"].numel()


def test_annotate_phonemes_with_aria(tmp_path: Path):
    """Needs Aria's phonemizer: installed, or a checkout of aria-tts whose `src/` is in ARIA_TTS_SRC."""
    env_src = os.environ.get("ARIA_TTS_SRC")
    aria_src = Path(env_src) if env_src else None
    if aria_src is not None and not (aria_src / "aria" / "phonemes.py").exists():
        pytest.skip(f"ARIA_TTS_SRC={env_src} has no aria/phonemes.py")
    if aria_src is None and importlib.util.find_spec("aria") is None:
        pytest.skip("needs Aria's phonemizer (aria-tts): install it or set ARIA_TTS_SRC")
    _make_fake_dataset(tmp_path, n_train=4, n_val=1)
    prepare_dataset(tmp_path, vocab_size=48, tokenizer_mode="bpe")
    n = annotate_phonemes(tmp_path, aria_src=aria_src)
    assert n == 5
    rows = [r for r in read_manifest(tmp_path) if not r.get("discarded")]
    assert all("phonemes" in r and len(r["phonemes"]) > 0 for r in rows)
    # "gatto" must keep geminate `tː` as a single phoneme symbol
    gatto = next(r for r in rows if "gatto" in r["text"])
    assert "tː" in gatto["phonemes"]
    # Second call is resumable and skips already-annotated clips
    assert annotate_phonemes(tmp_path, aria_src=aria_src) == 0


def test_phase3_sources_and_quality_guards(tmp_path: Path):
    assert "yodas_granary" in SOURCES
    assert SOURCES["yodas_granary"]["single_pass_split"] == "asr_only"
    assert "minds14" in SOURCES
    assert set(SOURCES["minds14"]["splits"]) == {"test"}

    # Deterministic video-grouped split (~98% train, ~1% val, ~1% test)
    splits = [_hash_split(f"video_{i}") for i in range(2000)]
    assert _hash_split("video_42") == _hash_split("video_42")
    assert splits.count("test") > 5
    assert splits.count("validation") > 5
    assert splits.count("train") > 1800

    # Quality guard catches bad speaking rate & looping hallucinations
    assert _is_clean_transcript("ciao come va oggi tutto bene", 2.5)
    assert not _is_clean_transcript("ciao", 10.0)  # 0.4 chars/sec -> silence/music mismatch
    assert not _is_clean_transcript("a" * 100, 2.0)  # 50 chars/sec -> impossible
    assert not _is_clean_transcript("sì sì sì sì sì", 2.0)  # 5x repeated word loop

    # Incremental append_manifest + zero-leakage export_corpus (skips digits_or_symbols & writes unigrams.txt)
    append_manifest(tmp_path, [{"id": "a", "text": "ciao come va", "raw_text": "Ciao come va?", "source": "cv", "split": "train"}])
    append_manifest(tmp_path, [{"id": "d", "text": "nel vero", "raw_text": "Nel 2004 vero", "source": "cv", "split": "train"}])
    append_manifest(tmp_path, [{"id": "b", "text": "test segreto", "raw_text": "Test segreto", "source": "cv", "split": "test"}])
    append_manifest(tmp_path, [{"id": "c", "text": "scartata", "raw_text": "scartata", "source": "cv", "split": "train", "discarded": "too_short"}])
    assert len(read_manifest(tmp_path)) == 4
    corpus_file = tmp_path / "corpus.txt"
    n = export_corpus(tmp_path, corpus_file)
    assert n == 1
    assert corpus_file.read_text(encoding="utf-8").strip() == "ciao come va"
    uni_file = tmp_path / "unigrams.txt"
    assert uni_file.exists()
    assert set(uni_file.read_text(encoding="utf-8").splitlines()) == {"ciao", "come", "va"}

