"""Tests for the torch-free runtime behind the `aria-stt` command (dsp, ctc, engine, formats, hub, cli)."""

from __future__ import annotations

import gzip
import itertools
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from aria_stt.audio import LogMelSpectrogram, StreamingLogMel
from aria_stt.ctc import GreedyDecoder, Lexicon, LexiconDecoder
from aria_stt.dsp import SR, LogMel, StreamingLogMelNp
from aria_stt.engine import FRAME_SEC, Segment, split_on_pauses
from aria_stt.formats import _cue_durations, to_json, to_srt, to_txt, to_vtt
from aria_stt.hub import ModelStore

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
MODEL_DIR = REPO_ROOT / "runs" / "v2_emformer"
BENCH_AUDIO = REPO_ROOT / "data" / "bench" / "audio"
HAS_NODE = shutil.which("node") is not None
HAS_MODEL = (MODEL_DIR / "model_int8.onnx").exists() and (MODEL_DIR / "model_stream_int8.onnx").exists()
HAS_CLIPS = (BENCH_AUDIO / "minds14_test_0000039.flac").exists()


def _speechy(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    x = 0.2 * np.sin(2 * np.pi * 180 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) + 0.02 * rng.standard_normal(n)
    return x.astype(np.float32)


# ---------------------------------------------------------------------------
# Log-Mel: numpy twin == PyTorch training front-end
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pad_mode", ["constant", "reflect"])
@pytest.mark.parametrize("n", [400, 16000, 16000 * 3 + 123])
def test_numpy_logmel_matches_pytorch(pad_mode: str, n: int) -> None:
    rng = np.random.default_rng(1)
    mean = rng.normal(-6, 1, 80).astype(np.float32)
    std = rng.uniform(1.5, 3.0, 80).astype(np.float32)
    ref_fn = LogMelSpectrogram(pad_mode=pad_mode)
    ref_fn.set_stats(torch.from_numpy(mean), torch.from_numpy(std))
    wav = _speechy(n)
    with torch.inference_mode():
        ref, _ = ref_fn(torch.from_numpy(wav).unsqueeze(0))
    out = LogMel(mean, std, pad_mode=pad_mode)(wav)
    assert out.shape == ref.shape[1:]
    assert float(np.max(np.abs(out - ref[0].numpy()))) < 1e-3


def test_numpy_streaming_logmel_matches_pytorch_and_offline() -> None:
    wav = _speechy(SR * 2 + 777, seed=3)
    mel = LogMel(pad_mode="constant")
    ref_stream = StreamingLogMel(LogMelSpectrogram(pad_mode="constant"))
    np_stream = StreamingLogMelNp(mel)
    rng = np.random.default_rng(0)
    pos, outs_np, outs_ref = 0, [], []
    while pos < len(wav):
        k = int(rng.integers(1, 3000))
        outs_np.append(np_stream.push(wav[pos : pos + k]))
        outs_ref.append(ref_stream.push(wav[pos : pos + k])[0].numpy())
        pos += k
    outs_np.append(np_stream.flush())
    outs_ref.append(ref_stream.flush()[0].numpy())
    got, ref = np.concatenate(outs_np), np.concatenate(outs_ref)
    assert got.shape == ref.shape
    assert float(np.max(np.abs(got - ref))) < 1e-3
    assert float(np.max(np.abs(got - mel(wav)))) < 1e-4


# ---------------------------------------------------------------------------
# Decoders
# ---------------------------------------------------------------------------


def test_greedy_decoder_collapses_repeats_and_blanks() -> None:
    tokens = ["<blank>", "▁ciao", "▁mon", "do"]
    ids = [0, 1, 1, 0, 2, 2, 0, 3, 3, 0]
    logits = np.full((len(ids), 4), -5.0, dtype=np.float32)
    logits[np.arange(len(ids)), ids] = 5.0
    dec = GreedyDecoder(tokens)
    assert dec.decode(logits) == "ciao mondo"
    dec.reset()
    dec.push(logits[:5])
    dec.push(logits[5:])
    assert dec.text() == "ciao mondo"


def test_lexicon_decoder_prefers_known_words() -> None:
    tokens = ["<blank>", "▁ciao", "▁mondo", "▁mando", "▁", "la", "o"]
    logits = np.full((8, 7), -10.0, dtype=np.float32)
    logits[0, 1] = 4.0
    logits[1, 0] = 5.0
    logits[2, 3] = 2.05  # ▁mando, acoustically a hair ahead
    logits[2, 2] = 2.00  # ▁mondo, much more likely as a word
    logits[3, 0] = 5.0
    logits[4, 4] = 4.0
    logits[5, 0] = 5.0
    logits[6, 5] = 4.0
    logits[7, 0] = 5.0
    lex = Lexicon({"ciao": -2.0, "mondo": -2.5, "la": -1.5}, {}, {}, -8.0, sorted(["ciao", "mondo", "la"]))
    assert GreedyDecoder(tokens).decode(logits) == "ciao mando la"
    dec = LexiconDecoder(tokens, lex, beam_width=16, alpha=0.5, beta=0.5)
    assert dec.decode(logits) == "ciao mondo la"
    dec.reset()
    for t in range(8):
        dec.push(logits[t : t + 1])
    assert dec.text() == "ciao mondo la"


def _js_decode(tokens: list[str], lexicon_path: Path, logits_list: list[np.ndarray], beam: int) -> list[str]:
    payload = {"tokens": tokens, "logits": [lg.reshape(-1).tolist() for lg in logits_list]}
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ gunzipSync }} from "node:zlib";
import {{ CtcBeamDecoder, parseLexiconTsv }} from "./ctc_decoder.js";
const p = JSON.parse(readFileSync(0, "utf8"));
const raw = readFileSync({json.dumps(str(lexicon_path))});
const lex = parseLexiconTsv(({json.dumps(str(lexicon_path))}.endsWith(".gz") ? gunzipSync(raw) : raw).toString("utf8"));
const dec = new CtcBeamDecoder(p.tokens, lex, {{ beamWidth: {beam}, alpha: 0.35, beta: 1.8 }});
const out = p.logits.map((l) => dec.decode(Float32Array.from(l), l.length / p.tokens.length));
console.log(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(WEB_DIR),
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
def test_python_lexicon_decoder_matches_browser_decoder_on_random_logits(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    words = ["ca", "casa", "cane", "la", "sole", "luna", "mare", "mar", "lana"]
    tokens = ["<blank>", "▁", "▁ca", "▁la", "▁so", "▁lu", "▁ma", "sa", "ne", "le", "na", "re", "r", "a"]
    tsv = "# format=2gram unk=-7.5\n[1]\n" + "".join(f"{w}\t{-1.0 - 0.3 * i:.2f}\t-0.4\n" for i, w in enumerate(words))
    tsv += "[2]\nla casa\t-0.5\nla luna\t-0.6\nil mare\t-0.7\n"
    lex_path = tmp_path / "lex.tsv.gz"
    lex_path.write_bytes(gzip.compress(tsv.encode("utf-8")))
    cases = []
    for _ in range(12):
        T = int(rng.integers(10, 40))
        lg = rng.normal(0, 1.5, (T, len(tokens))).astype(np.float32)
        lg[:, 0] += rng.choice([0.0, 4.0, 9.0], size=T).astype(np.float32)  # blanks, some confident
        cases.append(lg)
    js = _js_decode(tokens, lex_path, cases, beam=8)
    dec = LexiconDecoder(tokens, Lexicon.load(lex_path), beam_width=8)
    py = [dec.decode(lg) for lg in cases]
    assert py == js


@pytest.mark.skipif(not (HAS_NODE and HAS_MODEL and HAS_CLIPS), reason="needs node, the v2 model and bench clips")
def test_python_lexicon_decoder_matches_browser_decoder_on_real_clips() -> None:
    from aria_stt.dsp import load_audio
    from aria_stt.engine import AcousticModel

    store = ModelStore(MODEL_DIR)
    model = AcousticModel(store, threads=1)
    clips = sorted(BENCH_AUDIO.glob("fleurs_test_*.flac"))[:4] + sorted(BENCH_AUDIO.glob("minds14_test_*.flac"))[:4]
    logits = [model.offline_logits(load_audio(c)) for c in clips]
    lex_path = MODEL_DIR / "lexicon_2gram.tsv.gz"
    js = _js_decode(model.tokens, lex_path, logits, beam=28)
    dec = LexiconDecoder(model.tokens, Lexicon.load(lex_path), beam_width=28)
    assert [dec.decode(lg) for lg in logits] == js


# ---------------------------------------------------------------------------
# Long files: cut at pauses
# ---------------------------------------------------------------------------


def test_split_on_pauses_cuts_in_silence_and_respects_max_length() -> None:
    per_sec = round(1 / FRAME_SEC)
    # 5 s speech, 1 s pause, 25 s speech with one 0.3 s breath at 12 s, 0.8 s pause, 4 s speech
    flags = np.concatenate(
        [
            np.ones(5 * per_sec, bool),
            np.zeros(per_sec, bool),
            np.ones(12 * per_sec, bool),
            np.zeros(4, bool),
            np.ones(13 * per_sec, bool),
            np.zeros(10, bool),
            np.ones(4 * per_sec, bool),
        ]
    )
    energy = np.where(flags, 0.05, 0.001)
    pieces = split_on_pauses(flags, energy, max_sec=18.0, min_sec=2.0, pause_sec=0.48)
    assert pieces[0][0] == 0 and pieces[-1][1] == len(flags)
    for (_, b), (c, _) in itertools.pairwise(pieces):
        assert b == c  # contiguous: no audio is skipped
    assert all((b - a) * FRAME_SEC <= 18.0 + 1e-9 for a, b in pieces)
    first_cut = pieces[0][1]
    assert not flags[first_cut]  # the first cut falls inside the 1 s pause
    # the long stretch can only be cut at the 0.3 s breath (too short to be a "pause", but the quietest point)
    breath = 5 * per_sec + per_sec + 12 * per_sec
    assert any(breath <= b < breath + 4 for _, b in pieces)


# ---------------------------------------------------------------------------
# Output formats
# ---------------------------------------------------------------------------


def test_subtitle_formats() -> None:
    segs = [
        Segment(0.32, 3.84, "avrei bisogno di versare del denaro"),
        Segment(4.5, 12.0, " ".join(["parola"] * 30)),  # 209 chars: split into several cues
    ]
    assert to_txt(segs).splitlines()[0] == "avrei bisogno di versare del denaro"
    srt = to_srt(segs)
    assert srt.startswith("1\n00:00:00,320 --> 00:00:03,840\navrei bisogno di versare del denaro\n")
    blocks = srt.strip().split("\n\n")
    assert len(blocks) >= 4
    for b in blocks:
        lines = b.split("\n")
        assert len(lines) <= 4 and all(len(x) <= 42 for x in lines[2:])
    assert blocks[-1].split("\n")[1].endswith("00:00:12,000")
    vtt = to_vtt(segs)
    assert vtt.startswith("WEBVTT\n\n00:00:00.320 --> 00:00:03.840\n")
    data = json.loads(to_json(segs, file="x.wav"))
    assert data["file"] == "x.wav" and len(data["segments"]) == 2


def test_subtitles_split_evenly() -> None:
    # 97 characters: two cues of similar length, not a full cue plus a two-word leftover
    text = "la superficie della luna è costituita da rocce e polvere e il suo strato esterno si chiama crosta"
    blocks = to_srt([Segment(0.74, 7.66, text)]).strip().split("\n\n")
    assert len(blocks) == 2
    cue_texts = [" ".join(b.split("\n")[2:]) for b in blocks]
    assert " ".join(cue_texts) == text
    a, b = (len(x) for x in cue_texts)
    assert abs(a - b) <= 12
    # a short cue still stays on screen long enough to be read, when the sentence leaves room for it
    assert _cue_durations([80, 5], 3.0) == pytest.approx([1.8, 1.2])
    assert _cue_durations([80, 5], 2.0) == pytest.approx([2.0 * 80 / 85, 2.0 * 5 / 85])


# ---------------------------------------------------------------------------
# Model files
# ---------------------------------------------------------------------------


def test_model_store_prefers_explicit_dir_then_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "tokenizer.json").write_text("{}")
    (tmp_path / "b").mkdir()
    monkeypatch.setenv("ARIA_STT_MODEL_DIR", str(tmp_path / "b"))
    assert ModelStore(tmp_path / "a").path("tokenizer.json") == tmp_path / "a" / "tokenizer.json"
    env_store = ModelStore()
    assert env_store.local_dir == tmp_path / "b"
    assert env_store.missing(["tokenizer.json"]) == ["tokenizer.json"]
    with pytest.raises(FileNotFoundError):
        env_store.path("tokenizer.json")


def test_model_store_downloads_from_hugging_face_when_no_local_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    monkeypatch.delenv("ARIA_STT_MODEL_DIR", raising=False)
    monkeypatch.setattr("aria_stt.hub._source_checkout_dir", lambda: None)
    calls: list[tuple[str, str]] = []

    def fake_download(repo_id: str, filename: str) -> str:
        calls.append((repo_id, filename))
        p = tmp_path / filename
        p.write_text("x")
        return str(p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda repo, name: None)
    store = ModelStore()
    assert store.local_dir is None
    assert store.path("tokenizer.json") == tmp_path / "tokenizer.json"
    assert calls == [("manueldona/aria-stt", "tokenizer.json")]


# ---------------------------------------------------------------------------
# End to end with the real model (skipped when the model isn't on disk)
# ---------------------------------------------------------------------------

CLIP = BENCH_AUDIO / "minds14_test_0000039.flac"
EXPECTED = "avrei bisogno di versare del denaro sul mio conto come posso fare"


@pytest.mark.skipif(not (HAS_MODEL and HAS_CLIPS), reason="needs the v2 model and bench clips")
def test_cli_transcribe_plain_and_subtitles(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from aria_stt.cli import main

    assert main(["transcribe", str(CLIP), "--lm", "2gram", "--model-dir", str(MODEL_DIR), "--plain"]) == 0
    assert capsys.readouterr().out.strip() == EXPECTED
    out_dir = tmp_path / "out"
    args = ["transcribe", str(CLIP), "--lm", "off", "--model-dir", str(MODEL_DIR), "--srt", "--json"]
    assert main([*args, "--out-dir", str(out_dir), "--plain"]) == 0
    srt = (out_dir / f"{CLIP.stem}.srt").read_text()
    assert srt.startswith("1\n00:00:0") and "-->" in srt
    assert json.loads((out_dir / f"{CLIP.stem}.json").read_text())["segments"]


@pytest.mark.skipif(not (HAS_MODEL and HAS_CLIPS), reason="needs the v2 model and bench clips")
def test_live_recognizer_on_a_real_clip_matches_direct_streaming() -> None:
    """The microphone chain (pre-roll, VAD, AGC, line splitting) must not change what the model hears."""
    from aria_stt.dsp import load_audio
    from aria_stt.engine import AcousticModel, LiveRecognizer, make_decoder
    from aria_stt.text import edit_ops

    store = ModelStore(MODEL_DIR)
    model = AcousticModel(store, threads=1)
    clip = load_audio(CLIP)
    stream = model.new_stream()
    direct_logits = np.concatenate([stream.push(clip), stream.flush()])
    direct = make_decoder("2gram", model.tokens, store, live=True).decode(direct_logits)

    rec = LiveRecognizer(model, make_decoder("2gram", model.tokens, store, live=True))
    wav = np.concatenate([np.zeros(SR // 2, np.float32), clip, np.zeros(SR * 2, np.float32)])
    chunk = int(SR * FRAME_SEC)
    lines = []
    for i in range(0, len(wav), chunk):
        upd = rec.feed(wav[i : i + chunk])
        if upd.committed:
            lines.append(upd.committed)
    lines.append(rec.finish())
    live = " ".join(t for t in lines if t)
    assert live == direct
    s, d, n = edit_ops(EXPECTED.split(), live.split())
    assert s + d + n <= 2  # streaming hears "di diversa" for "di versare" on this phone clip
