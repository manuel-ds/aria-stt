"""Numerical and behavioral parity tests between Python/PyTorch and the pure-JS browser engine (`web/`)."""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from aria_stt.audio import LogMelSpectrogram, StreamingLogMel
from aria_stt.model import AriaSTT, Config

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
HAS_NODE = shutil.which("node") is not None


def _run_node(script: str) -> str:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(WEB_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
@pytest.mark.parametrize("pad_mode", ["reflect", "constant"])
def test_js_offline_logmel_matches_pytorch(pad_mode: str) -> None:
    rng = np.random.default_rng(42)
    wav = rng.standard_normal(16000 * 2 + 373).astype(np.float32) * 0.2
    mean = rng.uniform(-8.0, -4.0, size=80).astype(np.float32)
    std = rng.uniform(1.5, 3.5, size=80).astype(np.float32)

    mel_fn = LogMelSpectrogram(pad_mode=pad_mode)
    mel_fn.set_stats(torch.from_numpy(mean), torch.from_numpy(std))
    with torch.inference_mode():
        pt_mel, pt_lens = mel_fn(torch.from_numpy(wav))
    pt_np = pt_mel[0, : int(pt_lens[0])].numpy()

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        wav.tofile(tmp / "wav.f32")
        (tmp / "stats.json").write_text(json.dumps({"mean": mean.tolist(), "std": std.tolist()}))
        out_path = tmp / "mel.f32"

        out = _run_node(
            f"""
import fs from "node:fs";
import {{ computeOfflineLogMel }} from "./mel.js";
const buf = fs.readFileSync({json.dumps(str(tmp / "wav.f32"))});
const wav = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
const stats = JSON.parse(fs.readFileSync({json.dumps(str(tmp / "stats.json"))}, "utf8"));
const res = computeOfflineLogMel(wav, stats.mean, stats.std, {json.dumps(pad_mode)});
fs.writeFileSync({json.dumps(str(out_path))}, Buffer.from(res.data.buffer));
console.log(res.frames);
"""
        )
        js_frames = int(out)
        js_np = np.fromfile(out_path, dtype=np.float32).reshape(js_frames, 80)

    assert js_frames == pt_np.shape[0]
    max_diff = float(np.abs(js_np - pt_np).max())
    assert max_diff < 5e-5, f"pad_mode={pad_mode} max_diff={max_diff:.2e}"


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
def test_js_streaming_logmel_matches_pytorch() -> None:
    rng = np.random.default_rng(7)
    wav = rng.standard_normal(16000 * 3 + 111).astype(np.float32) * 0.15
    mean = np.full(80, -6.0, dtype=np.float32)
    std = np.full(80, 2.5, dtype=np.float32)

    mel_fn = LogMelSpectrogram(pad_mode="constant")
    mel_fn.set_stats(torch.from_numpy(mean), torch.from_numpy(std))
    pt_stream = StreamingLogMel(mel_fn)

    splits = [731, 1280, 1280, 5000, 1280, 9999, len(wav)]
    pt_chunks = []
    prev = 0
    for s in splits:
        end = min(prev + s, len(wav))
        if prev < end:
            pt_chunks.append(pt_stream.push(wav[prev:end]))
            prev = end
    pt_chunks.append(pt_stream.flush())
    pt_np = torch.cat(pt_chunks, dim=1)[0].numpy()

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        wav.tofile(tmp / "wav.f32")
        out_path = tmp / "mel.f32"
        out = _run_node(
            f"""
import fs from "node:fs";
import {{ StreamingLogMel }} from "./mel.js";
const buf = fs.readFileSync({json.dumps(str(tmp / "wav.f32"))});
const wav = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
const mean = new Float32Array(80).fill(-6.0);
const std = new Float32Array(80).fill(2.5);
const st = new StreamingLogMel(mean, std);
const splits = {json.dumps(splits)};
const parts = [];
let prev = 0, totalFrames = 0;
for (const s of splits) {{
  const end = Math.min(prev + s, wav.length);
  if (prev < end) {{
    const r = st.push(wav.subarray(prev, end));
    if (r.frames > 0) {{ parts.push(r.data); totalFrames += r.frames; }}
    prev = end;
  }}
}}
const fl = st.flush();
if (fl.frames > 0) {{ parts.push(fl.data); totalFrames += fl.frames; }}
const merged = new Float32Array(totalFrames * 80);
let off = 0;
for (const p of parts) {{ merged.set(p, off); off += p.length; }}
fs.writeFileSync({json.dumps(str(out_path))}, Buffer.from(merged.buffer));
console.log(totalFrames);
"""
        )
        js_frames = int(out)
        js_np = np.fromfile(out_path, dtype=np.float32).reshape(js_frames, 80)

    assert js_frames == pt_np.shape[0]
    max_diff = float(np.abs(js_np - pt_np).max())
    assert max_diff < 5e-5, f"streaming mel max_diff={max_diff:.2e}"


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
def test_js_ctc_decoder_incremental_and_lexicon() -> None:
    tokens = ["<blank>", "▁ciao", "▁mondo", "▁mando", "▁", "la", "o"]
    V = len(tokens)
    # Construct ambiguous logits where "mando" is slightly ahead acoustically (-0.05) vs "mondo",
    # and lexicon strongly prefers "mondo" over "mando", plus test standalone "▁" followed by "la".
    T = 8
    logits = np.full((T, V), -10.0, dtype=np.float32)
    logits[0, 1] = 4.0  # ▁ciao
    logits[1, 0] = 5.0  # blank
    logits[2, 3] = 2.05  # ▁mando (slightly higher greedy)
    logits[2, 2] = 2.00  # ▁mondo (slightly lower greedy, much higher in lexicon)
    logits[3, 0] = 5.0  # blank
    logits[4, 4] = 4.0  # standalone "▁"
    logits[5, 0] = 5.0  # blank
    logits[6, 5] = 4.0  # "la" (must have space before it!)
    logits[7, 0] = 5.0  # blank

    lex_tsv = "# unk=-8.00 count=3 source=counts\nciao\t-2.00\nmondo\t-2.50\nla\t-1.50\n"

    out = _run_node(
        f"""
import {{ CtcBeamDecoder, greedyDecode, parseLexiconTsv }} from "./ctc_decoder.js";
const tokens = {json.dumps(tokens)};
const logits = Float32Array.from({json.dumps(logits.reshape(-1).tolist())});
const lex = parseLexiconTsv({json.dumps(lex_tsv)});
const greedy = greedyDecode(logits, {T}, {V}, tokens);
const dec = new CtcBeamDecoder(tokens, lex, {{ beamWidth: 16, alpha: 0.5, beta: 0.5 }});
const oneshot = dec.decode(logits, {T});
dec.reset();
for (let t = 0; t < {T}; t++) dec.step(logits, t * {V});
const incremental = dec.bestText(true);
console.log(JSON.stringify({{ greedy, oneshot, incremental }}));
"""
    )
    res = json.loads(out)
    assert res["greedy"] == "ciao mando la"
    assert res["oneshot"] == "ciao mondo la"
    assert res["incremental"] == res["oneshot"]


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
@pytest.mark.parametrize("dual_speed", [True, False])
def test_js_emformer_cache_shapes_match_pytorch(dual_speed: bool) -> None:
    cfg = Config(
        vocab_size=1024,
        n_mels=80,
        d_model=192,
        n_layers=12,
        n_heads=4,
        conv_kernel=9,
        dual_speed=dual_speed,
        causal_conv=True,
    )
    model = AriaSTT(cfg).eval()
    pt_cache = model.init_stream_cache(batch_size=1, chunk_size=6, left_chunks=4)
    pt_shapes = {k: list(v.shape) for k, v in pt_cache.items()}

    js_cfg = {
        "dual_speed": dual_speed,
        "d_model": 192,
        "n_layers": 12,
        "n_heads": 4,
        "conv_kernel": 9,
        "stream_chunk_size": 6,
        "stream_left_chunks": 4,
    }
    out = _run_node(
        f"""
import {{ buildInitialStreamCaches }} from "./engine.js";
const fakeOrt = {{
  Tensor: class {{
    constructor(type, data, dims) {{ this.type = type; this.data = data; this.dims = dims; }}
  }}
}};
const caches = buildInitialStreamCaches(fakeOrt, {json.dumps(js_cfg)});
const shapes = Object.fromEntries(Object.entries(caches).map(([k, v]) => [k, v.dims]));
console.log(JSON.stringify(shapes));
"""
    )
    js_shapes = json.loads(out)
    assert js_shapes == pt_shapes


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
def test_build_lexicon_script_roundtrip(tmp_path: Path) -> None:
    import sys

    src = tmp_path / "unigrams.txt"
    src.write_text("di\ne\nche\nla\nil\n", encoding="utf-8")
    out_gz = tmp_path / "lex.tsv.gz"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "build_lexicon.py"), "--input", str(src), "--out", str(out_gz)],
        check=True,
    )
    text = gzip.decompress(out_gz.read_bytes()).decode("utf-8")
    out = _run_node(
        f"""
import {{ parseLexiconTsv }} from "./ctc_decoder.js";
const lex = parseLexiconTsv({json.dumps(text)});
console.log(JSON.stringify({{ count: lex.count, hasDi: lex.map.has("di"), unk: lex.unkScore }}));
"""
    )
    parsed = json.loads(out)
    assert parsed["count"] == 5
    assert parsed["hasDi"] is True
    assert parsed["unk"] < -2.0


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
def test_js_bigram_arpa_resolves_italian_homophones(tmp_path: Path) -> None:
    import sys

    # Minimal KenLM 2-gram ARPA file where "o" > "ho" in unigram,
    # but "ho ventinove" strongly beats "o ventinove" via bigram probability.
    arpa = tmp_path / "mini.arpa"
    arpa.write_text(
        "\\data\\\nngram 1=5\nngram 2=2\n\n"
        "\\1-grams:\n"
        "-6.00\t<unk>\n"
        "-1.50\to\t-0.50\n"
        "-2.20\tho\t-0.30\n"
        "-3.50\tventinove\t-0.20\n"
        "-2.00\tanni\t-0.20\n\n"
        "\\2-grams:\n"
        "-1.20\tho ventinove\n"
        "-1.10\tventinove anni\n\n"
        "\\end\\\n",
        encoding="utf-8",
    )
    out_gz = tmp_path / "lex2.tsv.gz"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "build_lexicon.py"), "--arpa", str(arpa), "--out", str(out_gz)],
        check=True,
    )
    text = gzip.decompress(out_gz.read_bytes()).decode("utf-8")

    tokens = ["<blank>", "▁o", "▁ho", "▁ventinove", "▁anni"]
    V = len(tokens)
    T = 6
    logits = np.full((T, V), -10.0, dtype=np.float32)
    # Acoustically "o" is slightly ahead of "ho" (+0.05), so 1-gram or greedy picks "o ventinove anni",
    # while the 2-gram must pick "ho ventinove anni"!
    logits[0, 1] = 2.05  # ▁o
    logits[0, 2] = 2.00  # ▁ho
    logits[1, 0] = 5.0
    logits[2, 3] = 4.0  # ▁ventinove
    logits[3, 0] = 5.0
    logits[4, 4] = 4.0  # ▁anni
    logits[5, 0] = 5.0

    out = _run_node(
        f"""
import {{ CtcBeamDecoder, greedyDecode, parseLexiconTsv }} from "./ctc_decoder.js";
const tokens = {json.dumps(tokens)};
const logits = Float32Array.from({json.dumps(logits.reshape(-1).tolist())});
const lex = parseLexiconTsv({json.dumps(text)});
const greedy = greedyDecode(logits, {T}, {V}, tokens);
const dec = new CtcBeamDecoder(tokens, lex, {{ beamWidth: 16, alpha: 0.4, beta: 1.5 }});
const decoded = dec.decode(logits, {T});
console.log(JSON.stringify({{ order: lex.order, bigrams: lex.bigramCount, greedy, decoded }}));
"""
    )
    res = json.loads(out)
    assert res["order"] == 2
    assert res["bigrams"] == 2
    assert res["greedy"] == "o ventinove anni"
    assert res["decoded"] == "ho ventinove anni"

