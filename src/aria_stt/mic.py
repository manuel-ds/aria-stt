"""Zero-dependency live local microphone demo for Aria-STT (sliding-window live + VAD).

Usage:
    uv run python -m aria_stt.mic --model runs/pilot_v0_phonemes/best.safetensors
"""

from __future__ import annotations

import argparse
import json
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import torch

from aria_stt.audio import SR, LogMelSpectrogram, resample
from aria_stt.dataset import load_mel_stats
from aria_stt.decode import CTCDecoder, TransducerDecoder
from aria_stt.model import load_model
from aria_stt.text import Tokenizer

HTML = """<!doctype html>
<html lang="it">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Aria-STT — Live Microfono</title>
<style>
  body { font-family: -apple-system, system-ui, sans-serif; background: #0f1115; color: #e8ecf1;
         max-width: 720px; margin: 44px auto; padding: 0 20px; }
  h1 { font-size: 1.5rem; margin: 0 0 6px; }
  .sub { color: #8c96a6; font-size: 0.9rem; margin-bottom: 22px; }
  .controls { display: flex; align-items: center; gap: 14px; margin-bottom: 14px; }
  button { font-size: 1rem; font-weight: 600; padding: 12px 24px; border-radius: 999px; border: 0;
           cursor: pointer; background: #3b82f6; color: #fff; transition: background .15s; }
  button:hover { background: #2563eb; }
  button.rec { background: #ef4444; animation: pulse 1.2s infinite; }
  button.ghost { background: #1e2430; color: #cbd5e1; padding: 10px 16px; font-size: 0.85rem; }
  button.ghost:hover { background: #2a3242; }
  @keyframes pulse { 0%,100% { box-shadow: 0 0 0 0 rgba(239,68,68,.5); } 50% { box-shadow: 0 0 0 12px rgba(239,68,68,0); } }
  .meter { flex: 1; height: 10px; background: #1c212b; border-radius: 6px; overflow: hidden; }
  .meter > div { height: 100%; width: 0%; background: #22c55e; transition: width .05s; }
  .status { color: #9aa4b2; font-size: 0.85rem; margin-bottom: 16px; font-family: ui-monospace, monospace; }
  .live-box { background: #131926; border: 1px solid #2b4470; border-radius: 12px; padding: 16px 18px;
              margin-bottom: 18px; min-height: 54px; }
  .live-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: .08em; color: #60a5fa; margin-bottom: 6px; }
  .live-text { font-size: 1.25rem; line-height: 1.45; color: #dbeafe; min-height: 1.4em; }
  .live-meta { color: #7e8da3; font-size: 0.78rem; margin-top: 6px; font-family: ui-monospace, monospace; }
  .card { background: #161a22; border: 1px solid #242a36; border-radius: 12px; padding: 14px 18px; margin-bottom: 10px; }
  .text { font-size: 1.12rem; line-height: 1.45; }
  .meta { color: #8c96a6; font-size: 0.78rem; margin-top: 6px; font-family: ui-monospace, monospace; }
</style>
</head>
<body>
  <h1>Aria-STT — Trascrizione Live</h1>
  <div class="sub">Finestra scorrevole bidirezionale ogni ~350 ms + pausa automatica (VAD) &middot; 100% locale su CPU.</div>
  <div class="controls">
    <button id="btn">Avvia Live</button>
    <div class="meter"><div id="bar"></div></div>
    <button id="clearBtn" class="ghost">Pulisci</button>
  </div>
  <div class="status" id="status">Pronto. Premi "Avvia Live" o Barra Spaziatrice e parla.</div>
  <div class="live-box">
    <div class="live-label">In diretta</div>
    <div class="live-text" id="liveText">...</div>
    <div class="live-meta" id="liveMeta"></div>
  </div>
  <div id="log"></div>

<script>
const btn = document.getElementById('btn');
const clearBtn = document.getElementById('clearBtn');
const bar = document.getElementById('bar');
const statusEl = document.getElementById('status');
const liveText = document.getElementById('liveText');
const liveMeta = document.getElementById('liveMeta');
const logEl = document.getElementById('log');

const UPDATE_MS = 350;
const PAUSE_COMMIT_S = 0.9;
const MAX_UTT_S = 12.0;
const VAD_RMS = 0.012;

let ctx, stream, source, proc, timer = null;
let recording = false, inFlight = false, sr = 48000;
let chunks = [], totalSamples = 0;
let spokeInUtterance = false, silenceSec = 0.0;
let lastText = '';

function mergeChunks() {
  const pcm = new Float32Array(totalSamples);
  let off = 0;
  for (const c of chunks) { pcm.set(c, off); off += c.length; }
  return pcm;
}

function resetUtterance() {
  chunks = [];
  totalSamples = 0;
  spokeInUtterance = false;
  silenceSec = 0.0;
  lastText = '';
}

function commitCard(text, out) {
  if (!text || !text.trim()) return;
  const card = document.createElement('div');
  card.className = 'card';
  card.innerHTML = `<div class="text">${text}</div><div class="meta">${out.duration_s.toFixed(2)}s audio &middot; ${out.elapsed_ms.toFixed(0)} ms (${out.rtfx.toFixed(1)}x RT)</div>`;
  logEl.prepend(card);
}

async function sendCurrent(commitAfter) {
  if (totalSamples < sr * 0.25) return;
  if (inFlight && !commitAfter) return;
  inFlight = true;
  const pcm = mergeChunks();
  if (commitAfter) resetUtterance();
  try {
    const res = await fetch('/transcribe', {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream', 'X-Sample-Rate': String(sr) },
      body: pcm.buffer
    });
    const out = await res.json();
    lastText = out.text || '';
    if (commitAfter) {
      commitCard(lastText, out);
      liveText.textContent = recording ? '...' : 'Fermo.';
      liveMeta.textContent = '';
    } else {
      liveText.textContent = lastText || '...';
      liveMeta.textContent = `${out.duration_s.toFixed(1)}s finestra · ${out.elapsed_ms.toFixed(0)} ms (${out.rtfx.toFixed(0)}x RT)`;
    }
  } finally {
    inFlight = false;
  }
}

async function startLive() {
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: true }
  });
  ctx = new (window.AudioContext || window.webkitAudioContext)();
  sr = ctx.sampleRate;
  source = ctx.createMediaStreamSource(stream);
  proc = ctx.createScriptProcessor(4096, 1, 1);
  resetUtterance();

  proc.onaudioprocess = (e) => {
    const data = e.inputBuffer.getChannelData(0);
    let sum = 0;
    for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
    const rms = Math.sqrt(sum / data.length);
    const frameSec = data.length / sr;
    bar.style.width = Math.min(100, Math.round(rms * 450)) + '%';

    if (rms >= VAD_RMS) {
      spokeInUtterance = true;
      silenceSec = 0.0;
    } else if (spokeInUtterance) {
      silenceSec += frameSec;
    }

    // Keep ~0.35s pre-roll while waiting for speech so the first syllable is never clipped
    chunks.push(new Float32Array(data));
    totalSamples += data.length;
    if (!spokeInUtterance) {
      const maxPre = Math.floor(sr * 0.35);
      while (totalSamples > maxPre && chunks.length > 1) {
        totalSamples -= chunks[0].length;
        chunks.shift();
      }
      return;
    }

    const uttSec = totalSamples / sr;
    if (silenceSec >= PAUSE_COMMIT_S || uttSec >= MAX_UTT_S) {
      sendCurrent(true);
    }
  };

  source.connect(proc);
  proc.connect(ctx.destination);
  recording = true;
  btn.textContent = 'Ferma Live';
  btn.classList.add('rec');
  liveText.textContent = '...';
  statusEl.textContent = `Live attivo (${sr} Hz) · parla liberamente, le pause salvano la frase.`;

  timer = setInterval(() => {
    if (recording && spokeInUtterance && !inFlight) sendCurrent(false);
  }, UPDATE_MS);
}

async function stopLive() {
  recording = false;
  if (timer) { clearInterval(timer); timer = null; }
  btn.textContent = 'Avvia Live';
  btn.classList.remove('rec');
  bar.style.width = '0%';
  proc.disconnect(); source.disconnect();
  stream.getTracks().forEach(t => t.stop());
  await ctx.close();
  if (spokeInUtterance) await sendCurrent(true);
  resetUtterance();
  statusEl.textContent = 'Fermo. Premi "Avvia Live" per ricominciare.';
}

btn.onclick = () => (recording ? stopLive() : startLive().catch(err => { statusEl.textContent = 'Errore microfono: ' + err; }));
clearBtn.onclick = () => { logEl.innerHTML = ''; };
window.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && !e.repeat) { e.preventDefault(); btn.click(); }
});
</script>
</body>
</html>
"""


def run_server(
    model_path: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    threads: int = 2,
    open_browser: bool = True,
    lm_path: Path | None = None,
    beam_width: int = 32,
    lm_alpha: float = 0.35,
    lm_beta: float = 1.0,
    decode_mode: str = "auto",
    transducer_beam: int = 1,
) -> None:
    torch.set_num_threads(threads)
    run_dir = model_path.parent
    tokenizer = Tokenizer.load(run_dir / "tokenizer.json")
    mel_mean, mel_std = load_mel_stats(run_dir)
    model = load_model(model_path, map_location="cpu")
    mel_fn = LogMelSpectrogram(pad_mode=model.c.mel_pad_mode)
    mel_fn.set_stats(mel_mean, mel_std)

    use_transducer = (decode_mode == "transducer") or (
        decode_mode == "auto" and model.c.transducer and lm_path is None
    )
    ctc_decoder = None if use_transducer else CTCDecoder(
        tokenizer, lm_path=lm_path, beam_width=beam_width, alpha=lm_alpha, beta=lm_beta
    )
    rnnt_decoder = TransducerDecoder(tokenizer, beam_size=transducer_beam) if use_transducer else None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path != "/transcribe":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            orig_sr = int(float(self.headers.get("X-Sample-Rate", str(SR))))
            raw = self.rfile.read(length)
            wav = np.frombuffer(raw, dtype=np.float32).copy()
            if orig_sr != SR and wav.size > 0:
                wav = resample(wav, orig_sr, SR)

            dur = len(wav) / SR
            t0 = time.perf_counter()
            if wav.size < 160:
                text = ""
            else:
                with torch.inference_mode():
                    mel, ml = mel_fn(torch.from_numpy(wav).unsqueeze(0))
                    out = model(mel, ml)
                    if rnnt_decoder is not None:
                        text = rnnt_decoder.decode_hidden(model, out["hidden"], out["lengths"])[0]  # type: ignore[arg-type]
                    else:
                        assert ctc_decoder is not None
                        text = ctc_decoder.decode_logits(out["logits"], out["lengths"])[0]  # type: ignore[arg-type]
            elapsed = time.perf_counter() - t0
            rtfx = dur / max(elapsed, 1e-9)
            print(f"[{dur:.2f}s -> {elapsed * 1000:.0f} ms, {rtfx:.1f}x RT] {text or '(silenzio)'}", flush=True)

            payload = json.dumps(
                {"text": text, "duration_s": dur, "elapsed_ms": elapsed * 1000.0, "rtfx": rtfx},
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    url = f"http://{host}:{port}"
    if use_transducer:
        lm_note = f", transducer (beam={transducer_beam})"
    elif lm_path:
        lm_note = f", ctc+lm={lm_path.name} (alpha={lm_alpha}, beta={lm_beta})"
    else:
        lm_note = ", ctc greedy"
    print(f"Aria-STT Live Mic pronto su {url} (modello: {model_path}{lm_note}, CPU threads={threads})")
    print("Premi Ctrl+C per chiudere.")
    if open_browser:
        webbrowser.open(url)
    HTTPServer((host, port), Handler).serve_forever()


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m aria_stt.mic", description="Live local microphone demo for Aria-STT.")
    p.add_argument("--model", type=Path, default=Path("runs/pilot_v0_phonemes/best.safetensors"))
    p.add_argument("--lm", type=Path, default=None, help="Optional KenLM binary/ARPA model for CTC beam search.")
    p.add_argument("--beam-width", type=int, default=32)
    p.add_argument("--lm-alpha", type=float, default=0.35)
    p.add_argument("--lm-beta", type=float, default=1.0)
    p.add_argument("--decode-mode", choices=("auto", "transducer", "ctc"), default="auto")
    p.add_argument("--transducer-beam", type=int, default=1)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    run_server(
        args.model,
        host=args.host,
        port=args.port,
        threads=args.threads,
        open_browser=not args.no_browser,
        lm_path=args.lm,
        beam_width=args.beam_width,
        lm_alpha=args.lm_alpha,
        lm_beta=args.lm_beta,
        decode_mode=args.decode_mode,
        transducer_beam=args.transducer_beam,
    )


if __name__ == "__main__":
    main()
