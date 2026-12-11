/**
 * Aria-stt in the browser: the same ONNX networks as the `aria-stt` command, run by onnxruntime-web.
 *
 *   model_int8.onnx         whole recordings, full context; also returns the phoneme draft (every 40 ms)
 *   model_stream_int8.onnx  live audio: 480 ms chunks + 160 ms lookahead, fixed-size caches
 *
 * The spectrogram (mel.js) and the 2-gram beam search (ctc_decoder.js) are tested against Python.
 */

import { CtcBeamDecoder, greedyDecode, loadLexiconUrl } from "./ctc_decoder.js";
import { N_MELS, SR, StreamingLogMel, computeOfflineLogMel } from "./mel.js";

/**
 * Initial (all-zero) streaming caches, shaped like `AriaSTT.init_stream_cache()` in `src/aria_stt/model.py`.
 */
export function buildInitialStreamCaches(ort, cfg) {
  const dualSpeed = Boolean(cfg.dual_speed);
  const dModel = cfg.d_model ?? 192;
  const nHeads = cfg.n_heads ?? 4;
  const headDim = dModel / nHeads;
  const nLayers = cfg.n_layers ?? 12;
  const convKernel = cfg.conv_kernel ?? 9;
  const chunkSize = cfg.stream_chunk_size ?? 6;
  const leftChunks = cfg.stream_left_chunks ?? 4;
  const cacheSlow = leftChunks * chunkSize;
  const cacheFast = 2 * cacheSlow;
  const f1 = Math.floor((N_MELS + 1) / 2);
  const f2 = Math.floor((f1 + 1) / 2);
  const nFast = dualSpeed
    ? (Array.isArray(cfg.interctc_layers) && cfg.interctc_layers.length > 0 ? cfg.interctc_layers[0] : 4)
    : 0;
  const nSlow = nLayers - nFast;

  const zeros = (dims) => new ort.Tensor("float32", new Float32Array(dims.reduce((a, b) => a * b, 1)), dims);

  if (dualSpeed) {
    return {
      sub1: zeros([1, 1, 1, N_MELS]),
      sub2: zeros([1, dModel, 1, f1]),
      down: zeros([1, dModel, 1]),
      k_fast: zeros([nFast, 1, nHeads, cacheFast, headDim]),
      v_fast: zeros([nFast, 1, nHeads, cacheFast, headDim]),
      k_slow: zeros([nSlow, 1, nHeads, cacheSlow, headDim]),
      v_slow: zeros([nSlow, 1, nHeads, cacheSlow, headDim]),
      conv: zeros([nLayers, 1, dModel, convKernel - 1]),
      offset: new ort.Tensor("int64", BigInt64Array.from([0n]), [1]),
    };
  }
  return {
    sub1: zeros([1, 1, 1, N_MELS]),
    sub2: zeros([1, dModel, 1, f1]),
    sub3: zeros([1, dModel, 1, f2]),
    k_slow: zeros([nLayers, 1, nHeads, cacheSlow, headDim]),
    v_slow: zeros([nLayers, 1, nHeads, cacheSlow, headDim]),
    conv: zeros([nLayers, 1, dModel, convKernel - 1]),
    offset: new ort.Tensor("int64", BigInt64Array.from([0n]), [1]),
  };
}

/** Best symbol per frame: Int32Array of length T. */
export function argmaxFrames(logits, T, V) {
  const out = new Int32Array(T);
  for (let t = 0; t < T; t++) {
    const off = t * V;
    let best = 0;
    let bestVal = logits[off];
    for (let v = 1; v < V; v++) {
      if (logits[off + v] > bestVal) {
        bestVal = logits[off + v];
        best = v;
      }
    }
    out[t] = best;
  }
  return out;
}

/** The two CTC rules on a frame path: merge repeats, drop blanks (id 0). Returns [{id, t}] (t = first frame). */
export function collapsePath(path) {
  const out = [];
  let prev = -1;
  for (let t = 0; t < path.length; t++) {
    const id = path[t];
    if (id !== 0 && id !== prev) out.push({ id, t });
    prev = id;
  }
  return out;
}

export class AriaSTTWebEngine {
  constructor() {
    this.ort = null;
    this.manifest = null;
    this.config = {};
    this.tokens = [];
    this.phonemes = [];
    this.melMean = null;
    this.melStd = null;
    this.lexicon = null;
    this.offlineSession = null;
    this.streamSession = null;
    this.streamCacheKeys = [];
  }

  get hasStreaming() {
    return this.streamSession !== null;
  }

  get hasOffline() {
    return this.offlineSession !== null;
  }

  /**
   * Loads the manifest, tokenizer, Mel statistics, lexicon and both ONNX networks.
   * @param {string} baseUrl folder (or URL) holding the model files and `model_manifest.json`
   * @param {(stage: string, pct: number) => void} onProgress stages: manifest, lexicon, stream, offline, ready
   * @param {object|null} manifest a manifest to use instead of fetching `model_manifest.json`
   */
  async init(baseUrl = "./model", onProgress = () => {}, manifest = null) {
    if (typeof window === "undefined" || !window.ort) throw new Error("onnxruntime-web (window.ort) is not loaded");
    this.ort = window.ort;
    this.ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    this.ort.env.wasm.simd = true;
    const url = (name) => `${baseUrl}/${name}`;

    onProgress("manifest", 5);
    if (manifest === null) {
      const resp = await fetch(url("model_manifest.json"));
      if (!resp.ok) throw new Error(`can't read ${url("model_manifest.json")} (${resp.status})`);
      manifest = await resp.json();
    }
    this.manifest = manifest;
    this.config = manifest.config || {};

    const [tok, mel, phon] = await Promise.all([
      fetch(url(manifest.tokenizer)).then((r) => r.json()),
      fetch(url(manifest.mel_stats)).then((r) => r.json()),
      manifest.phonemes ? fetch(url(manifest.phonemes)).then((r) => r.json()) : Promise.resolve(null),
    ]);
    this.tokens = tok.tokens;
    this.melMean = Float32Array.from(mel.mean);
    this.melStd = Float32Array.from(mel.std);
    if (phon) {
      // phoneme_vocab.json maps symbol -> id (0 is the blank)
      this.phonemes = [];
      for (const [sym, id] of Object.entries(phon)) this.phonemes[id] = sym;
      this.phonemes[0] = "";
    }

    if (manifest.lexicon) {
      onProgress("lexicon", 15);
      try {
        this.lexicon = await loadLexiconUrl(url(manifest.lexicon));
      } catch (err) {
        console.warn("lexicon failed to load, using greedy decoding:", err);
        this.lexicon = null;
      }
    }

    const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
    if (manifest.stream_onnx) {
      onProgress("stream", 35);
      this.streamSession = await this.ort.InferenceSession.create(url(manifest.stream_onnx), opts);
      this.streamCacheKeys = this.streamSession.inputNames.slice(1);
    }
    if (manifest.offline_onnx) {
      onProgress("offline", 70);
      this.offlineSession = await this.ort.InferenceSession.create(url(manifest.offline_onnx), opts);
    }
    if (!this.hasStreaming && !this.hasOffline) throw new Error("no ONNX model in the manifest");
    onProgress("ready", 100);
    return this.getInfo();
  }

  getInfo() {
    const chunk = this.config.stream_chunk_size ?? 6;
    const right = this.config.stream_right_context ?? 2;
    let cacheBytes = 0;
    if (this.hasStreaming) {
      for (const t of Object.values(buildInitialStreamCaches(this.ort, this.config))) cacheBytes += t.data.byteLength;
    }
    const m = this.manifest || {};
    return {
      offlineMb: m.offline_mb ?? 0,
      streamMb: m.stream_mb ?? 0,
      lexiconMb: (m.lexicon_kb ?? 0) / 1024,
      downloadMb: (m.offline_mb ?? 0) + (m.stream_mb ?? 0) + (m.lexicon_kb ?? 0) / 1024,
      lexiconWords: this.lexicon?.count ?? 0,
      lexiconPairs: this.lexicon?.bigramCount ?? 0,
      chunkMs: chunk * 80,
      lookaheadMs: right * 80,
      latencyMs: (chunk + right) * 80,
      leftChunks: this.config.stream_left_chunks ?? 4,
      cacheKb: Math.round(cacheBytes / 1024), // KiB, as in the README (679)
      threads: this.ort?.env?.wasm?.numThreads ?? 1,
      hasPhonemes: this.phonemes.length > 0,
    };
  }

  _beamDecoder(lexicon, beamWidth) {
    return new CtcBeamDecoder(this.tokens, lexicon ? this.lexicon : null, { beamWidth, alpha: 0.35, beta: 1.8 });
  }

  /**
   * Everything about one recording, with the full-context network: the spectrogram, the phoneme draft,
   * the word pieces frame by frame, and the text with and without the language model.
   */
  async analyze(pcm16k, { lexicon = true } = {}) {
    const audioSec = pcm16k.length / SR;
    const V = this.tokens.length;
    const empty = { audioSec, text: "", greedyText: "", melFrames: 0, tOut: 0, V, path: new Int32Array(0), pieces: [] };
    if (pcm16k.length < 1600) return empty;
    if (!this.hasOffline) {
      const s = this.createStream({ lexicon });
      const t0 = performance.now();
      await s.push(pcm16k);
      const fin = await s.finish();
      return { ...empty, text: fin.text, greedyText: fin.greedyText, inferMs: performance.now() - t0, decodeMs: 0 };
    }

    const t0 = performance.now();
    const padMode = this.config.mel_pad_mode || "constant";
    const { data: mel, frames: T } = computeOfflineLogMel(pcm16k, this.melMean, this.melStd, padMode);
    const t1 = performance.now();
    const outs = await this.offlineSession.run({
      mel: new this.ort.Tensor("float32", mel, [1, T, N_MELS]),
      mel_lengths: new this.ort.Tensor("int64", BigInt64Array.from([BigInt(T)]), [1]),
    });
    const t2 = performance.now();

    const tOut = Number(outs.lengths.data[0]);
    const logits = outs.logits.data;
    const path = argmaxFrames(logits, tOut, V);
    const pieces = collapsePath(path).map(({ id, t }) => ({ id, t, piece: this.tokens[id] }));
    const greedyText = greedyDecode(logits, tOut, V, this.tokens);
    const text = lexicon && this.lexicon ? this._beamDecoder(true, 28).decode(logits, tOut) : greedyText;
    const t3 = performance.now();

    let phon = null;
    if (outs.phoneme_logits && this.phonemes.length) {
      const P = outs.phoneme_logits.dims[2];
      const tPh = Math.min(outs.phoneme_logits.dims[1], tOut * 2);
      const pPath = argmaxFrames(outs.phoneme_logits.data, tPh, P);
      phon = {
        tPh,
        path: pPath,
        items: collapsePath(pPath).map(({ id, t }) => ({ id, t, sym: this.phonemes[id] || "?" })),
      };
    }
    return {
      audioSec,
      mel,
      melFrames: T,
      logits,
      tOut,
      V,
      path,
      pieces,
      phon,
      greedyText,
      text,
      melMs: t1 - t0,
      inferMs: t2 - t0,
      decodeMs: t3 - t2,
      totalMs: t3 - t0,
    };
  }

  /** A live session over the streaming network (one per sentence). */
  createStream({ lexicon = true } = {}) {
    return new StreamSession(this, lexicon);
  }
}

/** Live audio in, text out: 480 ms chunks with 160 ms lookahead, caches of fixed size. */
export class StreamSession {
  constructor(engine, lexicon) {
    this.engine = engine;
    this.lexicon = lexicon && engine.lexicon !== null;
    const c = engine.config;
    this.C = c.stream_chunk_size ?? 6;
    this.R = c.stream_right_context ?? 2;
    this.reset();
  }

  reset() {
    const e = this.engine;
    this.melStream = new StreamingLogMel(e.melMean, e.melStd);
    this.ring = new Float32Array(0);
    this.ringFrames = 0;
    this.caches = buildInitialStreamCaches(e.ort, e.config);
    this.decoder = e._beamDecoder(this.lexicon, 24);
    this.prevId = 0;
    this.greedy = [];
    this.steps = 0;
    this.inferMs = 0;
  }

  _append(melOut) {
    if (melOut.frames <= 0) return;
    const merged = new Float32Array(this.ring.length + melOut.data.length);
    merged.set(this.ring, 0);
    merged.set(melOut.data, this.ring.length);
    this.ring = merged;
    this.ringFrames += melOut.frames;
  }

  async _step(melSlice, win) {
    const e = this.engine;
    const inputs = { mel_chunk: new e.ort.Tensor("float32", melSlice, [1, win, N_MELS]) };
    for (const k of e.streamCacheKeys) inputs[k] = this.caches[k];
    const t0 = performance.now();
    const outs = await e.streamSession.run(inputs);
    this.inferMs += performance.now() - t0;
    this.steps++;
    const names = e.streamSession.outputNames;
    for (let i = 0; i < e.streamCacheKeys.length; i++) this.caches[e.streamCacheKeys[i]] = outs[names[i + 1]];
    const logits = outs[names[0]];
    const T = logits.dims[1];
    const V = e.tokens.length;
    const path = argmaxFrames(logits.data, T, V);
    for (let t = 0; t < T; t++) {
      if (path[t] !== 0 && path[t] !== this.prevId) this.greedy.push(e.tokens[path[t]]);
      this.prevId = path[t];
    }
    this.decoder.pushFrames(logits.data, T);
  }

  greedyText() {
    return this.greedy.join("").replaceAll("▁", " ").replace(/\s+/g, " ").trim();
  }

  text(final = false) {
    return this.lexicon ? this.decoder.bestText(final) : this.greedyText();
  }

  /** Feeds 16 kHz audio; runs every complete chunk. Returns the current best text. */
  async push(pcm) {
    this._append(this.melStream.push(pcm));
    const step = 8 * this.C;
    const win = 8 * (this.C + this.R);
    let ran = 0;
    while (this.ringFrames >= win) {
      const slice = this.ring.slice(0, win * N_MELS);
      this.ring = this.ring.slice(step * N_MELS);
      this.ringFrames -= step;
      await this._step(slice, win);
      ran++;
    }
    return { ran, partial: ran ? this.text(false) : null };
  }

  /** Flushes the audio still waiting for its lookahead and returns the final text. */
  async finish() {
    this._append(this.melStream.flush());
    const step = 8 * this.C;
    const win = 8 * (this.C + this.R);
    if (this.ringFrames > 0) {
      const total = Math.max(win, Math.ceil(this.ringFrames / step) * step + 8 * this.R);
      const padded = new Float32Array(total * N_MELS);
      padded.set(this.ring, 0);
      for (let pos = 0; pos + win <= total && pos < this.ringFrames; pos += step) {
        await this._step(padded.subarray(pos * N_MELS, (pos + win) * N_MELS), win);
      }
    }
    this.ring = new Float32Array(0);
    this.ringFrames = 0;
    return { text: this.text(true), greedyText: this.greedyText() };
  }
}
