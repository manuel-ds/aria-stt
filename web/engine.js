/**
 * Dual-mode Aria-STT Web Engine (100% client-side ONNX Runtime Web).
 *
 * Automatically adapts to whichever checkpoint is served at `/model/`:
 *   - v1 (`model_int8.onnx` only): windowed live transcription + silence endpointing + full-utterance offline.
 *   - v2 (`model_stream_int8.onnx` + optional `model_int8.onnx`): true O(1) Emformer streaming
 *     (480 ms chunk + 160 ms lookahead, fixed KV/conv caches) + full-context offline for files.
 */

import { CtcBeamDecoder, greedyDecode, loadLexiconUrl } from "./ctc_decoder.js";
import { N_MELS, SR, StreamingLogMel, computeOfflineLogMel } from "./mel.js";

/**
 * Computes exact initial O(1) streaming cache shapes for a dual-speed or standard FastConformer.
 * Matches `AriaSTT.init_stream_cache()` in `src/aria_stt/model.py`.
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

  const zeros = (dims) => {
    const size = dims.reduce((a, b) => a * b, 1);
    return new ort.Tensor("float32", new Float32Array(size), dims);
  };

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

export class AriaSTTWebEngine {
  constructor() {
    this.ort = null;
    this.manifest = null;
    this.config = null;
    this.tokens = [];
    this.melMean = null;
    this.melStd = null;
    this.lexicon = null;

    this.offlineSession = null;
    this.streamSession = null;
    this.streamCacheKeys = [];
    this.hasStreaming = false;
    this.hasOffline = false;

    // Live state
    this._liveMode = "windowed"; // "streaming" | "windowed"
    this._useLexicon = true;
    this._streamMel = null;
    this._melRing = new Float32Array(0);
    this._melRingFrames = 0;
    this._streamCaches = null;
    this._streamDecoder = null;
    this._streamGreedyIds = [];

    // Windowed live state (for v1 or forced offline-windowed mode)
    this._pcmChunks = [];
    this._pcmSamples = 0;
    this._speechDetected = false;
    this._silenceMs = 0;
    this._lastInferTime = 0;
    this._inferBusy = false;
  }

  /**
   * Loads model metadata, tokenizer, Mel stats, optional 1-gram lexicon, and ONNX session(s).
   * @param {string} baseUrl - Usually "/model"
   * @param {(msg: string, pct: number) => void} [onProgress]
   */
  async init(baseUrl = "/model", onProgress = () => {}) {
    if (typeof window === "undefined" || !window.ort) {
      throw new Error("onnxruntime-web (window.ort) is not loaded");
    }
    this.ort = window.ort;

    // Single-threaded WASM works everywhere without COOP/COEP issues; multi-threaded when isolated
    this.ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    this.ort.env.wasm.simd = true;

    onProgress("Lettura manifest modello…", 10);
    const manResp = await fetch(`${baseUrl}/model_manifest.json`);
    if (!manResp.ok) throw new Error(`Impossibile leggere ${baseUrl}/model_manifest.json (${manResp.status})`);
    this.manifest = await manResp.json();
    this.config = this.manifest.config || {};

    onProgress("Caricamento tokenizer e statistiche Mel…", 20);
    const [tokResp, melResp] = await Promise.all([
      fetch(`${baseUrl}/${this.manifest.tokenizer}`),
      fetch(`${baseUrl}/${this.manifest.mel_stats}`),
    ]);
    const tokJson = await tokResp.json();
    const melJson = await melResp.json();
    this.tokens = tokJson.tokens;
    this.melMean = Float32Array.from(melJson.mean);
    this.melStd = Float32Array.from(melJson.std);

    if (this.manifest.lexicon) {
      onProgress("Caricamento lessico 1-gramma italiano (~0.5 MB)…", 35);
      try {
        this.lexicon = await loadLexiconUrl(`${baseUrl}/${this.manifest.lexicon}`);
      } catch (err) {
        console.warn("Lexicon load failed, falling back to greedy:", err);
        this.lexicon = null;
      }
    }

    const sessOpts = {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    };

    if (this.manifest.stream_onnx) {
      onProgress(`Caricamento ONNX streaming (${this.manifest.stream_mb} MB)…`, 55);
      this.streamSession = await this.ort.InferenceSession.create(`${baseUrl}/${this.manifest.stream_onnx}`, sessOpts);
      this.hasStreaming = true;
      this.streamCacheKeys = this.streamSession.inputNames.slice(1);
    }

    if (this.manifest.offline_onnx) {
      onProgress(`Caricamento ONNX offline (${this.manifest.offline_mb} MB)…`, 80);
      this.offlineSession = await this.ort.InferenceSession.create(
        `${baseUrl}/${this.manifest.offline_onnx}`,
        sessOpts
      );
      this.hasOffline = true;
    }

    if (!this.hasStreaming && !this.hasOffline) {
      throw new Error("Nessun modello ONNX trovato in model_manifest.json");
    }

    onProgress("Pronto!", 100);
    return this.getInfo();
  }

  getInfo() {
    const padMode = this.config.mel_pad_mode || (this.hasStreaming ? "constant" : "reflect");
    const chunkSize = this.config.stream_chunk_size ?? 6;
    const rightCtx = this.config.stream_right_context ?? 2;
    const leftChunks = this.config.stream_left_chunks ?? 4;
    const cacheBytes = this.hasStreaming ? this._estimateCacheBytes() : 0;
    return {
      name: this.manifest?.name || "Aria-STT",
      hasStreaming: this.hasStreaming,
      hasOffline: this.hasOffline,
      offlineMb: this.manifest?.offline_mb ?? null,
      streamMb: this.manifest?.stream_mb ?? null,
      lexiconWords: this.lexicon?.count ?? 0,
      lexiconBigrams: this.lexicon?.bigramCount ?? 0,
      lexiconOrder: this.lexicon?.order ?? 0,
      lexiconKb: this.manifest?.lexicon_kb ?? 0,
      padMode,
      chunkMs: chunkSize * 80,
      lookaheadMs: rightCtx * 80,
      latencyMs: (chunkSize + rightCtx) * 80,
      leftChunks,
      cacheKb: Math.round(cacheBytes / 1024),
      threads: this.ort?.env?.wasm?.numThreads ?? 1,
    };
  }

  _estimateCacheBytes() {
    const caches = buildInitialStreamCaches(this.ort, this.config);
    let total = 0;
    for (const t of Object.values(caches)) {
      total += t.data.byteLength;
    }
    return total;
  }

  /**
   * Full-context offline transcription (best accuracy for uploaded files and v1).
   */
  async transcribeOffline(pcm16k, opts = {}) {
    const useLexicon = opts.useLexicon ?? true;
    const audioSec = pcm16k.length / SR;
    if (pcm16k.length < 400) {
      return { text: "", greedyText: "", audioSec, inferMs: 0, decodeMs: 0, rtf: 0 };
    }

    // If only streaming session exists, run chunked streaming over the full audio
    if (!this.hasOffline && this.hasStreaming) {
      return this._transcribeViaStreaming(pcm16k, { useLexicon });
    }

    const padMode = this.config.mel_pad_mode || "reflect";
    const t0 = performance.now();
    const { data: melData, frames: T } = computeOfflineLogMel(pcm16k, this.melMean, this.melStd, padMode);
    const melTensor = new this.ort.Tensor("float32", melData, [1, T, N_MELS]);
    const lenTensor = new this.ort.Tensor("int64", BigInt64Array.from([BigInt(T)]), [1]);

    const outs = await this.offlineSession.run({ mel: melTensor, mel_lengths: lenTensor });
    const t1 = performance.now();

    const logits = outs.logits.data;
    const tOut = Number(outs.lengths.data[0]);
    const V = this.tokens.length;

    const greedyText = greedyDecode(logits, tOut, V, this.tokens);
    let text = greedyText;
    if (useLexicon && this.lexicon) {
      const dec = new CtcBeamDecoder(this.tokens, this.lexicon, {
        beamWidth: opts.beamWidth ?? 28,
        alpha: opts.alpha ?? 0.35,
        beta: opts.beta ?? 1.8,
      });
      text = dec.decode(logits, tOut);
    }
    const t2 = performance.now();
    const totalMs = t2 - t0;
    return {
      text,
      greedyText,
      audioSec,
      inferMs: t1 - t0,
      decodeMs: t2 - t1,
      rtf: audioSec > 0 ? totalMs / 1000 / audioSec : 0,
    };
  }

  /** Runs the O(1) Emformer streaming graph end-to-end on a pre-recorded waveform. */
  async _transcribeViaStreaming(pcm16k, { useLexicon = true }) {
    const t0 = performance.now();
    this.startLive({ useLexicon, mode: "streaming" });
    await this.pushLiveAudio(pcm16k, 0.05);
    const final = await this.stopLive();
    const totalMs = performance.now() - t0;
    const audioSec = pcm16k.length / SR;
    return {
      text: final.text,
      greedyText: final.greedyText,
      audioSec,
      inferMs: totalMs,
      decodeMs: 0,
      rtf: audioSec > 0 ? totalMs / 1000 / audioSec : 0,
    };
  }

  /** Initializes live microphone session (auto-selects O(1) streaming on v2, windowed on v1). */
  startLive(opts = {}) {
    this._useLexicon = opts.useLexicon ?? true;
    const requested = opts.mode || "auto";
    if (requested === "streaming" && this.hasStreaming) {
      this._liveMode = "streaming";
    } else if (requested === "windowed" && this.hasOffline) {
      this._liveMode = "windowed";
    } else {
      this._liveMode = this.hasStreaming ? "streaming" : "windowed";
    }

    if (this._liveMode === "streaming") {
      this._streamMel = new StreamingLogMel(this.melMean, this.melStd);
      this._melRing = new Float32Array(0);
      this._melRingFrames = 0;
      this._streamCaches = buildInitialStreamCaches(this.ort, this.config);
      this._streamDecoder = new CtcBeamDecoder(this.tokens, this._useLexicon ? this.lexicon : null, {
        beamWidth: 24,
        alpha: 0.35,
        beta: 1.8,
      });
      this._streamGreedyPrev = 0;
      this._streamGreedyPieces = [];
    } else {
      this._pcmChunks = [];
      this._pcmSamples = 0;
      this._speechDetected = false;
      this._silenceMs = 0;
      this._lastInferTime = 0;
      this._inferBusy = false;
    }
    return this._liveMode;
  }

  setLiveUseLexicon(enabled) {
    this._useLexicon = enabled;
    if (this._streamDecoder) {
      this._streamDecoder.lexicon = enabled ? this.lexicon : null;
    }
  }

  /**
   * Feeds a live 16 kHz PCM chunk from AudioWorklet.
   * Returns `{ updated, committed, partial, inferMs, rtf, mode }` when new text is ready.
   */
  async pushLiveAudio(pcmChunk, rms = 0.0) {
    if (this._liveMode === "streaming") {
      return this._pushStreamingChunk(pcmChunk);
    }
    return this._pushWindowedChunk(pcmChunk, rms);
  }

  async _pushStreamingChunk(pcmChunk) {
    const melOut = this._streamMel.push(pcmChunk);
    if (melOut.frames > 0) {
      const merged = new Float32Array(this._melRing.length + melOut.data.length);
      merged.set(this._melRing, 0);
      merged.set(melOut.data, this._melRing.length);
      this._melRing = merged;
      this._melRingFrames += melOut.frames;
    }

    const C = this.config.stream_chunk_size ?? 6;
    const R = this.config.stream_right_context ?? 2;
    const stepMel = 8 * C;
    const winMel = 8 * (C + R);
    let ranSteps = 0;
    let totalInferMs = 0;

    while (this._melRingFrames >= winMel) {
      const melSlice = this._melRing.slice(0, winMel * N_MELS);
      this._melRing = this._melRing.slice(stepMel * N_MELS);
      this._melRingFrames -= stepMel;

      const t0 = performance.now();
      await this._runOneStreamStep(melSlice, winMel);
      totalInferMs += performance.now() - t0;
      ranSteps++;
    }

    if (ranSteps === 0) {
      return { updated: false, mode: "streaming" };
    }
    const text = this._useLexicon && this.lexicon
      ? this._streamDecoder.bestText(true)
      : this._streamGreedyPieces.join("").replaceAll("▁", " ").replace(/\s+/g, " ").trim();
    const stepAudioSec = (ranSteps * C * 0.08);
    return {
      updated: true,
      committed: "",
      partial: text,
      inferMs: totalInferMs / ranSteps,
      rtf: stepAudioSec > 0 ? totalInferMs / 1000 / stepAudioSec : 0,
      mode: "streaming",
    };
  }

  async _runOneStreamStep(melSlice, winMel) {
    const inputs = {
      mel_chunk: new this.ort.Tensor("float32", melSlice, [1, winMel, N_MELS]),
    };
    for (const key of this.streamCacheKeys) {
      inputs[key] = this._streamCaches[key];
    }
    const outs = await this.streamSession.run(inputs);
    const outNames = this.streamSession.outputNames;
    const logitsTensor = outs[outNames[0]];
    for (let i = 0; i < this.streamCacheKeys.length; i++) {
      this._streamCaches[this.streamCacheKeys[i]] = outs[outNames[i + 1]];
    }

    const logits = logitsTensor.data;
    const tOut = logitsTensor.dims[1];
    const V = this.tokens.length;

    // Update greedy state
    for (let t = 0; t < tOut; t++) {
      const off = t * V;
      let bestId = 0;
      let bestVal = logits[off];
      for (let v = 1; v < V; v++) {
        if (logits[off + v] > bestVal) {
          bestVal = logits[off + v];
          bestId = v;
        }
      }
      if (bestId !== 0 && bestId !== this._streamGreedyPrev) {
        this._streamGreedyPieces.push(this.tokens[bestId]);
      }
      this._streamGreedyPrev = bestId;
    }

    // Update incremental 1-gram CTC beam decoder
    this._streamDecoder.pushFrames(logits, tOut);
  }

  async _pushWindowedChunk(pcmChunk, rms) {
    const chunkMs = (pcmChunk.length / SR) * 1000;
    const vadThreshold = 0.012;

    if (rms >= vadThreshold) {
      this._speechDetected = true;
      this._silenceMs = 0;
    } else if (this._speechDetected) {
      this._silenceMs += chunkMs;
    }

    // Keep small ~320 ms pre-roll before speech starts so the first consonant isn't clipped
    this._pcmChunks.push(pcmChunk);
    this._pcmSamples += pcmChunk.length;
    if (!this._speechDetected && this._pcmSamples > SR * 0.4) {
      const dropped = this._pcmChunks.shift();
      this._pcmSamples -= dropped.length;
      return { updated: false, mode: "windowed" };
    }

    if (!this._speechDetected) {
      return { updated: false, mode: "windowed" };
    }

    const now = performance.now();
    const shouldEndpoint = this._silenceMs >= 950 || this._pcmSamples >= SR * 14.0;
    const shouldRefresh = now - this._lastInferTime >= 420;

    if ((!shouldEndpoint && !shouldRefresh) || this._inferBusy) {
      return { updated: false, mode: "windowed" };
    }

    this._inferBusy = true;
    this._lastInferTime = now;
    try {
      const pcm = this._concatPcm();
      const res = await this.transcribeOffline(pcm, { useLexicon: this._useLexicon });
      if (shouldEndpoint) {
        this._pcmChunks = [];
        this._pcmSamples = 0;
        this._speechDetected = false;
        this._silenceMs = 0;
        return {
          updated: true,
          committed: res.text,
          partial: "",
          inferMs: res.inferMs,
          decodeMs: res.decodeMs,
          rtf: res.rtf,
          mode: "windowed",
        };
      }
      return {
        updated: true,
        committed: "",
        partial: res.text,
        inferMs: res.inferMs,
        decodeMs: res.decodeMs,
        rtf: res.rtf,
        mode: "windowed",
      };
    } finally {
      this._inferBusy = false;
    }
  }

  _concatPcm() {
    const out = new Float32Array(this._pcmSamples);
    let off = 0;
    for (const c of this._pcmChunks) {
      out.set(c, off);
      off += c.length;
    }
    return out;
  }

  /** Flushes remaining buffered audio and returns the final transcript. */
  async stopLive() {
    if (this._liveMode === "streaming") {
      const tail = this._streamMel.flush();
      if (tail.frames > 0) {
        const merged = new Float32Array(this._melRing.length + tail.data.length);
        merged.set(this._melRing, 0);
        merged.set(tail.data, this._melRing.length);
        this._melRing = merged;
        this._melRingFrames += tail.frames;
      }

      const C = this.config.stream_chunk_size ?? 6;
      const R = this.config.stream_right_context ?? 2;
      const stepMel = 8 * C;
      const winMel = 8 * (C + R);

      if (this._melRingFrames > 0) {
        // Pad with zeros so the final chunk + lookahead is flushed cleanly
        const padFrames = Math.max(winMel, Math.ceil(this._melRingFrames / stepMel) * stepMel + 8 * R);
        const padded = new Float32Array(padFrames * N_MELS);
        padded.set(this._melRing, 0);
        let pos = 0;
        while (pos + winMel <= padFrames && pos < this._melRingFrames) {
          await this._runOneStreamStep(padded.subarray(pos * N_MELS, (pos + winMel) * N_MELS), winMel);
          pos += stepMel;
        }
      }
      const greedyText = this._streamGreedyPieces.join("").replaceAll("▁", " ").replace(/\s+/g, " ").trim();
      const text = this._useLexicon && this.lexicon ? this._streamDecoder.bestText(true) : greedyText;
      return { text, greedyText, mode: "streaming" };
    }

    if (this._speechDetected && this._pcmSamples >= 800) {
      const pcm = this._concatPcm();
      const res = await this.transcribeOffline(pcm, { useLexicon: this._useLexicon });
      this._pcmChunks = [];
      this._pcmSamples = 0;
      this._speechDetected = false;
      return { text: res.text, greedyText: res.greedyText, mode: "windowed" };
    }
    return { text: "", greedyText: "", mode: "windowed" };
  }
}
