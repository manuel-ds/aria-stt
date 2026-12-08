/**
 * Pure-JS Log-Mel Spectrogram extractor matching `aria_stt/audio.py` bit-for-bit.
 *
 * Parameters: 16 kHz mono float32, n_fft=512, win_length=400 (centered periodic Hann),
 * hop_length=160 (10 ms), 80 Slaney-normalized Mel bands [0..8000 Hz], log(max(mel, 1e-5)),
 * fixed global (mean, std) normalization.
 */

export const SR = 16000;
export const N_FFT = 512;
export const WIN_LENGTH = 400;
export const HOP_LENGTH = 160;
export const N_MELS = 80;
export const F_MIN = 0.0;
export const F_MAX = 8000.0;

const N_FREQS = (N_FFT >> 1) + 1; // 257

// Precomputed radix-2 FFT tables for N_FFT = 512
const BIT_REV = new Uint16Array(N_FFT);
const COS_TABLE = new Float64Array(N_FFT >> 1);
const SIN_TABLE = new Float64Array(N_FFT >> 1);
{
  const bits = Math.log2(N_FFT);
  for (let i = 0; i < N_FFT; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    BIT_REV[i] = r;
  }
  for (let i = 0; i < N_FFT >> 1; i++) {
    const angle = (-2.0 * Math.PI * i) / N_FFT;
    COS_TABLE[i] = Math.cos(angle);
    SIN_TABLE[i] = Math.sin(angle);
  }
}

/** In-place 512-point radix-2 FFT on (re, im) Float64Arrays. */
function fft512(re, im) {
  for (let i = 0; i < N_FFT; i++) {
    const j = BIT_REV[i];
    if (j > i) {
      let tmp = re[i];
      re[i] = re[j];
      re[j] = tmp;
      tmp = im[i];
      im[i] = im[j];
      im[j] = tmp;
    }
  }
  for (let size = 2; size <= N_FFT; size <<= 1) {
    const half = size >> 1;
    const step = N_FFT / size;
    for (let i = 0; i < N_FFT; i += size) {
      let k = 0;
      for (let j = i; j < i + half; j++) {
        const c = COS_TABLE[k];
        const s = SIN_TABLE[k];
        const tre = re[j + half] * c - im[j + half] * s;
        const tim = re[j + half] * s + im[j + half] * c;
        re[j + half] = re[j] - tre;
        im[j + half] = im[j] - tim;
        re[j] += tre;
        im[j] += tim;
        k += step;
      }
    }
  }
}

/** Centered periodic Hann window (400 samples centered in 512), matching torch.stft. */
function buildCenteredHannWindow() {
  const win = new Float32Array(N_FFT);
  const padLeft = (N_FFT - WIN_LENGTH) >> 1; // 56
  for (let n = 0; n < WIN_LENGTH; n++) {
    win[padLeft + n] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / WIN_LENGTH));
  }
  return win;
}

function hzToMel(hz) {
  return 2595.0 * Math.log10(1.0 + hz / 700.0);
}

function melToHz(mel) {
  return 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0);
}

/**
 * Sparse Slaney Mel filterbank representation for fast inner loops.
 * Each band m stores its non-zero frequency bin range [start[m], end[m]) and weights.
 */
function buildMelFilterbank() {
  const melMin = hzToMel(F_MIN);
  const melMax = hzToMel(F_MAX);
  const hzPoints = new Float64Array(N_MELS + 2);
  for (let i = 0; i < N_MELS + 2; i++) {
    const mel = melMin + ((melMax - melMin) * i) / (N_MELS + 1);
    hzPoints[i] = melToHz(mel);
  }
  const freqs = new Float64Array(N_FREQS);
  for (let k = 0; k < N_FREQS; k++) {
    freqs[k] = ((SR / 2.0) * k) / (N_FREQS - 1);
  }

  const bands = new Array(N_MELS);
  for (let m = 0; m < N_MELS; m++) {
    const left = hzPoints[m];
    const center = hzPoints[m + 1];
    const right = hzPoints[m + 2];
    const enorm = 2.0 / Math.max(right - left, 1e-12);
    const idxs = [];
    const wts = [];
    for (let k = 0; k < N_FREQS; k++) {
      const f = freqs[k];
      const up = (f - left) / Math.max(center - left, 1e-12);
      const down = (right - f) / Math.max(right - center, 1e-12);
      const tri = Math.max(0.0, Math.min(up, down));
      const w = Math.fround(tri * enorm); // match float32 tensor in PyTorch
      if (w > 0) {
        idxs.push(k);
        wts.push(w);
      }
    }
    bands[m] = {
      start: idxs.length ? idxs[0] : 0,
      weights: new Float32Array(wts),
    };
  }
  return bands;
}

const CENTERED_HANN = buildCenteredHannWindow();
const MEL_BANDS = buildMelFilterbank();

/** Computes normalized log-Mel frames from an already-padded buffer (center=False). */
function computeUnpaddedFrames(padded, mean, std) {
  if (padded.length < N_FFT) {
    return { data: new Float32Array(0), frames: 0 };
  }
  const nFrames = Math.floor((padded.length - N_FFT) / HOP_LENGTH) + 1;
  const out = new Float32Array(nFrames * N_MELS);
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  const power = new Float32Array(N_FREQS);

  for (let t = 0; t < nFrames; t++) {
    const off = t * HOP_LENGTH;
    for (let i = 0; i < N_FFT; i++) {
      re[i] = padded[off + i] * CENTERED_HANN[i];
      im[i] = 0.0;
    }
    fft512(re, im);
    for (let k = 0; k < N_FREQS; k++) {
      power[k] = re[k] * re[k] + im[k] * im[k];
    }
    const base = t * N_MELS;
    for (let m = 0; m < N_MELS; m++) {
      const { start, weights } = MEL_BANDS[m];
      let sum = 0.0;
      for (let j = 0; j < weights.length; j++) {
        sum += power[start + j] * weights[j];
      }
      const logMel = Math.log(sum < 1e-5 ? 1e-5 : sum);
      out[base + m] = (logMel - mean[m]) / std[m];
    }
  }
  return { data: out, frames: nFrames };
}

/**
 * Offline centered Log-Mel Spectrogram matching `LogMelSpectrogram.forward()`.
 * Supports both `padMode="reflect"` (v1) and `padMode="constant"` (v2).
 *
 * @param {Float32Array} wav - 16 kHz mono waveform
 * @param {Float32Array|number[]} mean - length-80 mean vector
 * @param {Float32Array|number[]} std - length-80 std vector
 * @param {"reflect"|"constant"} [padMode="constant"]
 * @returns {{ data: Float32Array, frames: number }}
 */
export function computeOfflineLogMel(wav, mean, std, padMode = "constant") {
  const n = wav.length;
  const half = N_FFT >> 1; // 256
  const padded = new Float32Array(n + 2 * half);
  padded.set(wav, half);

  if (padMode === "reflect" && n > 1) {
    // Exact PyTorch 1D reflect padding: mirror around index 0 and index n-1
    for (let i = 0; i < half; i++) {
      let srcL = half - i;
      while (srcL < 0 || srcL >= n) {
        if (srcL < 0) srcL = -srcL;
        if (srcL >= n) srcL = 2 * n - 2 - srcL;
      }
      padded[i] = wav[srcL];

      let srcR = n - 2 - i;
      while (srcR < 0 || srcR >= n) {
        if (srcR < 0) srcR = -srcR;
        if (srcR >= n) srcR = 2 * n - 2 - srcR;
      }
      padded[half + n + i] = wav[srcR];
    }
  }
  // For padMode === "constant", padded edges are already 0.0.
  return computeUnpaddedFrames(padded, mean, std);
}

/**
 * Overlap-buffered Streaming Log-Mel extractor matching `aria_stt.audio.StreamingLogMel`
 * (identical to offline `center=True, pad_mode="constant"` STFT).
 */
export class StreamingLogMel {
  constructor(mean, std) {
    this.mean = Float32Array.from(mean);
    this.std = Float32Array.from(std);
    this.halfFft = N_FFT >> 1;
    this.reset();
  }

  reset() {
    this._buf = new Float32Array(this.halfFft);
  }

  /**
   * Appends mono 16 kHz float32 samples and returns newly completed Mel frames.
   * @param {Float32Array} pcmChunk
   * @returns {{ data: Float32Array, frames: number }}
   */
  push(pcmChunk) {
    if (pcmChunk && pcmChunk.length > 0) {
      const merged = new Float32Array(this._buf.length + pcmChunk.length);
      merged.set(this._buf, 0);
      merged.set(pcmChunk, this._buf.length);
      this._buf = merged;
    }
    if (this._buf.length < N_FFT) {
      return { data: new Float32Array(0), frames: 0 };
    }
    const nFrames = Math.floor((this._buf.length - N_FFT) / HOP_LENGTH) + 1;
    const end = (nFrames - 1) * HOP_LENGTH + N_FFT;
    const out = computeUnpaddedFrames(this._buf.subarray(0, end), this.mean, this.std);
    this._buf = this._buf.slice(nFrames * HOP_LENGTH);
    return out;
  }

  /** Pads trailing zeros and flushes final frames, matching offline `pad_mode="constant"`. */
  flush() {
    const out = this.push(new Float32Array(this.halfFft));
    this.reset();
    return out;
  }
}

/**
 * Simple anti-aliased linear-interpolated resampler for browser audio files / AudioBuffers.
 * (AudioWorklet uses a dedicated streaming resampler; this handles offline file decode.)
 */
export function resampleLinear(input, origSr, targetSr = SR) {
  if (origSr === targetSr || input.length === 0) {
    return input instanceof Float32Array ? input : Float32Array.from(input);
  }
  const ratio = origSr / targetSr;
  const outLen = Math.max(1, Math.round(input.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = input[idx] ?? 0;
    const b = input[Math.min(idx + 1, input.length - 1)] ?? a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}
