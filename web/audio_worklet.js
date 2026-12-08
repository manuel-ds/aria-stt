/**
 * Low-latency AudioWorkletProcessor that downsamples browser microphone audio
 * (typically 48 kHz or 44.1 kHz) to mono 16 kHz float32 PCM chunks (~80 ms each)
 * and computes RMS level for live waveform/VAD display.
 */

const TARGET_SR = 16000;
const CHUNK_SAMPLES = 1280; // 80 ms at 16 kHz

class AriaMicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._ratio = sampleRate / TARGET_SR;
    this._phase = 0.0;
    this._prevSample = 0.0;
    this._outBuf = new Float32Array(CHUNK_SAMPLES);
    this._outPos = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input.length || !input[0].length) {
      return true;
    }

    // Mix to mono if multi-channel
    const ch0 = input[0];
    const nIn = ch0.length;
    const nCh = input.length;

    let pos = this._phase;
    while (pos < nIn) {
      const idx = Math.floor(pos);
      const frac = pos - idx;

      let s0;
      if (idx === 0 && pos < 1.0 && this._phase > 0.0) {
        s0 = this._prevSample;
      } else {
        s0 = ch0[idx];
        if (nCh > 1) {
          for (let c = 1; c < nCh; c++) s0 += input[c][idx];
          s0 /= nCh;
        }
      }

      const idx1 = Math.min(idx + 1, nIn - 1);
      let s1 = ch0[idx1];
      if (nCh > 1) {
        for (let c = 1; c < nCh; c++) s1 += input[c][idx1];
        s1 /= nCh;
      }

      this._outBuf[this._outPos++] = s0 + (s1 - s0) * frac;
      if (this._outPos >= CHUNK_SAMPLES) {
        let sumSq = 0.0;
        for (let i = 0; i < CHUNK_SAMPLES; i++) {
          const v = this._outBuf[i];
          sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / CHUNK_SAMPLES);
        const payload = this._outBuf.slice();
        this.port.postMessage({ pcm: payload, rms }, [payload.buffer]);
        this._outPos = 0;
      }
      pos += this._ratio;
    }

    let last = ch0[nIn - 1];
    if (nCh > 1) {
      for (let c = 1; c < nCh; c++) last += input[c][nIn - 1];
      last /= nCh;
    }
    this._prevSample = last;
    this._phase = pos - nIn;
    return true;
  }
}

registerProcessor("aria-mic-processor", AriaMicProcessor);
