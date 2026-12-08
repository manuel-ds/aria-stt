/**
 * Dictation, sentence by sentence (the browser twin of `LiveRecognizer` in src/aria_stt/engine.py):
 * a voice detector with an adaptive room-noise floor, 320 ms of audio kept from before the voice starts,
 * and a sentence that closes after 0.85 s of silence (or 20 s of speech). Each sentence gets a fresh
 * streaming session, so memory stays small however long you talk.
 */

import { SR } from "./mel.js";

/** Energy voice detector with hysteresis; same thresholds as `AdaptiveVAD` in src/aria_stt/dsp.py. */
export class VoiceDetector {
  constructor({ minRms = 0.006, triggerSnr = 2.8, holdSnr = 2.0, noiseEma = 0.06 } = {}) {
    Object.assign(this, { minRms, triggerSnr, holdSnr, noiseEma });
    this.floor = null;
    this.active = false;
  }

  /** `rms` of an 80 ms chunk → is it speech? */
  update(rms) {
    if (this.floor === null) this.floor = Math.min(0.02, Math.max(0.0005, rms));
    const trigger = Math.max(this.minRms, this.floor * this.triggerSnr);
    const hold = Math.max(this.minRms * 0.65, this.floor * this.holdSnr);
    const speech = rms >= (this.active ? hold : trigger);
    this.active = speech;
    if (!speech) {
      const rate = rms < this.floor ? 0.15 : this.noiseEma;
      this.floor = Math.min(0.04, Math.max(0.0005, (1 - rate) * this.floor + rate * rms));
    }
    return speech;
  }
}

export function rmsOf(pcm) {
  let s = 0;
  for (let i = 0; i < pcm.length; i++) s += pcm[i] * pcm[i];
  return Math.sqrt(s / Math.max(1, pcm.length));
}

function concat(chunks) {
  const n = chunks.reduce((a, c) => a + c.length, 0);
  const out = new Float32Array(n);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

export class LiveDictation {
  /**
   * @param {{createStream: Function}} engine
   * @param {{lexicon?: boolean, pauseSec?: number, maxSec?: number, preRollSec?: number}} opts
   */
  constructor(engine, { lexicon = true, pauseSec = 0.85, maxSec = 20, preRollSec = 0.32 } = {}) {
    this.engine = engine;
    this.lexicon = lexicon;
    this.pauseSec = pauseSec;
    this.maxSec = maxSec;
    this.preRoll = Math.round(SR * preRollSec);
    this.vad = new VoiceDetector();
    this.stream = null;
    this.pre = [];
    this.preN = 0;
    this.utt = [];
    this.uttSec = 0;
    this.silence = 0;
    this.partial = "";
    this.chain = Promise.resolve();
  }

  get speaking() {
    return this.stream !== null;
  }

  /** One chunk of 16 kHz audio (any length; the microphone sends 80 ms). Calls are serialized. */
  feed(pcm, rms = rmsOf(pcm)) {
    const run = this.chain.then(() => this._feed(pcm, rms));
    this.chain = run.catch(() => {});
    return run;
  }

  async _feed(pcm, rms) {
    const speech = this.vad.update(rms);
    const sec = pcm.length / SR;
    if (!this.stream) {
      if (!speech) {
        this.pre.push(pcm);
        this.preN += pcm.length;
        while (this.preN - this.pre[0].length >= this.preRoll && this.pre.length > 1) this.preN -= this.pre.shift().length;
        return { level: rms, speaking: false, partial: "" };
      }
      this.stream = this.engine.createStream({ lexicon: this.lexicon });
      this.utt = this.pre;
      this.uttSec = this.preN / SR;
      this.pre = [];
      this.preN = 0;
      this.silence = 0;
      this.partial = "";
      if (this.utt.length) await this._push(concat(this.utt));
    } else {
      this.silence = speech ? 0 : this.silence + sec;
    }
    this.utt.push(pcm);
    this.uttSec += sec;
    await this._push(pcm);
    if (this.silence >= this.pauseSec || this.uttSec >= this.maxSec) return { level: rms, ...(await this._close()) };
    return { level: rms, speaking: true, partial: this.partial };
  }

  async _push(pcm) {
    const r = await this.stream.push(pcm);
    if (r.partial !== null) this.partial = r.partial;
  }

  async _close() {
    const fin = await this.stream.finish();
    const out = { speaking: false, partial: "", committed: fin.text, greedy: fin.greedyText, pcm: concat(this.utt) };
    this.stream = null;
    this.utt = [];
    this.uttSec = 0;
    this.partial = "";
    return out;
  }

  /** Closes the open sentence, if any (on stop). */
  finish() {
    const run = this.chain.then(async () => (this.stream ? this._close() : { speaking: false, partial: "" }));
    this.chain = run.catch(() => {});
    return run;
  }
}
