// "Il viaggio di una frase", backwards: the twin of Aria's story. A sticky stage shows one recording
// (an example, or the last thing you said) going through Aria-stt, one chapter at a time; each scene
// advances with the scroll (progress 0 → 1 inside its chapter) and, while the audio plays, follows it.
//
//   wave     the sound: 16,000 numbers a second, and a 20 ms close-up
//   mel      the spectrogram: 80 bands every 10 ms
//   phon     the first draft, in sounds (IPA), every 40 ms
//   pieces   the word pieces every 80 ms: mostly "nothing yet", then merged into words
//   words    the language model picks the words (DOM)
//   live     live: 480 ms at a time, a 160 ms peek, 4 chunks of memory

import { t as L, num } from "./i18n.js";

const SR = 16000;
const CHUNK = 0.48;
const PEEK = 0.16;
const MEMORY = 4;
const ease = (x) => 1 - Math.pow(1 - Math.min(1, Math.max(0, x)), 3);
const clamp01 = (x) => Math.min(1, Math.max(0, x));
const SERIF = "'Instrument Serif', Georgia, serif";
const SANS = "'Plus Jakarta Sans', ui-sans-serif, sans-serif";
const MONO = "'JetBrains Mono', ui-monospace, monospace";

function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function rgbOf(color, fallback) {
  const m = /^#([0-9a-f]{6})$/i.exec(color || "");
  if (!m) return fallback;
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** "avrei bisogno, di…" → ["avrei", "bisogno", "di"]: lower case, no punctuation, apostrophes kept. */
export function wordsOf(text) {
  return (text || "")
    .toLowerCase()
    .replace(/[’`]/g, "'")
    .replace(/[^\p{L}\p{N}' ]+/gu, " ")
    .split(/\s+/)
    .filter(Boolean);
}

/**
 * Word alignment (Levenshtein). Returns, for `hyp`, which words are wrong and, for `ref`, which were
 * missed or misheard, plus the error count (substitutions + deletions + insertions).
 */
export function alignWords(ref, hyp) {
  const n = ref.length, m = hyp.length;
  const D = Array.from({ length: n + 1 }, (_, i) => new Int32Array(m + 1).fill(0).map((_, j) => (i === 0 ? j : j === 0 ? i : 0)));
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      D[i][j] = Math.min(D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1), D[i - 1][j] + 1, D[i][j - 1] + 1);
    }
  }
  const refBad = new Array(n).fill(false), hypBad = new Array(m).fill(false);
  let i = n, j = m;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && D[i][j] === D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1)) {
      if (ref[i - 1] !== hyp[j - 1]) { refBad[i - 1] = true; hypBad[j - 1] = true; }
      i--; j--;
    } else if (i > 0 && D[i][j] === D[i - 1][j] + 1) {
      refBad[i - 1] = true; i--;
    } else {
      hypBad[j - 1] = true; j--;
    }
  }
  return { errors: D[n][m], refBad, hypBad };
}

export class Story {
  constructor(root, { onListen, reducedMotion = false } = {}) {
    this.root = root;
    this.stage = root.querySelector(".stage");
    this.canvas = root.querySelector("#stage-canvas");
    this.ctx = this.canvas.getContext("2d");
    this.dom = root.querySelector("#stage-dom");
    this.label = root.querySelector("#stage-step");
    this.chapters = [...root.querySelectorAll(".chapter")];
    this.onListen = onListen;
    this.reduced = reducedMotion;
    this.scene = this.chapters[0]?.dataset.scene || "wave";
    this.active = null;
    this.progress = 0;
    this.shown = 0;
    this.sceneStart = performance.now();
    this.time = { cur: 0, dur: 0, playing: false };
    this.data = null;
    this.info = { cacheKb: 679, latencyMs: 640, lexiconWords: 180000 };
    this.visible = false;
    this.running = false;
    this.theme();

    root.querySelector("#stage-play")?.addEventListener("click", () => this.onListen?.());
    window.addEventListener("resize", () => { this.resize(); this.kick(); });
    window.addEventListener("scroll", () => this.onScroll(), { passive: true });
    new IntersectionObserver(([e]) => { this.visible = e.isIntersecting; if (this.visible) this.kick(); }).observe(this.stage);
    this.resize();
    this.onScroll();
    this.relabel();
  }

  theme() {
    this.dark = document.documentElement.dataset.theme === "dark";
    this.ink = css("--ink") || "#1c1b19";
    this.ink2 = css("--ink-2") || "#4a4740";
    this.ink3 = css("--ink-3") || "#78746b";
    this.line = css("--line") || "rgba(28,27,25,.12)";
    this.accent = css("--accent") || "#1d3a5f";
    this.rgbAccent = rgbOf(this.accent, [29, 58, 95]);
    this.rgbInk = rgbOf(this.ink, [28, 27, 25]);
    this.rgbPaper = rgbOf(css("--surface"), [255, 253, 249]);
    this.heat = null; // the spectrogram's picture, in the new colours
    this.renderDom();
    this.kick();
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const r = this.canvas.getBoundingClientRect();
    this.phone = window.innerWidth <= 700;
    this.w = Math.max(200, r.width);
    this.h = Math.max(160, r.height);
    this.canvas.width = Math.round(this.w * dpr);
    this.canvas.height = Math.round(this.h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.peaks = null;
    this.heat = null;
    if (this.data) Object.assign(this.data, viewOf(this.data, this.phone));
    this.fitDom();
  }

  // which chapter is in front, and how far through it we are
  onScroll() {
    const phone = window.innerWidth <= 700;
    const vh = window.innerHeight;
    const line = phone ? this.stage.getBoundingClientRect().bottom + vh * 0.06 : vh * (window.innerWidth <= 900 ? 0.8 : 0.55);
    let active = null, p = 0;
    for (const ch of this.chapters) {
      const r = ch.getBoundingClientRect();
      if (r.top <= line && r.bottom > line) {
        active = ch;
        p = clamp01((line - r.top) / Math.max(1, r.height * (phone ? 0.5 : 0.75)));
      }
      ch.classList.toggle("active", ch === active);
    }
    if (!active && phone) {
      const read = this.chapters.filter((ch) => ch.getBoundingClientRect().top <= line).pop();
      if (read) { active = read; p = 1; } else active = this.chapters[0];
    }
    if (!active) return;
    if (phone && active === this.chapters[0]) p = Math.max(p, 0.05);
    if (phone) this.stage.style.setProperty("--story-p", ((this.chapters.indexOf(active) + p) / this.chapters.length).toFixed(3));
    const scene = active.dataset.scene;
    if (scene !== this.scene || this.active !== active) {
      this.scene = scene;
      this.active = active;
      this.sceneStart = performance.now();
      this.shown = 0;
      this.stage.dataset.scene = scene;
      this.relabel();
    }
    this.progress = p;
    this.kick();
  }

  // the stage's caption: the chapter's number and title, in the page's language
  relabel() {
    const ch = this.active || this.chapters[0];
    if (!ch) return;
    const h3 = ch.querySelector("h3");
    const title = h3.querySelector(`[data-l="${document.documentElement.dataset.lang || "it"}"]`) || h3;
    this.label.textContent = `${ch.querySelector(".ch-num").textContent} · ${title.textContent}`;
    this.renderDom();
    this.kick();
  }

  setInfo(info) {
    this.info = { ...this.info, ...info };
    this.renderDom();
  }

  /** One recording, analysed: `r` from engine.analyze(), `pcm` at 16 kHz, `ref` the words really said (if known). */
  setResult(r, pcm, { ref = null, title = null } = {}) {
    this.data = prepare(r, pcm, ref, title, this.phone, this.info);
    this.peaks = null;
    this.heat = null;
    this.renderDom();
    this.kick();
  }

  /** The live text after each chunk: [{ sec: audio heard so far, text }]. */
  setLive(steps) {
    if (this.data) this.data.live = steps;
    this.kick();
  }

  setTime(cur, dur, playing) {
    this.time = { cur, dur, playing };
    this.kick();
  }

  kick() {
    if (this.running || !this.visible) return;
    this.running = true;
    const loop = () => {
      const target = this.reduced ? 1 : this.progress;
      this.shown += (target - this.shown) * (this.reduced ? 1 : 0.12);
      const age = (performance.now() - this.sceneStart) / 1000;
      this.draw();
      const looping = this.scene === "live" && this.data && !this.reduced; // the live scene plays by itself
      const moving = Math.abs(target - this.shown) > 0.002 || age < 1.2 || this.time.playing || looping;
      if (this.visible && moving) requestAnimationFrame(loop);
      else this.running = false;
    };
    requestAnimationFrame(loop);
  }

  // --- the DOM scene (choosing the words) -------------------------------------------------------

  renderDom() {
    const d = this.data;
    this.dom.innerHTML = "";
    if (!d) {
      this.dom.append(el("p", "stage-wait", L("Un attimo: Aria-stt sta ascoltando un esempio…", "One moment: Aria-stt is listening to an example…")));
      return;
    }
    if (this.scene !== "words") return;
    const greedy = wordsOf(d.greedy), final = wordsOf(d.text);
    const g = alignWords(final, greedy);
    const tag = (txt) => el("span", "read-tag", txt);
    const line = (cls, words, bad, badCls) => {
      const p = el("p", cls);
      if (!words.length) p.append(el("span", "muted", "—"));
      words.forEach((w, i) => { p.append(el("span", bad[i] ? badCls : "", w), " "); });
      return p;
    };
    const nWords = num(this.info.lexiconWords || 180000);
    this.dom.append(
      tag(L("Greedy, senza language model", "Greedy, no language model")),
      line("read-l2 words-greedy", greedy, g.hypBad, "chg-old"),
      tag(L(`Beam search + 2-gram (${nWords} parole)`, `Beam search + 2-gram (${nWords} words)`)),
      line("read-l1 words-final", final, g.refBad, "chg"),
    );
    if (d.ref) {
      const ref = wordsOf(d.ref);
      const a = alignWords(ref, final), b = alignWords(ref, greedy);
      this.dom.append(tag(L("Riferimento", "Reference")), line("read-l2 words-ref", ref, a.refBad, "miss"));
      // two halves that wrap as a whole on narrow screens
      const score = el("p", "read-score mono");
      score.append(
        el("span", "", L(`parole sbagliate: ${b.errors} → ${a.errors} su ${ref.length}`, `wrong words: ${b.errors} → ${a.errors} of ${ref.length}`)),
        " · ",
        el("span", "", `WER ${num((100 * b.errors) / ref.length, 1)}% → ${num((100 * a.errors) / ref.length, 1)}%`),
      );
      this.dom.append(score);
    }
    this.fitDom();
  }

  // On short stages (a phone) the three readings may not fit: shrink the type until they do,
  // so the last line never slides under the stage's caption bar.
  fitDom() {
    const dom = this.dom;
    dom.style.setProperty("--fit", "1");
    const first = dom.firstElementChild, last = dom.lastElementChild;
    if (this.scene !== "words" || !first || !dom.clientHeight) return;
    const st = getComputedStyle(dom);
    const room = dom.clientHeight - parseFloat(st.paddingTop) - parseFloat(st.paddingBottom);
    const used = () => last.offsetTop + last.offsetHeight - first.offsetTop;
    for (let f = 0.98; f >= 0.64 && used() > room; f -= 0.02) dom.style.setProperty("--fit", f.toFixed(2));
  }

  // --- drawing -------------------------------------------------------------------------------------

  draw() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.w, this.h);
    const d = this.data;
    const p = ease(this.shown);
    if (!d) return;
    if (this.scene === "wave") this.drawWave(d, p);
    else if (this.scene === "mel") this.drawMel(d, p);
    else if (this.scene === "phon") this.drawPhon(d, p);
    else if (this.scene === "pieces") this.drawPieces(d, p);
    else if (this.scene === "words") this.drawWords(p);
    else if (this.scene === "live") this.drawLive(d, p);
  }

  frame() {
    const pad = this.phone ? 16 : 30;
    const bottom = this.h - (this.phone ? 52 : 50);
    return { x0: pad, x1: this.w - pad, top: this.phone ? 22 : 34, bottom };
  }

  caption(text, x, y, { align = "left", color = this.ink3, font = `12px ${MONO}` } = {}) {
    const ctx = this.ctx;
    ctx.fillStyle = color;
    ctx.font = font;
    ctx.textAlign = align;
    ctx.textBaseline = "alphabetic";
    ctx.fillText(text, x, y);
  }

  // x of an instant (seconds from the start of the recording) on the view
  sx(d, sec, x0, x1) {
    return x0 + ((x1 - x0) * (sec - d.t0)) / d.viewSec;
  }

  axisTime(d, x0, x1, y) {
    const ctx = this.ctx;
    ctx.fillStyle = this.ink3;
    ctx.font = `11px ${MONO}`;
    ctx.textBaseline = "alphabetic";
    const step = d.viewSec > 8 ? 2 : d.viewSec > 3 ? 1 : 0.5;
    for (let s = Math.ceil(d.t0 / step - 1e-6) * step; s <= d.t0 + d.viewSec + 1e-6; s += step) {
      const x = this.sx(d, s, x0, x1);
      ctx.textAlign = x < x0 + 20 ? "left" : x > x1 - 20 ? "right" : "center";
      ctx.fillText(`${num(s, step < 1 ? 1 : 0)} s`, x, y);
    }
    if (d.t0 > 0.05 || d.t0 + d.viewSec < d.sec - 0.05) {
      ctx.textAlign = "right";
      ctx.fillText(L(`da ${num(d.t0, 1)} a ${num(d.t0 + d.viewSec, 1)} s, su ${num(d.sec, 1)}`, `from ${num(d.t0, 1)} to ${num(d.t0 + d.viewSec, 1)} s, of ${num(d.sec, 1)}`), x1, y + 16);
    }
  }

  playhead(d, x0, x1, y0, y1) {
    const { cur, dur, playing } = this.time;
    if (!dur || (!playing && cur <= 0) || cur < d.t0 || cur > d.t0 + d.viewSec) return null;
    const x = this.sx(d, cur, x0, x1);
    const ctx = this.ctx;
    ctx.strokeStyle = this.accent;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(x, y0);
    ctx.lineTo(x, y1);
    ctx.stroke();
    return x;
  }

  // min/max of the samples under each pixel column (the waveform), cached per width
  columnPeaks(d, cols) {
    if (this.peaks && this.peaks.cols === cols && this.peaks.d === d && this.peaks.t0 === d.t0) return this.peaks;
    const i0 = Math.round(d.t0 * SR), n = Math.min(d.pcm.length - i0, Math.round(d.viewSec * SR));
    const lo = new Float32Array(cols), hi = new Float32Array(cols);
    for (let c = 0; c < cols; c++) {
      const a = i0 + Math.floor((c * n) / cols), b = Math.max(a + 1, i0 + Math.floor(((c + 1) * n) / cols));
      let mn = 0, mx = 0;
      for (let i = a; i < b; i++) { const v = d.pcm[i]; if (v < mn) mn = v; if (v > mx) mx = v; }
      lo[c] = mn; hi[c] = mx;
    }
    // the scale: the 99th percentile of the columns, so that one click does not flatten the voice
    const tops = Array.from(hi, (v, c) => Math.max(v, -lo[c])).sort((u, v) => u - v);
    const peak = Math.max(1e-4, tops[Math.floor(tops.length * 0.99)] || 0);
    this.peaks = { cols, d, t0: d.t0, lo, hi, peak };
    return this.peaks;
  }

  drawWaveform(d, x0, x1, yMid, amp, sweepX, alpha = 0.9) {
    const ctx = this.ctx;
    const cols = Math.max(1, Math.round(x1 - x0));
    const pk = this.columnPeaks(d, cols);
    const g = 0.95 / pk.peak;
    ctx.strokeStyle = this.ink;
    ctx.globalAlpha = alpha;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let c = 0; c < cols; c++) {
      const x = x0 + c + 0.5;
      if (x > sweepX) break;
      ctx.moveTo(x, yMid - Math.max(0.5, Math.min(1, pk.hi[c] * g) * amp));
      ctx.lineTo(x, yMid - Math.min(-0.5, Math.max(-1, pk.lo[c] * g) * amp));
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
  }

  // 01 · the sound: the waveform, and 20 ms of it up close
  drawWave(d, p) {
    const ctx = this.ctx, { x0, x1, top, bottom } = this.frame();
    const sweep = x0 + (x1 - x0) * clamp01(p * 1.6);
    const zoomOn = clamp01((p - 0.5) / 0.3);
    const waveH = (bottom - top) * (this.phone ? 0.42 : 0.46);
    const yMid = top + 26 + waveH / 2, amp = waveH / 2 - 4;
    const total = Math.round(d.sec * SR);
    this.caption(L(`${num(total)} campioni · 16 kHz`, `${num(total)} samples · 16 kHz`), x0, top + 4);
    this.drawWaveform(d, x0, x1, yMid, amp, sweep);
    this.axisTime(d, x0, x1, yMid + amp + 22);
    this.playhead(d, x0, x1, yMid - amp, yMid + amp);
    if (zoomOn <= 0) return;

    // the close-up: 20 ms around the loudest moment, one dot per number
    const zs = d.zoomStart, zn = Math.round(0.02 * SR);
    const zx = this.sx(d, zs / SR, x0, x1), zw = Math.max(3, ((x1 - x0) * 0.02) / d.viewSec);
    const iy0 = yMid + amp + 46, iy1 = bottom - 6;
    if (iy1 - iy0 < 50) return;
    ctx.globalAlpha = zoomOn;
    ctx.fillStyle = `rgba(${this.rgbAccent.join(",")}, 0.14)`;
    ctx.fillRect(zx - 1, yMid - amp, zw + 2, 2 * amp);
    ctx.strokeStyle = this.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(zx, yMid + amp); ctx.lineTo(x0, iy0);
    ctx.moveTo(zx + zw, yMid + amp); ctx.lineTo(x1, iy0);
    ctx.stroke();
    ctx.strokeStyle = this.line;
    ctx.strokeRect(x0 + 0.5, iy0 + 0.5, x1 - x0 - 1, iy1 - iy0 - 1);
    let mx = 1e-4;
    for (let i = 0; i < zn; i++) mx = Math.max(mx, Math.abs(d.pcm[zs + i] || 0));
    const cy = (iy0 + iy1) / 2, ca = (iy1 - iy0) / 2 - 14;
    const shownN = Math.round(zn * clamp01((p - 0.5) / 0.45));
    ctx.strokeStyle = `rgba(${this.rgbAccent.join(",")}, 0.5)`;
    ctx.beginPath();
    for (let i = 0; i < shownN; i++) {
      const x = x0 + 10 + ((x1 - x0 - 20) * i) / (zn - 1), y = cy - ((d.pcm[zs + i] || 0) / mx) * ca;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.fillStyle = this.ink;
    const r = this.phone ? 1.1 : 1.6;
    for (let i = 0; i < shownN; i++) {
      const x = x0 + 10 + ((x1 - x0 - 20) * i) / (zn - 1), y = cy - ((d.pcm[zs + i] || 0) / mx) * ca;
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
    }
    ctx.globalAlpha = zoomOn;
    ctx.fillStyle = this.dark ? "rgba(28,28,26,.85)" : "rgba(255,253,249,.85)";
    const lbl = L(`20 ms = ${zn} campioni`, `20 ms = ${zn} samples`);
    ctx.font = `600 12px ${SANS}`;
    ctx.fillRect(x0 + 6, iy0 + 6, ctx.measureText(lbl).width + 12, 20);
    this.caption(lbl, x0 + 12, iy0 + 20, { color: this.ink, font: `600 12px ${SANS}` });
    ctx.globalAlpha = 1;
  }

  // the spectrogram as a picture, one pixel per 10 ms × band, in the page's colours
  heatmap(d) {
    if (this.heat && this.heat.d === d && this.heat.t0 === d.t0) return this.heat.canvas;
    const f0 = Math.round(d.t0 * 100), T = Math.max(1, Math.min(d.melT - f0, Math.round(d.viewSec * 100) + 1)), B = 80;
    const c = document.createElement("canvas");
    c.width = T;
    c.height = B;
    const g = c.getContext("2d"), img = g.createImageData(T, B);
    const [lo, hi] = d.melRange;
    const P = this.rgbPaper, A = this.rgbAccent, K = this.rgbInk;
    for (let t = 0; t < T; t++) {
      for (let b = 0; b < B; b++) {
        let v = clamp01((d.mel[(f0 + t) * B + b] - lo) / (hi - lo));
        v = Math.pow(v, 1.6);
        const [u, from, to] = v < 0.6 ? [v / 0.6, P, A] : [(v - 0.6) / 0.4, A, K];
        const o = ((B - 1 - b) * T + t) * 4;
        img.data[o] = from[0] + (to[0] - from[0]) * u;
        img.data[o + 1] = from[1] + (to[1] - from[1]) * u;
        img.data[o + 2] = from[2] + (to[2] - from[2]) * u;
        img.data[o + 3] = 255;
      }
    }
    g.putImageData(img, 0, 0);
    this.heat = { d, t0: d.t0, canvas: c };
    return c;
  }

  drawHeat(d, x0, x1, y0, y1, sweepX, alpha = 1) {
    const ctx = this.ctx, pic = this.heatmap(d);
    const w = Math.max(0, Math.min(x1, sweepX) - x0);
    if (w <= 0) return;
    ctx.globalAlpha = alpha;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(pic, 0, 0, (pic.width * w) / (x1 - x0), pic.height, x0, y0, w, y1 - y0);
    ctx.globalAlpha = 1;
  }

  // 02 · the spectrogram
  drawMel(d, p) {
    const { top, bottom } = this.frame();
    let { x0, x1 } = this.frame();
    const lab = this.phone ? 30 : 40;
    x0 += lab;
    const y0 = top + 18, y1 = bottom - 34;
    const sweep = x0 + (x1 - x0) * clamp01(p * 1.5);
    this.caption(L(`80 bande mel × ${num(d.melT)} frame da 10 ms`, `80 mel bands × ${num(d.melT)} frames of 10 ms`), x0 - lab, top + 4);
    this.drawHeat(d, x0, x1, y0, y1, sweep);
    // frequency ticks, on the mel scale (like the ear: finer at the bottom)
    const mel = (f) => 2595 * Math.log10(1 + f / 700), top8k = mel(8000);
    const ctx = this.ctx;
    ctx.font = `11px ${MONO}`;
    ctx.fillStyle = this.ink3;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const [f, txt] of [[0, "0"], [500, "500"], [1000, "1k"], [2000, "2k"], [4000, "4k"], [8000, "8k Hz"]]) {
      if (this.phone && f === 500) continue;
      const y = y1 - ((y1 - y0) * mel(f)) / top8k;
      ctx.fillText(f === 8000 && this.phone ? "8k" : txt, x0 - 6, y);
    }
    ctx.textBaseline = "alphabetic";
    this.axisTime(d, x0, x1, y1 + 20);
    this.playhead(d, x0, x1, y0, y1);
    const sideOn = clamp01((p - 0.6) / 0.25);
    if (sideOn > 0 && !this.phone) {
      ctx.globalAlpha = sideOn;
      this.caption(L("acuto ↑", "high ↑"), x1, top + 4, { align: "right" });
      ctx.globalAlpha = 1;
    }
  }

  // 03 · the first draft, in sounds: each IPA symbol where the draft speaks (every 40 ms at most),
  // then the draft cut into words, over the words the network will write in the end
  drawPhon(d, p) {
    const ctx = this.ctx, { x0, x1, top, bottom } = this.frame();
    if (!d.phon) {
      this.caption(L("Questo modello non ha la head fonemica.", "This model has no phoneme head."), x0, top + 30, { font: `16px ${SERIF}` });
      return;
    }
    const y0 = top + 18, y1 = top + 18 + (bottom - top) * (this.phone ? 0.26 : 0.4);
    const sweepSec = d.t0 + d.viewSec * clamp01(p * 1.6);
    const inView = (sec) => sec >= d.t0 && sec <= d.t0 + d.viewSec;
    const items = d.phon.items.filter((it) => inView((it.t + 0.5) * 0.04));
    this.caption(L(`${num(items.length)} fonemi in ${num(d.viewSec, 1)} s · frame da 40 ms`, `${num(items.length)} phonemes in ${num(d.viewSec, 1)} s · 40 ms frames`), x0, top + 4);
    this.drawHeat(d, x0, x1, y0, y1, x1, 0.5);
    // the symbols on the time line, in two rows so that they do not overlap
    const rowH = 17, right = [-Infinity, -Infinity];
    ctx.font = `${this.phone ? 11 : 12}px ${MONO}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const it of items) {
      const s = (it.t + 0.5) * 0.04;
      if (s > sweepSec) break;
      const x = this.sx(d, s, x0, x1), half = ctx.measureText(it.sym).width / 2 + 1.5;
      const row = right[0] < x - half ? 0 : right[1] < x - half ? 1 : right[0] <= right[1] ? 0 : 1;
      right[row] = x + half;
      ctx.strokeStyle = this.accent;
      ctx.globalAlpha = 0.6;
      ctx.beginPath(); ctx.moveTo(x, y1 - 6); ctx.lineTo(x, y1 + 3 + row * rowH); ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.fillStyle = this.ink;
      ctx.fillText(it.sym, x, y1 + 11 + row * rowH);
    }
    this.playhead(d, x0, x1, y0, y1);
    // the draft, word by word: what it heard (ink) over what it will write (grey)
    const on = clamp01((p - 0.35) / 0.4);
    if (on <= 0 || !d.phonWords) { ctx.textBaseline = "alphabetic"; return; }
    const fPh = `${this.phone ? 15 : 22}px ${MONO}`, fW = `${this.phone ? 11.5 : 14}px ${SANS}`;
    const gap = this.phone ? 12 : 22, lineH = this.phone ? 44 : 66;
    let x = x0, y = y1 + 2 * rowH + (this.phone ? 34 : 48);
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    const shown = d.phonWords.filter((w) => inView(w.sec)).map((w) => ({ ...w, ph: w.ph || "·" }));
    const upto = Math.ceil(shown.length * on);
    for (let k = 0; k < upto; k++) {
      const w = shown[k];
      ctx.font = fPh;
      const wPh = ctx.measureText(w.ph).width;
      ctx.font = fW;
      const wW = ctx.measureText(w.word).width;
      const width = Math.max(wPh, wW);
      if (x + width > x1 && x > x0) { x = x0; y += lineH; }
      if (y > bottom - 8) break;
      this.caption(w.ph, x, y, { color: this.ink, font: fPh });
      this.caption(w.word, x, y + (this.phone ? 17 : 24), { color: this.ink3, font: fW });
      x += width + gap;
    }
  }

  // 04 · the word pieces, every 80 ms; most frames say "nothing yet" (·); then they are merged
  drawPieces(d, p) {
    const ctx = this.ctx, { x0, x1, top, bottom } = this.frame();
    const f0 = Math.floor(d.t0 / 0.08), f1 = Math.min(d.tOut, Math.ceil((d.t0 + d.viewSec) / 0.08)), T = Math.max(1, f1 - f0);
    const blanks = d.path.subarray(f0, f1).reduce((a, id) => a + (id === 0 ? 1 : 0), 0);
    this.caption(L(`${num(T)} frame da 80 ms · ${num(blanks)} blank (·)`, `${num(T)} frames of 80 ms · ${num(blanks)} blanks (·)`), x0, top + 4);
    const cw = (x1 - x0) / T;
    const rows = 3, rowH = this.phone ? 22 : 28;
    const stripY = Math.max(top + 52 + rows * rowH, top + (bottom - top) * 0.36);
    const sweep = clamp01(p * 1.9);
    const merge = ease((p - 0.5) / 0.32);
    ctx.font = `${this.phone ? 12 : 15}px ${MONO}`;
    ctx.textBaseline = "middle";
    ctx.textAlign = "center";
    const pieces = d.pieces.filter((pc) => pc.t >= f0 && pc.t < f1);
    // where each piece sits when merged: in a row, a space before each new word
    const flowY = stripY + Math.max(46, (bottom - top) * 0.16), lineH = this.phone ? 28 : 36, gapWord = this.phone ? 9 : 14;
    let fx = x0, fy = flowY;
    const flow = pieces.map((pc) => {
      const text = pc.piece.replace(/^▁/, "");
      const w = ctx.measureText(text).width + (this.phone ? 8 : 12);
      if (pc.piece.startsWith("▁") && fx > x0) fx += gapWord;
      if (fx + w > x1) { fx = x0; fy += lineH; }
      const at = { x: fx + w / 2, y: fy, w, text };
      fx += w + 1;
      return at;
    });
    // the strip of frames
    for (let t = 0; t < T; t++) {
      if (t / T > sweep) break;
      const x = x0 + (t + 0.5) * cw, id = d.path[f0 + t];
      if (id === 0) {
        ctx.fillStyle = this.ink3;
        ctx.globalAlpha = 0.6;
        ctx.beginPath(); ctx.arc(x, stripY, Math.min(2, cw * 0.3), 0, Math.PI * 2); ctx.fill();
        ctx.globalAlpha = 1;
      } else {
        ctx.fillStyle = this.accent;
        ctx.fillRect(x - Math.max(1, cw * 0.4), stripY - 7, Math.max(2, cw * 0.8), 14);
      }
    }
    // each piece: first over its frame, then sliding into the row
    const right = new Array(rows).fill(-Infinity);
    pieces.forEach((pc, k) => {
      if ((pc.t - f0) / T > sweep) return;
      const fxp = x0 + (pc.t - f0 + 0.5) * cw, f = flow[k];
      const half = f.w / 2;
      let row = right.findIndex((r) => r < fxp - half - 2);
      if (row < 0) row = right.indexOf(Math.min(...right));
      right[row] = fxp + half;
      const ly = stripY - 22 - (rows - 1 - row) * rowH;
      const x = fxp + (f.x - fxp) * merge, y = ly + (f.y - ly) * merge;
      if (merge < 0.98) {
        ctx.strokeStyle = this.line;
        ctx.globalAlpha = 1 - merge;
        ctx.beginPath(); ctx.moveTo(fxp, stripY - 8); ctx.lineTo(x, y + 10); ctx.stroke();
        ctx.globalAlpha = 1;
      }
      const word = pc.piece.startsWith("▁");
      ctx.fillStyle = `rgba(${this.rgbAccent.join(",")}, ${this.dark ? 0.22 : 0.09})`;
      const ch = this.phone ? 20 : 24;
      roundRect(ctx, x - half, y - ch / 2, 2 * half, ch, 4);
      ctx.fill();
      if (word && merge < 0.5) {
        ctx.fillStyle = this.accent;
        ctx.fillRect(x - half, y - ch / 2, 2, ch);
      }
      ctx.fillStyle = this.ink;
      ctx.fillText(f.text, x, y + 1);
    });
    ctx.textBaseline = "alphabetic";
    this.playhead(d, x0, x1, stripY - 12, stripY + 12);
    const textOn = clamp01((p - 0.8) / 0.18);
    if (textOn > 0) {
      ctx.globalAlpha = textOn;
      const font = `italic ${this.phone ? 19 : 28}px ${SERIF}`;
      const view = pieces.map((pc) => pc.piece).join("").replaceAll("▁", " ").trim() || "…";
      const lines = wrap(ctx, `«${view}»`, x1 - x0, font);
      const ty = fy + lineH + (this.phone ? 18 : 30);
      lines.slice(0, Math.max(1, Math.floor((bottom - ty) / 28) + 1)).forEach((l, k) => this.caption(l, x0, ty + k * 28, { color: this.ink, font }));
      ctx.globalAlpha = 1;
    }
  }

  // 05 · choosing the words: the DOM shows the texts; here they appear one after the other
  drawWords(p) {
    const show = (sel, on) => this.dom.querySelectorAll(sel).forEach((n) => n.classList.toggle("on", on));
    const tags = this.dom.querySelectorAll(".read-tag");
    show(".words-greedy", p > 0.02);
    tags[0]?.classList.toggle("on", p > 0.02);
    show(".words-final", p > 0.3);
    tags[1]?.classList.toggle("on", p > 0.3);
    show(".words-ref, .read-score", p > 0.6);
    tags[2]?.classList.toggle("on", p > 0.6);
  }

  // 06 · live: 480 ms at a time, a 160 ms peek ahead, the last 4 chunks remembered
  drawLive(d, p) {
    const ctx = this.ctx, { x0, x1, top, bottom } = this.frame();
    const vA = d.t0, vB = d.t0 + d.viewSec;
    const k0 = Math.floor(vA / CHUNK), k1 = Math.max(k0, Math.ceil(vB / CHUNK) - 1);
    // which chunk: the audio's while it plays; otherwise the scene plays by itself, at the real pace,
    // from just before the first word to just after the last one, then starts again
    const c0 = Math.max(k0, Math.floor(d.firstSec / CHUNK) - 1);
    const c1 = Math.max(c0, Math.min(k1, Math.ceil((d.lastSec + 0.2) / CHUNK)));
    let c;
    if (this.time.playing || this.time.cur > 0) c = Math.max(k0, Math.min(k1, Math.floor(Math.max(0, this.time.cur - PEEK) / CHUNK)));
    else if (this.reduced) c = c1;
    else {
      const k = Math.floor((performance.now() - this.sceneStart) / 1000 / CHUNK) % (c1 - c0 + 6);
      c = Math.min(c1, c0 + k);
    }
    const sx = (s) => this.sx(d, Math.max(vA, Math.min(vB, s)), x0, x1);
    const waveH = (bottom - top) * (this.phone ? 0.26 : 0.36);
    const yMid = top + 86 + waveH / 2, amp = waveH / 2;
    const info = this.info;
    this.caption(L(`chunk ${c + 1} di ${Math.ceil(d.sec / CHUNK)} · cache ${num(info.cacheKb)} KiB, costante`, `chunk ${c + 1} of ${Math.ceil(d.sec / CHUNK)} · cache ${num(info.cacheKb)} KiB, constant`), x0, top + 4);

    const a = c * CHUNK, b = Math.min(vB, a + CHUNK);
    const memA = Math.max(vA, a - MEMORY * CHUNK);
    const rgb = this.rgbAccent.join(",");
    // memory, current chunk, peek
    ctx.fillStyle = `rgba(${rgb}, ${this.dark ? 0.12 : 0.06})`;
    ctx.fillRect(sx(memA), yMid - amp - 6, sx(a) - sx(memA), 2 * amp + 12);
    ctx.fillStyle = `rgba(${rgb}, ${this.dark ? 0.3 : 0.16})`;
    ctx.fillRect(sx(a), yMid - amp - 6, sx(b) - sx(a), 2 * amp + 12);
    const pa = b, pb = Math.min(vB, b + PEEK);
    if (pb > pa) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(sx(pa), yMid - amp - 6, sx(pb) - sx(pa), 2 * amp + 12);
      ctx.clip();
      ctx.strokeStyle = `rgba(${rgb}, 0.45)`;
      ctx.lineWidth = 1;
      for (let x = sx(pa) - 2 * amp; x < sx(pb) + 2 * amp; x += 5) {
        ctx.beginPath(); ctx.moveTo(x, yMid + amp + 6); ctx.lineTo(x + 2 * amp + 12, yMid - amp - 6); ctx.stroke();
      }
      ctx.restore();
    }
    // chunk borders
    ctx.strokeStyle = this.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let k = k0; k <= k1 + 1; k++) {
      const x = sx(k * CHUNK);
      ctx.moveTo(x, yMid - amp - 6);
      ctx.lineTo(x, yMid + amp + 6);
    }
    ctx.stroke();
    this.drawWaveform(d, x0, x1, yMid, amp, x1, 0.75);
    // labels over the three zones
    ctx.font = `600 12px ${SANS}`;
    ctx.textBaseline = "alphabetic";
    const tag = (text, xa, xb, y) => {
      const w = ctx.measureText(text).width, cx = Math.min(x1 - w / 2, Math.max(x0 + w / 2, (sx(xa) + sx(xb)) / 2));
      this.caption(text, cx, y, { align: "center", color: this.ink, font: `600 12px ${SANS}` });
    };
    const nMem = Math.min(MEMORY, c);
    if (a > memA) tag(L(`memoria: ${nMem} chunk`, `memory: ${nMem} ${nMem === 1 ? "chunk" : "chunks"}`), memA, a, yMid - amp - 46);
    if (pb > pa) tag(L("lookahead 160 ms", "lookahead 160 ms"), pa, pb, yMid - amp - 30);
    tag(L("chunk 480 ms", "chunk 480 ms"), a, b, yMid - amp - 14);
    this.axisTime(d, x0, x1, yMid + amp + 24);

    // the text, as it was after this chunk
    if (!d.live) return;
    const heard = a + CHUNK + PEEK;
    let now = "", before = "";
    for (const s of d.live) {
      if (s.sec <= heard + 1e-6) { before = now; now = s.text; } else break;
    }
    const font = `${this.phone ? 20 : 34}px ${SERIF}`;
    const words = now.split(" ").filter(Boolean), old = before.split(" ").filter(Boolean);
    let same = 0;
    while (same < old.length && same < words.length && old[same] === words[same]) same++;
    const ty = yMid + amp + (this.phone ? 64 : 84);
    const lines = wrapWords(ctx, words, x1 - x0, font);
    const maxLines = Math.max(1, Math.floor((bottom - ty) / (this.phone ? 26 : 42)) + 1);
    const skip = Math.max(0, lines.length - maxLines);
    ctx.font = font;
    ctx.textAlign = "left";
    lines.slice(skip).forEach((ln, k) => {
      let x = x0;
      for (const { w, i } of ln) {
        ctx.fillStyle = i >= same ? this.accent : this.ink;
        ctx.fillText(w, x, ty + k * (this.phone ? 26 : 42));
        x += ctx.measureText(w + " ").width;
      }
    });
    if (!words.length) this.caption(L("… (ancora niente)", "… (nothing yet)"), x0, ty, { color: this.ink3, font: `italic ${this.phone ? 20 : 34}px ${SERIF}` });
  }
}

/** The part of the recording on view: from just before the first word, at most 12 s (4.8 s on phones). */
function viewOf(d, phone) {
  const most = phone ? 4.8 : 12;
  const t0 = Math.max(0, Math.min(d.firstSec - 0.6, d.sec - 1));
  const end = Math.min(d.sec, Math.max(t0 + 1, d.lastSec + 0.7));
  return { t0, viewSec: Math.max(0.5, Math.min(most, end - t0)) };
}

function prepare(r, pcm, ref, title, phone, info = {}) {
  const sec = pcm.length / SR;
  const firstSec = r.pieces.length ? r.pieces[0].t * 0.08 : 0;
  const lastSec = r.pieces.length ? r.pieces[r.pieces.length - 1].t * 0.08 : sec;
  const { t0, viewSec } = viewOf({ sec, firstSec, lastSec }, phone);
  // the close-up: 20 ms in the middle of the loudest 60 ms (a vowel, not a click)
  const zn = Math.round(0.02 * SR), wn = 3 * zn, hop = Math.round(0.01 * SR);
  let zoomStart = 0, best = -1;
  for (let i = Math.round(t0 * SR); i + wn < Math.min(pcm.length, (t0 + viewSec) * SR); i += hop) {
    let e = 0;
    for (let k = 0; k < wn; k += 4) e += pcm[i + k] * pcm[i + k];
    if (e > best) { best = e; zoomStart = i + zn; }
  }
  // the spectrogram in its own units: the network sees it normalized band by band, people see it as is
  let mel = r.mel;
  if (info.melMean && info.melStd && mel) {
    mel = new Float32Array(r.mel.length);
    for (let i = 0; i < mel.length; i++) mel[i] = r.mel[i] * info.melStd[i % 80] + info.melMean[i % 80];
  }
  const sample = [];
  for (let i = 0; i < mel.length; i += 7) sample.push(mel[i]);
  sample.sort((u, v) => u - v);
  const melRange = [sample[Math.floor(sample.length * 0.25)] ?? -2, sample[Math.floor(sample.length * 0.997)] ?? 2];
  // the words, with the frames of their first and last piece
  const words = [];
  for (const pc of r.pieces) {
    if (pc.piece.startsWith("▁") || !words.length) words.push({ text: pc.piece.replace(/^▁/, ""), sec: pc.t * 0.08, last: pc.t });
    else { const w = words[words.length - 1]; w.text += pc.piece; w.last = pc.t; }
  }
  const phonWords = r.phon ? draftWords(words, r.phon.items) : null;
  return {
    pcm, sec, t0, viewSec, zoomStart, mel, melT: r.melFrames, melRange,
    tOut: r.tOut, path: r.path, pieces: r.pieces, phon: r.phon, phonWords, firstSec, lastSec,
    greedy: r.greedyText, text: r.text, ref, title, live: null,
  };
}

const VOWELS = new Set(["a", "e", "i", "o", "u"]);

/** A word's sounds, roughly, from its spelling (Italian is written almost as it is said). */
function roughSounds(word) {
  const w = word.toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/[^a-z]/g, "");
  const out = [];
  for (let i = 0; i < w.length; i++) {
    const c = w[i], n = w[i + 1] || "", n2 = w[i + 2] || "";
    if (c === "h") continue;
    if (c === "s" && n === "c" && (n2 === "e" || n2 === "i")) { out.push("ʃ"); i++; if (n2 === "i" && VOWELS.has(w[i + 2] || "")) i++; continue; }
    if (c === "c" || c === "g") {
      const soft = n === "e" || n === "i";
      if (c === "g" && n === "n") { out.push("ɲ"); i++; continue; }
      if (c === "g" && n === "l" && n2 === "i") { out.push("ʎ"); i++; continue; }
      out.push(soft ? (c === "c" ? "tʃ" : "dʒ") : c === "c" ? "k" : "g");
      if (n === "i" && VOWELS.has(n2)) i++; // "cia", "gio": the i is only spelling
      continue;
    }
    out.push({ q: "k", z: "ts", x: "ks", y: "i", w: "v", j: "j" }[c] || c);
  }
  return out.filter((x, i) => x !== out[i - 1]); // double letters: one sound (held longer)
}

const plain = (sym) => sym.replace("ː", "").replace("ɛ", "e").replace("ɔ", "o").replace("ɡ", "g").replace("dz", "ts");

/**
 * The draft in sounds, cut into the words the network wrote: the draft and the words' rough sounds
 * are aligned (edit distance, a vowel for a vowel is a near miss), and each sound goes to the word
 * it lines up with.
 */
function draftWords(words, items) {
  const D = items.map((it) => plain(it.sym));
  const W = [], owner = [];
  words.forEach((w, k) => roughSounds(w.text).forEach((x) => { W.push(x); owner.push(k); }));
  const n = D.length, m = W.length;
  const cost = (a, b) => (a === b ? 0 : VOWELS.has(a) === VOWELS.has(b) ? (VOWELS.has(a) ? 0.6 : 0.8) : 1);
  const S = Array.from({ length: n + 1 }, () => new Float32Array(m + 1));
  for (let i = 0; i <= n; i++) S[i][0] = i;
  for (let j = 0; j <= m; j++) S[0][j] = j;
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) S[i][j] = Math.min(S[i - 1][j - 1] + cost(D[i - 1], W[j - 1]), S[i - 1][j] + 1, S[i][j - 1] + 1);
  }
  const of = new Int32Array(n).fill(-1);
  let i = n, j = m;
  while (i > 0 && j > 0) {
    if (Math.abs(S[i][j] - (S[i - 1][j - 1] + cost(D[i - 1], W[j - 1]))) < 1e-4) { of[i - 1] = owner[j - 1]; i--; j--; }
    else if (Math.abs(S[i][j] - (S[i - 1][j] + 1)) < 1e-4) i--;
    else j--;
  }
  // sounds left over go with the word before them (or the first word)
  let last = 0;
  for (let k = 0; k < n; k++) { if (of[k] < 0) of[k] = last; else last = of[k]; }
  for (let k = 1; k < n; k++) if (of[k] < of[k - 1]) of[k] = of[k - 1];
  return words.map((w, k) => ({ word: w.text, sec: w.sec, ph: items.filter((_, x) => of[x] === k).map((it) => it.sym).join("") }));
}

function wrap(ctx, text, maxW, font) {
  ctx.font = font;
  const out = [];
  let cur = "";
  for (const w of text.split(" ")) {
    const next = cur ? `${cur} ${w}` : w;
    if (ctx.measureText(next).width > maxW && cur) { out.push(cur); cur = w; } else cur = next;
  }
  if (cur) out.push(cur);
  return out;
}

function wrapWords(ctx, words, maxW, font) {
  ctx.font = font;
  const lines = [];
  let cur = [], width = 0;
  const space = ctx.measureText(" ").width;
  words.forEach((w, i) => {
    const ww = ctx.measureText(w).width;
    if (cur.length && width + space + ww > maxW) { lines.push(cur); cur = []; width = 0; }
    width += (cur.length ? space : 0) + ww;
    cur.push({ w, i });
  });
  if (cur.length) lines.push(cur);
  return lines;
}

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}
