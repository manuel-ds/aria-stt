// The page: the microphone and the examples in the hero (live, sentence by sentence), the story
// (one recording analysed step by step), the lab (whole recordings against what was really said)
// and the finale's numbers. Everything runs here, in the browser: no audio leaves the device.

import { AriaSTTWebEngine } from "./engine.js";
import { LiveDictation, rmsOf } from "./live.js";
import { Wind } from "./wind.js";
import { Story, wordsOf, alignWords } from "./story.js";
import { lang, t, setLang, onLang, num } from "./i18n.js";

const SR = 16000;
const HOP = 1280; // 80 ms, what the microphone worklet sends
const MAX_FILE_SEC = 120;
const clock = (sec) => `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, "0")}`;
const $ = (id) => document.getElementById(id);
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

const engine = new AriaSTTWebEngine();
let info = null;
let clips = [];
let ready = false;

// ---------------------------------------------------------------------------------------------
// theme and language
// ---------------------------------------------------------------------------------------------

const THEME_KEY = "aria-stt-theme";
$("theme-toggle").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem(THEME_KEY, next); } catch {}
  story.theme();
  drawLevel();
});
$("lang-toggle").addEventListener("click", () => setLang(lang === "en" ? "it" : "en"));
onLang(() => {
  story.relabel();
  renderBench();
  renderHeroExamples();
  renderExamples();
  renderLabResult();
  setStatus(statusNow);
  hud();
});

// ---------------------------------------------------------------------------------------------
// the wind, the story, the reveal on scroll
// ---------------------------------------------------------------------------------------------

const wind = new Wind($("wind"), { reducedMotion: reduced });
wind.start();
const story = new Story($("story"), { onListen: () => toggleStagePlay(), reducedMotion: reduced });
document.fonts?.ready.then(() => story.fitDom()); // the serif arrives late: measure again
let storySrc = null; // { title, pcm, ref }

const revealer = new IntersectionObserver((entries) => {
  for (const e of entries) {
    if (!e.isIntersecting) continue;
    e.target.classList.add("in");
    revealer.unobserve(e.target);
    if (e.target.classList.contains("stat")) countUp(e.target.querySelector(".stat-num"));
  }
}, { threshold: 0.15 });
document.querySelectorAll(".reveal").forEach((n) => revealer.observe(n));

function countUp(node) {
  if (!node || reduced) return;
  const target = Number(node.dataset.count), dec = Number(node.dataset.decimals || 0);
  const t0 = performance.now();
  const step = (now) => {
    const k = Math.min(1, (now - t0) / 1200), v = target * (1 - Math.pow(1 - k, 3));
    node.textContent = num(v, dec);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function setStat(id, value, dec = 0) {
  const n = $(id);
  n.dataset.count = String(value);
  n.textContent = num(value, dec);
}

// The comparison table in the finale: the README's "How it compares" numbers (src/aria_stt/bench.py).
// [fleurs, minds14] word errors in %, with the live figure where there is one.
const BENCH = [
  { name: "whisper-tiny", mb: "~40", live: false, fleurs: [26.3], minds: [43.0], speed: "22" },
  { name: "whisper-base", mb: "~75", live: false, fleurs: [15.3], minds: [28.7], speed: "13" },
  { name: "Vosk small 0.22", mb: "91", live: true, fleurs: [9.8], minds: [20.7], speed: "13" },
  { name: "whisper-small", mb: "~245", live: false, fleurs: [7.2], minds: [19.4], speed: "5" },
  { name: "Aria-STT", note: ["senza modello di lingua", "no language model"], aria: true, gap: true, mb: "12", live: true, fleurs: [13.0], minds: [20.2], speed: "167" },
  { name: "Aria-STT + 2-gram", note: ["questa pagina", "this page"], aria: true, here: true, mb: "15", live: true, fleurs: [9.3, 10.8], minds: [17.9, 21.5], speed: "102–160" },
  { name: "Aria-STT + light", note: ["dal terminale", "from the terminal"], aria: true, mb: "68", live: true, fleurs: [7.3, 8.4], minds: [16.2, 19.3], speed: "109–168" },
  { name: "Aria-STT + max", note: ["dal terminale", "from the terminal"], aria: true, mb: "352", live: true, fleurs: [6.9, 7.9], minds: [16.2, 19.0], speed: "103–155" },
];

function renderBench() {
  const table = $("bench-table");
  if (!table) return;
  const pct = (x) => `${num(x, 1)}%`;
  const wer = ([off, live]) =>
    `<span class="wer">${pct(off)}</span>` + (live === undefined ? "" : `<span class="sub">${t("dal vivo", "live")} ${pct(live)}</span>`);
  const head = [
    [t("Modello", "Model"), ""],
    ["Download", "c-mb"],
    [t("Dal vivo", "Live"), "c-live"],
    ["FLEURS", ""],
    [t("MInDS-14 · telefono", "MInDS-14 · phone"), ""],
    [t("Velocità", "Speed"), ""],
  ];
  const rows = BENCH.map((r) => {
    const cls = [r.aria && "aria", r.here && "here", r.gap && "gap"].filter(Boolean).join(" ");
    const name = r.name + (r.note ? `<span class="sub">${t(r.note[0], r.note[1])}</span>` : "");
    return `<tr class="${cls}"><td>${name}</td><td class="c-mb">${r.mb} MB</td><td class="c-live">${r.live ? t("sì", "yes") : "—"}</td><td>${wer(r.fleurs)}</td><td>${wer(r.minds)}</td><td>${r.speed}×</td></tr>`;
  });
  table.innerHTML = `<thead><tr>${head.map(([h, c]) => `<th scope="col" class="${c}">${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody>`;
}
renderBench();

// ---------------------------------------------------------------------------------------------
// status line
// ---------------------------------------------------------------------------------------------

let statusNow = { kind: "loading", pct: 0 };
function setStatus(s) {
  statusNow = s;
  const node = $("status");
  node.className = "status hero-status" + (s.kind === "error" ? " error" : s.kind === "ready" ? " ready" : s.kind === "listening" ? " listening" : "");
  let text = "";
  if (s.kind === "loading") {
    const mb = s.mb ? ` (${num(s.mb, 0)} MB, ${t("una volta sola", "only once")})` : "";
    text = t(`Caricamento di Aria-STT${mb}… ${s.pct}%`, `Loading Aria-STT${mb}… ${s.pct}%`);
  } else if (s.kind === "ready") {
    text = t("Pronto · tutto nel tuo browser, nessun server", "Ready · all in your browser, no server");
  } else if (s.kind === "listening") {
    text = t("In ascolto · una frase si chiude dopo una pausa", "Listening · a sentence closes after a pause");
  } else if (s.kind === "example") {
    text = t(`Esempio «${s.name[0]}», in streaming come dal microfono`, `“${s.name[1]}” example, streamed as if from the microphone`);
  } else if (s.kind === "error") {
    text = s.text();
  }
  node.innerHTML = '<span class="pulse"></span> ';
  node.append(text);
}

// ---------------------------------------------------------------------------------------------
// audio: decoding to 16 kHz, playback
// ---------------------------------------------------------------------------------------------

async function decode16k(arrayBuffer) {
  const Offline = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  let buf;
  try {
    buf = await new Offline(1, 1, SR).decodeAudioData(arrayBuffer.slice(0)); // resampled to 16 kHz
  } catch {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    try { buf = await ctx.decodeAudioData(arrayBuffer.slice(0)); } finally { ctx.close(); }
  }
  const n = buf.length, mono = new Float32Array(n);
  for (let c = 0; c < buf.numberOfChannels; c++) {
    const ch = buf.getChannelData(c);
    for (let i = 0; i < n; i++) mono[i] += ch[i] / buf.numberOfChannels;
  }
  if (buf.sampleRate === SR) return mono;
  const ratio = buf.sampleRate / SR, out = new Float32Array(Math.floor(n / ratio));
  for (let i = 0; i < out.length; i++) {
    const x = i * ratio, k = Math.floor(x), f = x - k;
    out[i] = mono[k] * (1 - f) + (mono[Math.min(n - 1, k + 1)] || 0) * f;
  }
  return out;
}

const clipCache = new Map();
async function loadClip(clip) {
  if (!clipCache.has(clip.id)) {
    clipCache.set(clip.id, fetch(`./examples/${clip.id}.flac`).then((r) => {
      if (!r.ok) throw new Error(`examples/${clip.id}.flac: ${r.status}`);
      return r.arrayBuffer();
    }).then(decode16k));
  }
  return clipCache.get(clip.id);
}

// On iOS, Web Audio follows the silent switch unless the page says it is playing media (Safari 16.4+);
// before recording the session goes back to "auto", which lets Safari switch to play-and-record.
function audioSession(type) {
  try { if (navigator.audioSession) navigator.audioSession.type = type; } catch {}
}

let playCtx = null;
function audioCtx() {
  if (!playCtx || playCtx.state === "closed") playCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (playCtx.state === "suspended") playCtx.resume();
  return playCtx;
}

/** Plays 16 kHz audio; returns { time(), stop(), ended } and calls onEnd once. */
function playPcm(pcm, onEnd = () => {}) {
  audioSession("playback");
  const ctx = audioCtx();
  const buf = ctx.createBuffer(1, pcm.length, SR);
  buf.copyToChannel(pcm, 0);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  const start = ctx.currentTime + 0.05;
  const handle = {
    ended: false,
    time: () => Math.max(0, Math.min(pcm.length / SR, ctx.currentTime - start)),
    stop: () => { if (!handle.ended) { handle.ended = true; try { src.stop(); } catch {} onEnd(); } },
  };
  src.onended = () => { if (!handle.ended) { handle.ended = true; onEnd(); } };
  src.start(start);
  return handle;
}

// ---------------------------------------------------------------------------------------------
// the words in the hero: committed sentences in ink, the sentence being heard in italics
// ---------------------------------------------------------------------------------------------

const words = {
  box: $("hero-words"),
  line: null,
  committed: [],
  partialSpans: [],
  reset() {
    this.box.innerHTML = "";
    this.line = document.createElement("p");
    this.box.append(this.line);
    this.committed = [];
    this.partialSpans = [];
  },
  ensure() { if (!this.line) this.reset(); },
  capital(text, first) { return first ? text.charAt(0).toUpperCase() + text.slice(1) : text; },
  partial(text) {
    this.ensure();
    const ws = text.split(" ").filter(Boolean);
    const old = this.partialSpans;
    let same = 0;
    const firstOf = (i) => i === 0;
    while (same < old.length && same < ws.length && old[same].dataset.w === ws[same]) same++;
    old.splice(same).forEach((s) => s.remove());
    for (let i = same; i < ws.length; i++) {
      const s = document.createElement("span");
      s.className = "w partial new";
      s.dataset.w = ws[i];
      s.textContent = (this.line.childNodes.length ? " " : "") + this.capital(ws[i], firstOf(i));
      this.line.append(s);
      old.push(s);
      requestAnimationFrame(() => requestAnimationFrame(() => s.classList.remove("new")));
    }
  },
  commit(text) {
    this.ensure();
    this.partialSpans.forEach((s) => s.remove());
    this.partialSpans = [];
    if (!text) return;
    const s = document.createElement("span");
    s.className = "w";
    s.textContent = (this.line.childNodes.length ? " " : "") + this.capital(text, true) + ".";
    this.line.append(s);
    this.committed.push(text);
    // keep the paragraph short: what scrolled away is not needed
    while (this.line.childNodes.length > 12) this.line.firstChild.remove();
  },
};

// ---------------------------------------------------------------------------------------------
// the level meter in the listen bar
// ---------------------------------------------------------------------------------------------

const levels = new Float32Array(56);
const speechFlags = new Uint8Array(56);
let levelHead = 0;
const levelCanvas = $("level"), levelCtx = levelCanvas.getContext("2d");

function levelOf(rms) {
  return Math.min(1, Math.max(0, (20 * Math.log10(rms + 1e-6) + 58) / 42));
}

function pushLevel(rms, speaking) {
  levels[levelHead] = levelOf(rms);
  speechFlags[levelHead] = speaking ? 1 : 0;
  levelHead = (levelHead + 1) % levels.length;
  drawLevel();
}

function drawLevel() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const r = levelCanvas.getBoundingClientRect();
  if (levelCanvas.width !== Math.round(r.width * dpr)) {
    levelCanvas.width = Math.round(r.width * dpr);
    levelCanvas.height = Math.round(r.height * dpr);
  }
  const ctx = levelCtx, w = r.width, h = r.height;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const css = getComputedStyle(document.documentElement);
  const ink = css.getPropertyValue("--ink-3").trim(), accent = css.getPropertyValue("--accent").trim();
  const n = levels.length, bw = w / n;
  for (let i = 0; i < n; i++) {
    const k = (levelHead + i) % n, v = levels[k];
    const bh = Math.max(2, v * (h - 4));
    ctx.fillStyle = speechFlags[k] ? accent : ink;
    ctx.globalAlpha = speechFlags[k] ? 1 : 0.55;
    ctx.fillRect(i * bw + bw * 0.2, (h - bh) / 2, Math.max(1, bw * 0.6), bh);
  }
  ctx.globalAlpha = 1;
}
window.addEventListener("resize", drawLevel);

let clockStart = 0, clockTimer = 0;
function startClock() {
  clockStart = performance.now();
  clearInterval(clockTimer);
  const tick = () => {
    const s = Math.floor((performance.now() - clockStart) / 1000);
    $("clock").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  };
  tick();
  clockTimer = setInterval(tick, 250);
}
function stopClock() { clearInterval(clockTimer); }

// ---------------------------------------------------------------------------------------------
// live: the microphone, or an example played aloud and fed in real time
// ---------------------------------------------------------------------------------------------

let live = null; // { kind: "mic" | "clip", clip?, stop: async () => void }
let engineBusy = Promise.resolve();
let lastUtterance = null;

/** Runs `fn` when no other analysis is using the engine. */
function exclusive(fn) {
  const run = engineBusy.then(fn);
  engineBusy = run.catch(() => {});
  return run;
}

function onLiveResult(res) {
  if (!res) return;
  if (res.committed !== undefined) {
    words.commit(res.committed);
    if (res.committed && res.pcm && res.pcm.length > SR * 1.2) lastUtterance = { pcm: res.pcm, text: res.committed };
  } else if (res.speaking) {
    words.partial(res.partial || "");
  }
}

const stats = { chunks: 0, rms: 0, peakRms: 0 }; // for the browser tests
function feedChunk(dict, pcm, rms = rmsOf(pcm)) {
  stats.chunks++;
  stats.rms = rms;
  stats.peakRms = Math.max(stats.peakRms, rms);
  wind.setLevel(0.75 * levelOf(rms));
  return dict.feed(pcm, rms).then((res) => {
    pushLevel(rms, res.speaking);
    onLiveResult(res);
    return res;
  });
}

function setLiveUi(kind, clip = null) {
  const on = kind !== null;
  $("mic").setAttribute("aria-pressed", String(kind === "mic"));
  document.querySelector(".listen-bar").classList.toggle("on", on);
  wind.setListening(on);
  document.querySelectorAll("#hero-examples button").forEach((b) => {
    const pressed = kind === "clip" && clip && b.dataset.id === clip.id;
    b.setAttribute("aria-pressed", String(pressed));
    b.querySelector(".tri").textContent = pressed ? "■" : "▶";
  });
  if (on) startClock(); else stopClock();
  if (!on) { wind.setLevel(0); levels.fill(0); speechFlags.fill(0); drawLevel(); }
}

async function stopLive() {
  const cur = live;
  live = null;
  if (cur) await cur.stop();
}

async function startMic() {
  await stopLive();
  await engineBusy;
  stopStagePlay();
  let stream, ctx, node;
  audioSession("auto");
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    await ctx.audioWorklet.addModule("./audio_worklet.js");
    node = new AudioWorkletNode(ctx, "aria-mic-processor");
    ctx.createMediaStreamSource(stream).connect(node);
  } catch (err) {
    stream?.getTracks().forEach((tr) => tr.stop());
    ctx?.close();
    console.warn("microphone:", err);
    setStatus({ kind: "error", text: () => t("Il microfono non è disponibile: prova un esempio qui sotto, o un file nel Laboratorio.", "The microphone isn’t available: try an example below, or a file in the Lab.") });
    return;
  }
  const dict = new LiveDictation(engine, { lexicon: true });
  words.reset();
  lastUtterance = null;
  let stopped = false;
  node.port.onmessage = ({ data }) => { if (!stopped) feedChunk(dict, data.pcm, data.rms); };
  live = {
    kind: "mic",
    stop: async () => {
      stopped = true;
      node.port.onmessage = null;
      node.disconnect();
      stream.getTracks().forEach((tr) => tr.stop());
      ctx.close();
      onLiveResult(await dict.finish());
      setLiveUi(null);
      setStatus({ kind: "ready" });
      if (lastUtterance) {
        const u = lastUtterance;
        showInStory({ title: [t("La tua voce", "Your voice"), t("La tua voce", "Your voice")], pcm: u.pcm, ref: null });
      }
    },
  };
  setLiveUi("mic");
  setStatus({ kind: "listening" });
}

async function playExampleLive(clip) {
  if (live?.kind === "clip" && live.clip === clip) return stopLive();
  await stopLive();
  await engineBusy;
  stopStagePlay();
  const pcm = await loadClip(clip);
  const dict = new LiveDictation(engine, { lexicon: true });
  words.reset();
  let fed = 0, done = false, timer = 0;
  const finish = async (completed) => {
    if (done) return;
    done = true;
    clearInterval(timer);
    player.stop();
    onLiveResult(await dict.finish());
    setLiveUi(null);
    setStatus({ kind: "ready" });
    if (completed) showInStory({ title: clip.short, pcm, ref: clip.text, clip });
  };
  const player = playPcm(pcm, () => {});
  timer = setInterval(() => {
    const upto = Math.min(pcm.length, Math.floor(player.time() * SR));
    while (fed + HOP <= upto) {
      feedChunk(dict, pcm.subarray(fed, fed + HOP));
      fed += HOP;
    }
    if (player.ended || upto >= pcm.length) {
      if (fed < pcm.length) feedChunk(dict, pcm.subarray(fed));
      fed = pcm.length;
      if (live?.clip === clip) live = null;
      finish(true);
    }
  }, 40);
  live = { kind: "clip", clip, stop: () => finish(false) };
  setLiveUi("clip", clip);
  setStatus({ kind: "example", name: clip.short });
}

$("mic").addEventListener("click", () => {
  if (!ready) return;
  if (live?.kind === "mic") stopLive();
  else startMic();
});

function renderHeroExamples() {
  const box = $("hero-examples");
  box.innerHTML = "";
  const label = document.createElement("span");
  label.className = "moods-label";
  label.textContent = t("Oppure ascolta:", "Or listen to:");
  box.append(label);
  for (const clip of clips.filter((c) => c.hero)) {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.id = clip.id;
    b.disabled = !ready;
    const playing = live?.kind === "clip" && live.clip === clip;
    b.setAttribute("aria-pressed", String(playing));
    b.innerHTML = `<span class="tri" aria-hidden="true">${playing ? "■" : "▶"}</span>`;
    b.append(t(clip.short[0], clip.short[1]));
    b.addEventListener("click", () => playExampleLive(clip));
    box.append(b);
  }
}

// ---------------------------------------------------------------------------------------------
// the story: analyse a recording (whole, and as it would go live)
// ---------------------------------------------------------------------------------------------

async function liveSteps(pcm) {
  const s = engine.createStream({ lexicon: true });
  const steps = [];
  for (let i = 0; i < pcm.length; i += HOP) {
    const r = await s.push(pcm.subarray(i, i + HOP));
    if (r.ran) steps.push({ sec: Math.min(pcm.length, i + HOP) / SR, text: r.partial || "" });
  }
  const fin = await s.finish();
  steps.push({ sec: pcm.length / SR + 0.7, text: fin.text });
  return steps;
}

function showInStory(src) {
  return exclusive(async () => {
    const r = await engine.analyze(src.pcm);
    noteSpeed(r);
    storySrc = src;
    story.setResult(r, src.pcm, { ref: src.ref, title: src.title });
    hud();
    story.setLive(await liveSteps(src.pcm));
    return r;
  });
}

function hud() {
  $("stage-src").textContent = storySrc ? `— ${t(storySrc.title[0], storySrc.title[1])}` : "";
  $("stage-play").disabled = !storySrc;
}

let stagePlayer = null;
function stopStagePlay() {
  stagePlayer?.stop();
}
function toggleStagePlay() {
  if (stagePlayer) return stopStagePlay();
  if (!storySrc) return;
  if (live) stopLive();
  const dur = storySrc.pcm.length / SR;
  const btn = $("stage-play");
  btn.classList.add("playing");
  const p = playPcm(storySrc.pcm, () => {
    stagePlayer = null;
    btn.classList.remove("playing");
    story.setTime(0, dur, false);
  });
  stagePlayer = p;
  const tick = () => {
    if (stagePlayer !== p) return;
    story.setTime(p.time(), dur, true);
    wind.setLevel(0);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

// ---------------------------------------------------------------------------------------------
// the lab: whole recordings, against what was really said
// ---------------------------------------------------------------------------------------------

let labState = null; // { clip?, name, pcm, r?, busy, error? }
let labPlayer = null;

function renderExamples() {
  const box = $("examples");
  box.innerHTML = "";
  for (const clip of clips) {
    const b = document.createElement("button");
    b.type = "button";
    b.disabled = !ready;
    if (labState?.clip === clip) b.classList.add("active-ex");
    const k = document.createElement("span");
    k.className = "ex-k";
    k.append(t(clip.kind[0], clip.kind[1]), Object.assign(document.createElement("span"), { className: "ex-s mono", textContent: `${num(clip.seconds, 1)} s` }));
    const tx = document.createElement("span");
    tx.className = "ex-t";
    tx.textContent = clip.shown;
    b.append(k, tx);
    b.addEventListener("click", () => runLab({ clip, name: clip.short }));
    box.append(b);
  }
}

async function runLab(src) {
  if (!ready) return;
  await stopLive();
  labPlayer?.stop();
  labState = { ...src, busy: true };
  renderExamples();
  renderLabResult();
  try {
    const pcm = src.clip ? await loadClip(src.clip) : src.pcm;
    labState.pcm = pcm;
    const r = await showInStory({ title: src.name, pcm, ref: src.clip?.text ?? null, clip: src.clip });
    if (labState?.pcm !== pcm) return;
    labState.r = r;
  } catch (err) {
    console.warn(err);
    labState.error = String(err.message || err);
  }
  labState.busy = false;
  renderLabResult();
}

function renderLabResult() {
  const box = $("lab-result");
  box.innerHTML = "";
  const s = labState;
  if (!s) {
    box.innerHTML = `<p class="lab-empty">${t("Scegli una registrazione, o trascina qui un file audio.", "Pick a recording, or drop an audio file here.")}</p>`;
    return;
  }
  if (s.busy) {
    box.innerHTML = `<div class="res-busy"><span class="pulse"></span> ${t("Aria-STT sta ascoltando…", "Aria-STT is listening…")}</div>`;
    return;
  }
  if (s.error) {
    box.innerHTML = "";
    const p = document.createElement("p");
    p.className = "lab-empty";
    p.textContent = t(`Non sono riuscito a leggere questo audio (${s.error}).`, `I couldn’t read this audio (${s.error}).`);
    box.append(p);
    return;
  }
  const r = s.r, ref = s.clip?.text ?? null;
  const hyp = wordsOf(r.text);
  const tag = (txt) => Object.assign(document.createElement("span"), { className: "res-tag", textContent: txt });
  const para = (cls, ws, bad, badCls) => {
    const p = document.createElement("p");
    p.className = cls;
    if (!ws.length) p.textContent = "—";
    ws.forEach((w, i) => {
      const sp = document.createElement("span");
      if (bad?.[i]) sp.className = badCls;
      sp.textContent = w;
      p.append(sp, " ");
    });
    return p;
  };
  let errors = null;
  if (ref) {
    const rw = wordsOf(ref), a = alignWords(rw, hyp);
    errors = { n: a.errors, of: rw.length };
    box.append(tag(t("Aria-STT ha scritto", "Aria-STT wrote")), para("res-text", hyp, a.hypBad, "bad"));
    box.append(tag(t("Riferimento", "Reference")), para("res-text res-ref", rw, a.refBad, "miss"));
  } else {
    box.append(tag(t("Aria-STT ha scritto", "Aria-STT wrote")), para("res-text", hyp));
  }
  if (s.fullSec > MAX_FILE_SEC) {
    const c = document.createElement("p");
    c.className = "res-cut";
    c.textContent = t(
      `Trascritti i primi ${clock(MAX_FILE_SEC)} di ${clock(s.fullSec)}, il limite nel browser. Per file più lunghi c’è la CLI, senza limiti.`,
      `Transcribed the first ${clock(MAX_FILE_SEC)} of ${clock(s.fullSec)}, the browser limit. For longer files there is the CLI, with no limit.`,
    );
    box.append(c);
  }
  if (r.greedyText && r.greedyText !== r.text) {
    const g = document.createElement("p");
    g.className = "res-greedy";
    g.append(t("Greedy, senza language model: ", "Greedy, no language model: "));
    g.append(Object.assign(document.createElement("i"), { textContent: r.greedyText }));
    box.append(g);
  }
  const bar = document.createElement("div");
  bar.className = "res-bar";
  const tel = document.createElement("span");
  tel.className = "telemetry mono";
  const speed = r.audioSec / Math.max(0.001, r.totalMs / 1000);
  let line = t(
    `${num(r.audioSec, 1)} s di audio in ${num(r.totalMs / 1000, 2)} s · ${num(speed, 0)}× il tempo reale`,
    `${num(r.audioSec, 1)} s of audio in ${num(r.totalMs / 1000, 2)} s · ${num(speed, 0)}× real time`,
  );
  if (errors) line += t(` · WER ${num((100 * errors.n) / errors.of, 1)}% (${errors.n} su ${errors.of})`, ` · WER ${num((100 * errors.n) / errors.of, 1)}% (${errors.n} of ${errors.of})`);
  tel.textContent = line;
  const acts = document.createElement("div");
  acts.className = "res-actions";
  const play = document.createElement("button");
  play.type = "button";
  play.className = "mini-btn";
  const setPlay = (on) => { play.textContent = on ? t("■ Ferma", "■ Stop") : t("▶ Ascolta", "▶ Listen"); };
  setPlay(false);
  play.addEventListener("click", () => {
    if (labPlayer) { labPlayer.stop(); return; }
    stopStagePlay();
    setPlay(true);
    labPlayer = playPcm(s.pcm, () => { labPlayer = null; setPlay(false); });
  });
  const look = document.createElement("button");
  look.type = "button";
  look.className = "mini-btn";
  look.textContent = t("Guardalo passo per passo ↑", "See it step by step ↑");
  look.addEventListener("click", () => $("story").scrollIntoView({ behavior: reduced ? "auto" : "smooth" }));
  acts.append(play, look);
  bar.append(tel, acts);
  box.append(bar);
}

async function labFile(file) {
  if (!file || !ready) return;
  try {
    let pcm = await decode16k(await file.arrayBuffer());
    const fullSec = pcm.length / SR;
    if (pcm.length > MAX_FILE_SEC * SR) pcm = pcm.slice(0, MAX_FILE_SEC * SR);
    const name = file.name.replace(/\.[^.]+$/, "");
    runLab({ name: [name, name], pcm, fullSec });
  } catch (err) {
    labState = { name: [file.name, file.name], error: String(err.message || err) };
    renderLabResult();
  }
}

$("file").addEventListener("change", (e) => { labFile(e.target.files?.[0]); e.target.value = ""; });
const labCard = $("lab-card");
labCard.addEventListener("dragover", (e) => { e.preventDefault(); labCard.classList.add("drag"); });
labCard.addEventListener("dragleave", () => labCard.classList.remove("drag"));
labCard.addEventListener("drop", (e) => {
  e.preventDefault();
  labCard.classList.remove("drag");
  labFile(e.dataTransfer?.files?.[0]);
});

// ---------------------------------------------------------------------------------------------
// numbers
// ---------------------------------------------------------------------------------------------

let speeds = [];
function noteSpeed(r) {
  if (!r?.totalMs || r.audioSec < 2) return;
  speeds.push(r.audioSec / (r.totalMs / 1000));
  speeds = speeds.slice(-5);
  const best = speeds.slice().sort((a, b) => a - b)[Math.floor(speeds.length / 2)];
  setStat("stat-rtf", Math.round(best));
}

// ---------------------------------------------------------------------------------------------
// boot
// ---------------------------------------------------------------------------------------------

async function boot() {
  setStatus({ kind: "loading", pct: 0 });
  try {
    const ex = await fetch("./examples/examples.json").then((r) => r.json());
    clips = ex.clips; // the first one opens the story; the ones marked "hero" sit under the microphone
  } catch (err) {
    console.warn("examples:", err);
  }
  renderHeroExamples();
  renderExamples();
  try {
    let mb = 0;
    info = await engine.init("./model", (stage, pct) => {
      if (stage === "manifest" && engine.manifest) mb = 0;
      const m = engine.manifest;
      if (m) mb = (m.offline_mb ?? 0) + (m.stream_mb ?? 0) + (m.lexicon_kb ?? 0) / 1024;
      setStatus({ kind: "loading", pct, mb });
    });
  } catch (err) {
    console.error(err);
    setStatus({ kind: "error", text: () => t(`Aria-STT non si è caricato: ${err.message}`, `Aria-STT failed to load: ${err.message}`) });
    return;
  }
  ready = true;
  $("mic").disabled = false;
  story.setInfo({ ...info, melMean: engine.melMean, melStd: engine.melStd });
  setStat("stat-mb", Math.round(info.downloadMb));
  renderHeroExamples();
  renderExamples();
  setStatus({ kind: "ready" });
  const first = clips[0];
  if (first) {
    const pcm = await loadClip(first);
    showInStory({ title: first.short, pcm, ref: first.text, clip: first });
  }
}

drawLevel();
boot();

// for the browser tests
window.ariaDemo = { engine, story, words, stats, get live() { return live; }, get lab() { return labState; }, playExampleLive, runLab, showInStory };
