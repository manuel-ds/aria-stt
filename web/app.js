import { AriaSTTWebEngine } from "./engine.js";
import { SR, resampleLinear } from "./mel.js";

const engine = new AriaSTTWebEngine();

const el = {
  statusDot: document.getElementById("statusDot"),
  badgeModel: document.getElementById("badgeModel"),
  badgeMode: document.getElementById("badgeMode"),
  badgeLexicon: document.getElementById("badgeLexicon"),
  loaderBar: document.getElementById("loaderBar"),
  loaderText: document.getElementById("loaderText"),
  progressFill: document.getElementById("progressFill"),
  btnMic: document.getElementById("btnMic"),
  btnMicLabel: document.getElementById("btnMicLabel"),
  waveCanvas: document.getElementById("waveCanvas"),
  chkLexicon: document.getElementById("chkLexicon"),
  lexiconMeta: document.getElementById("lexiconMeta"),
  selMode: document.getElementById("selMode"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("fileInput"),
  samplesWrap: document.getElementById("samplesWrap"),
  samplesList: document.getElementById("samplesList"),
  samplePlayer: document.getElementById("samplePlayer"),
  placeholder: document.getElementById("placeholder"),
  segments: document.getElementById("segments"),
  partialText: document.getElementById("partialText"),
  compareBox: document.getElementById("compareBox"),
  compareGreedy: document.getElementById("compareGreedy"),
  btnCopy: document.getElementById("btnCopy"),
  btnClear: document.getElementById("btnClear"),
  metInfer: document.getElementById("metInfer"),
  metDecode: document.getElementById("metDecode"),
  metSpeed: document.getElementById("metSpeed"),
  metEngine: document.getElementById("metEngine"),
};

let audioCtx = null;
let micStream = null;
let workletNode = null;
let isRecording = false;
let liveQueue = Promise.resolve();
const rmsHistory = new Float32Array(84);
let rmsCursor = 0;

function drawWave() {
  const canvas = el.waveCanvas;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  const barW = w / rmsHistory.length;
  for (let i = 0; i < rmsHistory.length; i++) {
    const idx = (rmsCursor + i) % rmsHistory.length;
    const amp = Math.min(1.0, rmsHistory[idx] * 9.0);
    const barH = Math.max(2, amp * (h - 14));
    ctx.fillStyle = isRecording ? (amp > 0.14 ? "#5eead4" : "#334155") : "#232c3d";
    ctx.fillRect(i * barW + 1, (h - barH) / 2, Math.max(1, barW - 2), barH);
  }
}

function pushRms(rms) {
  rmsHistory[rmsCursor] = rms;
  rmsCursor = (rmsCursor + 1) % rmsHistory.length;
  drawWave();
}

function appendSegment(text, meta, refText = null) {
  if (!text) return;
  el.placeholder.hidden = true;
  const div = document.createElement("div");
  div.className = "segment";

  const metaEl = document.createElement("div");
  metaEl.className = "seg-meta";
  metaEl.textContent = meta;
  div.appendChild(metaEl);

  const bodyEl = document.createElement("div");
  bodyEl.textContent = text;
  div.appendChild(bodyEl);

  if (refText) {
    const refEl = document.createElement("div");
    refEl.className = "seg-ref";
    refEl.textContent = `Ref: ${refText}`;
    div.appendChild(refEl);
  }

  el.segments.appendChild(div);
  el.segments.parentElement.scrollTop = el.segments.parentElement.scrollHeight;
}

function updateMetrics({ inferMs, decodeMs, rtf, mode }) {
  if (inferMs !== undefined) el.metInfer.textContent = `${inferMs.toFixed(1)} ms`;
  if (decodeMs !== undefined) el.metDecode.textContent = `${decodeMs.toFixed(1)} ms`;
  if (rtf && rtf > 0) {
    const xrt = 1.0 / rtf;
    el.metSpeed.textContent = `${xrt.toFixed(1)}× RT`;
  }
  if (mode) {
    el.metEngine.textContent = mode === "streaming" ? "Emformer O(1)" : "Offline/Win";
  }
}

async function startMic() {
  if (isRecording) return;
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    await audioCtx.audioWorklet.addModule("/audio_worklet.js");

    const source = audioCtx.createMediaStreamSource(micStream);
    workletNode = new AudioWorkletNode(audioCtx, "aria-mic-processor");
    source.connect(workletNode);

    const activeMode = engine.startLive({
      useLexicon: el.chkLexicon.checked,
      mode: el.selMode.value,
    });
    isRecording = true;
    el.statusDot.className = "logo-dot recording";
    el.btnMic.classList.add("recording");
    el.btnMicLabel.textContent = "Ferma Microfono";
    el.placeholder.hidden = true;
    el.partialText.textContent = activeMode === "streaming" ? "In ascolto (O(1) streaming)…" : "In ascolto…";
    el.compareBox.hidden = true;
    updateMetrics({ mode: activeMode });

    workletNode.port.onmessage = (evt) => {
      const { pcm, rms } = evt.data;
      pushRms(rms);
      if (!isRecording) return;
      liveQueue = liveQueue.then(async () => {
        if (!isRecording) return;
        const res = await engine.pushLiveAudio(pcm, rms);
        if (!res.updated) return;
        const nowStr = new Date().toLocaleTimeString("it-IT", { hour12: false });
        if (res.committed) {
          appendSegment(res.committed, `${nowStr} · ${res.mode === "streaming" ? "O(1)" : "mic"}`);
        }
        el.partialText.textContent = res.partial || "";
        updateMetrics(res);
      });
    };
  } catch (err) {
    alert(`Impossibile accedere al microfono: ${err.message}`);
  }
}

async function stopMic() {
  if (!isRecording) return;
  isRecording = false;
  el.statusDot.className = "logo-dot ready";
  el.btnMic.classList.remove("recording");
  el.btnMicLabel.textContent = "Avvia Microfono";

  if (workletNode) {
    workletNode.disconnect();
    workletNode = null;
  }
  if (micStream) {
    micStream.getTracks().forEach((t) => t.stop());
    micStream = null;
  }
  if (audioCtx) {
    await audioCtx.close();
    audioCtx = null;
  }

  await liveQueue;
  const final = await engine.stopLive();
  el.partialText.textContent = "";
  if (final.text) {
    const nowStr = new Date().toLocaleTimeString("it-IT", { hour12: false });
    appendSegment(final.text, `${nowStr} · ${final.mode === "streaming" ? "O(1) final" : "mic final"}`);
    if (el.chkLexicon.checked && final.greedyText && final.greedyText !== final.text) {
      el.compareBox.hidden = false;
      el.compareGreedy.textContent = final.greedyText;
    }
  }
  rmsHistory.fill(0);
  drawWave();
}

async function decodeAudioBytesTo16k(arrayBuffer) {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  try {
    const audioBuf = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const n = audioBuf.length;
    const mono = new Float32Array(n);
    const nCh = audioBuf.numberOfChannels;
    for (let c = 0; c < nCh; c++) {
      const ch = audioBuf.getChannelData(c);
      for (let i = 0; i < n; i++) mono[i] += ch[i] / nCh;
    }
    return resampleLinear(mono, audioBuf.sampleRate, SR);
  } finally {
    await ctx.close();
  }
}

async function transcribeBuffer(arrayBuffer, label, refText = null) {
  if (isRecording) await stopMic();
  el.placeholder.hidden = true;
  el.partialText.textContent = `Trascrizione di ${label}…`;
  try {
    const pcm16k = await decodeAudioBytesTo16k(arrayBuffer);
    const useStreaming = el.selMode.value === "streaming" && engine.hasStreaming;
    const res = useStreaming
      ? await engine._transcribeViaStreaming(pcm16k, { useLexicon: el.chkLexicon.checked })
      : await engine.transcribeOffline(pcm16k, { useLexicon: el.chkLexicon.checked });

    el.partialText.textContent = "";
    const meta = `${label} · ${res.audioSec.toFixed(1)}s · ${res.inferMs.toFixed(0)}ms (${(1 / Math.max(res.rtf, 1e-6)).toFixed(0)}× RT)`;
    appendSegment(res.text || "(vuoto)", meta, refText);
    updateMetrics({
      inferMs: res.inferMs,
      decodeMs: res.decodeMs,
      rtf: res.rtf,
      mode: useStreaming ? "streaming" : "windowed",
    });

    if (el.chkLexicon.checked && res.greedyText && res.greedyText !== res.text) {
      el.compareBox.hidden = false;
      el.compareGreedy.textContent = res.greedyText;
    } else {
      el.compareBox.hidden = true;
    }
  } catch (err) {
    el.partialText.textContent = "";
    alert(`Errore trascrizione ${label}: ${err.message}`);
  }
}

async function loadSamples() {
  try {
    const resp = await fetch("/samples/index.json");
    if (!resp.ok) return;
    const samples = await resp.json();
    if (!samples.length) return;
    el.samplesWrap.hidden = false;
    el.samplesList.innerHTML = "";
    for (const s of samples) {
      const btn = document.createElement("button");
      btn.className = "btn-sample";
      btn.textContent = `▶ ${s.label} (${s.seconds.toFixed(1)}s)`;
      btn.addEventListener("click", async () => {
        el.samplePlayer.src = s.url;
        el.samplePlayer.hidden = false;
        el.samplePlayer.play().catch(() => {});
        const audioResp = await fetch(s.url);
        const buf = await audioResp.arrayBuffer();
        await transcribeBuffer(buf, s.label, s.text);
      });
      el.samplesList.appendChild(btn);
    }
  } catch {
    // Optional samples
  }
}

async function bootstrap() {
  drawWave();
  try {
    const info = await engine.init("/model", (msg, pct) => {
      el.loaderText.textContent = msg;
      el.progressFill.style.width = `${pct}%`;
    });

    el.loaderBar.classList.add("hidden");
    el.statusDot.className = "logo-dot ready";
    el.btnMic.disabled = false;

    const sizeStr = info.streamMb ? `${info.streamMb} MB` : `${info.offlineMb} MB`;
    el.badgeModel.textContent = `${info.name} · ${sizeStr} int8`;
    el.badgeModel.className = "badge badge-accent";

    if (info.hasStreaming) {
      el.badgeMode.textContent = `Streaming O(1) · ${info.latencyMs} ms (${info.cacheKb} KB cache)`;
      el.badgeMode.className = "badge badge-accent";
      el.selMode.querySelector('option[value="streaming"]').disabled = false;
      el.metEngine.textContent = "Emformer O(1)";
    } else {
      el.badgeMode.textContent = "Modalità finestra / offline (v1)";
      el.metEngine.textContent = "Offline/Win";
    }

    if (info.lexiconWords > 0) {
      const orderTag = info.lexiconOrder >= 2 ? `2-gramma ${(info.lexiconBigrams / 1000).toFixed(0)}k` : `Lessico ${(info.lexiconWords / 1000).toFixed(0)}k`;
      const sizeTag = info.lexiconKb >= 1024 ? `${(info.lexiconKb / 1024).toFixed(1)} MB` : `${info.lexiconKb} KB`;
      el.badgeLexicon.textContent = `${orderTag} (${sizeTag})`;
      el.lexiconMeta.textContent = `(${info.lexiconOrder}-gram · ${sizeTag} gz)`;
    } else {
      el.badgeLexicon.textContent = "Solo Greedy";
      el.chkLexicon.checked = false;
      el.chkLexicon.disabled = true;
    }

    await loadSamples();
  } catch (err) {
    el.loaderText.textContent = `Errore inizializzazione: ${err.message}`;
    el.progressFill.style.background = "#f87171";
  }
}

el.btnMic.addEventListener("click", () => (isRecording ? stopMic() : startMic()));
el.chkLexicon.addEventListener("change", () => engine.setLiveUseLexicon(el.chkLexicon.checked));

el.dropzone.addEventListener("click", () => el.fileInput.click());
el.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  el.dropzone.classList.add("dragover");
});
el.dropzone.addEventListener("dragleave", () => el.dropzone.classList.remove("dragover"));
el.dropzone.addEventListener("drop", async (e) => {
  e.preventDefault();
  el.dropzone.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) await transcribeBuffer(await file.arrayBuffer(), file.name);
});
el.fileInput.addEventListener("change", async () => {
  const file = el.fileInput.files?.[0];
  if (file) await transcribeBuffer(await file.arrayBuffer(), file.name);
  el.fileInput.value = "";
});

el.btnCopy.addEventListener("click", () => {
  const lines = Array.from(el.segments.querySelectorAll(".segment > div:nth-child(2)")).map((d) => d.textContent);
  navigator.clipboard?.writeText(lines.join("\n"));
  el.btnCopy.textContent = "Copiato!";
  setTimeout(() => (el.btnCopy.textContent = "Copia"), 1200);
});

el.btnClear.addEventListener("click", () => {
  el.segments.innerHTML = "";
  el.partialText.textContent = "";
  el.compareBox.hidden = true;
  el.placeholder.hidden = false;
});

window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && document.activeElement?.tagName !== "SELECT" && document.activeElement?.tagName !== "INPUT") {
    e.preventDefault();
    if (!el.btnMic.disabled) {
      isRecording ? stopMic() : startMic();
    }
  }
});

bootstrap();
