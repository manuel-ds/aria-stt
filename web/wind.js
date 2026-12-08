// The air behind Aria-STT, the twin of Aria's wind: thin filaments drifting along a smooth, slowly changing
// flow field. Here it is your voice that moves them: loudness → speed and ink; while Aria-STT listens, the
// air is drawn gently towards the middle, like sound into an ear. The pointer stirs it.

// --- 3D simplex noise (Stefan Gustavson's algorithm, public domain) --------------------------
const GRAD = [[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
  [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1]];
const PERM = new Uint8Array(512);
{
  const p = Array.from({ length: 256 }, (_, i) => i);
  let s = 1337;
  for (let i = 255; i > 0; i--) {
    s = (s * 16807) % 2147483647;
    const j = s % (i + 1);
    [p[i], p[j]] = [p[j], p[i]];
  }
  for (let i = 0; i < 512; i++) PERM[i] = p[i & 255];
}
function noise3(x, y, z) {
  const F3 = 1 / 3, G3 = 1 / 6;
  const s = (x + y + z) * F3;
  const i = Math.floor(x + s), j = Math.floor(y + s), k = Math.floor(z + s);
  const t = (i + j + k) * G3;
  const x0 = x - i + t, y0 = y - j + t, z0 = z - k + t;
  let i1, j1, k1, i2, j2, k2;
  if (x0 >= y0) {
    if (y0 >= z0) { i1 = 1; j1 = 0; k1 = 0; i2 = 1; j2 = 1; k2 = 0; }
    else if (x0 >= z0) { i1 = 1; j1 = 0; k1 = 0; i2 = 1; j2 = 0; k2 = 1; }
    else { i1 = 0; j1 = 0; k1 = 1; i2 = 1; j2 = 0; k2 = 1; }
  } else if (y0 < z0) { i1 = 0; j1 = 0; k1 = 1; i2 = 0; j2 = 1; k2 = 1; }
  else if (x0 < z0) { i1 = 0; j1 = 1; k1 = 0; i2 = 0; j2 = 1; k2 = 1; }
  else { i1 = 0; j1 = 1; k1 = 0; i2 = 1; j2 = 1; k2 = 0; }
  const corners = [[x0, y0, z0, 0, 0, 0], [x0 - i1 + G3, y0 - j1 + G3, z0 - k1 + G3, i1, j1, k1],
    [x0 - i2 + 2 * G3, y0 - j2 + 2 * G3, z0 - k2 + 2 * G3, i2, j2, k2], [x0 - 1 + 0.5, y0 - 1 + 0.5, z0 - 1 + 0.5, 1, 1, 1]];
  const ii = i & 255, jj = j & 255, kk = k & 255;
  let n = 0;
  for (const [cx, cy, cz, di, dj, dk] of corners) {
    let tt = 0.6 - cx * cx - cy * cy - cz * cz;
    if (tt > 0) {
      const g = GRAD[PERM[ii + di + PERM[jj + dj + PERM[kk + dk]]] % 12];
      tt *= tt;
      n += tt * tt * (g[0] * cx + g[1] * cy + g[2] * cz);
    }
  }
  return 32 * n; // about -1 … 1
}

const INK = { light: [86, 98, 115], dark: [160, 171, 186] };
const VOICE = { light: [29, 58, 95], dark: [157, 187, 224] };

export class Wind {
  constructor(canvas, { reducedMotion = false } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.reduced = reducedMotion;
    this.amp = 0;
    this.ampTarget = 0;
    this.pull = 0;
    this.pullTarget = 0;
    this.pointer = { x: -1e4, y: -1e4, active: false };
    this.time = Math.random() * 100;
    this.running = false;
    this.visible = true;
    this.last = 0;
    this.resize();
    window.addEventListener("resize", () => this.resize());
    const host = canvas.parentElement;
    host.addEventListener("pointermove", (e) => {
      const r = canvas.getBoundingClientRect();
      this.pointer = { x: e.clientX - r.left, y: e.clientY - r.top, active: true };
    });
    host.addEventListener("pointerleave", () => { this.pointer.active = false; });
    new IntersectionObserver(([entry]) => {
      this.visible = entry.isIntersecting;
      if (this.visible) this.start();
    }).observe(canvas);
    document.addEventListener("visibilitychange", () => { if (!document.hidden) this.start(); });
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const { width, height } = this.canvas.getBoundingClientRect();
    this.w = Math.max(1, width);
    this.h = Math.max(1, height);
    this.canvas.width = Math.round(this.w * dpr);
    this.canvas.height = Math.round(this.h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const n = Math.round(Math.min(1500, Math.max(380, (this.w * this.h) / 1000)));
    this.n = n;
    this.x = new Float32Array(n);
    this.y = new Float32Array(n);
    this.life = new Float32Array(n);
    for (let i = 0; i < n; i++) this.spawn(i, true);
    if (this.reduced) this.still();
  }

  spawn(i, anywhere = false) {
    if (anywhere || Math.random() < 0.55) {
      this.x[i] = Math.random() * this.w;
      this.y[i] = Math.random() * this.h;
    } else {
      this.x[i] = -10 * Math.random();
      this.y[i] = Math.random() * this.h;
    }
    this.life[i] = 80 + Math.random() * 220;
  }

  /** How loud the voice is now, 0…1. */
  setLevel(amp) {
    this.ampTarget = Math.max(0, Math.min(1, amp));
  }

  /** While listening, the air is drawn towards the middle. */
  setListening(on) {
    this.pullTarget = on ? 1 : 0;
    this.start();
  }

  start() {
    if (this.running || this.reduced || !this.visible || document.hidden) return;
    this.running = true;
    this.last = performance.now();
    const loop = (now) => {
      if (!this.visible || document.hidden) { this.running = false; return; }
      const dt = Math.min(3, (now - this.last) / 16.67);
      this.last = now;
      this.step(dt);
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  step(dt) {
    const k = 1 - Math.pow(0.7, dt);
    this.amp += (this.ampTarget - this.amp) * k;
    this.pull += (this.pullTarget - this.pull) * (1 - Math.pow(0.96, dt));
    const amp = this.amp, pull = this.pull;

    const ctx = this.ctx;
    const dark = document.documentElement.dataset.theme === "dark";
    ctx.globalCompositeOperation = "destination-out";
    ctx.fillStyle = `rgba(0,0,0,${Math.min(0.25, 0.05 * dt * (1 + 1.6 * amp))})`;
    ctx.fillRect(0, 0, this.w, this.h);
    ctx.globalCompositeOperation = dark ? "lighter" : "source-over";

    this.time += 0.0016 * dt * (1 + 1.5 * amp);
    const scale = 0.0021, speed = 1.15 * (1 + 1.6 * amp), curl = Math.PI * 0.55 * (1 + 0.5 * amp);
    const P = this.pointer, R = 150, R2 = R * R;
    const cx = this.w / 2, cy = this.h / 2;
    const base = dark ? INK.dark : INK.light, voice = dark ? VOICE.dark : VOICE.light;
    const mix = Math.min(1, 0.3 * pull + 0.8 * amp);
    const rgb = base.map((c, i) => c + (voice[i] - c) * mix);
    const alpha = (dark ? 0.3 : 0.32) + 0.2 * amp;

    ctx.lineWidth = 1 + 0.35 * amp;
    ctx.strokeStyle = `rgba(${rgb[0] | 0},${rgb[1] | 0},${rgb[2] | 0},${alpha})`;
    ctx.beginPath();
    for (let i = 0; i < this.n; i++) {
      const x = this.x[i], y = this.y[i];
      const angle = noise3(x * scale, y * scale, this.time) * curl;
      let vx = Math.cos(angle) * speed;
      let vy = Math.sin(angle) * speed * 0.8;
      if (pull > 0.01) {
        // towards the middle, stronger far away and when the voice is loud
        const dx = cx - x, dy = cy - y, d = Math.hypot(dx, dy) + 1;
        const f = pull * (0.35 + 1.1 * amp) * Math.min(1, d / (0.5 * this.w));
        vx += (dx / d) * f;
        vy += (dy / d) * f;
      }
      if (P.active) {
        const dx = x - P.x, dy = y - P.y, d2 = dx * dx + dy * dy;
        if (d2 < R2 && d2 > 1) {
          const d = Math.sqrt(d2), f = (1 - d / R) * 3.2;
          vx += (-dy / d + 0.5 * dx / d) * f;
          vy += (dx / d + 0.5 * dy / d) * f;
        }
      }
      const nx = x + vx * dt, ny = y + vy * dt;
      ctx.moveTo(x, y);
      ctx.lineTo(nx, ny);
      this.x[i] = nx;
      this.y[i] = ny;
      this.life[i] -= dt;
      const nearMiddle = pull > 0.3 && Math.abs(nx - cx) < 40 && Math.abs(ny - cy) < 40;
      if (this.life[i] < 0 || nearMiddle || nx < -20 || nx > this.w + 20 || ny < -20 || ny > this.h + 20) this.spawn(i);
    }
    ctx.stroke();
    ctx.globalCompositeOperation = "source-over";
  }

  // prefers-reduced-motion: one still image of the filaments, no animation
  still() {
    this.ctx.clearRect(0, 0, this.w, this.h);
    for (let s = 0; s < 90; s++) this.step(1);
  }
}
