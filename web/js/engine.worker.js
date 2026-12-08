// Imported by engine-entry.js (a classic worker; see there).
// Song engine: runs Stable Audio 3 (small music model) in this Web Worker with LiteRT.js.
//
//   prompt -> SentencePiece -> T5Gemma body (+ embedding rows fetched by Range)
//          -> DiT, 120 s window, chained continuation passes for longer songs
//          -> SAME-S decoder -> 16-bit WAV
//
// Models are assembled from Stability's official files using the recipes in ../models (see
// web/tools/build_recipes.py) and kept in Cache Storage. The page starts one worker per job
// and terminates it afterwards, which returns the 2 GB WASM heap to the browser.
//
// Messages in:  {type: "generate", job}   job = {prompt, duration, seed, extend?}
//               {type: "prefetch"}        download + cache the models only
// Messages out: {type: "progress", stage, frac, detail} | {type: "done", ...} | {type: "error", message}
import { LITERT_ESM, litertWasmBase } from "./config.js";
import { SentencePieceBPE } from "./tokenizer.js";

const trace = (m) => { if (self.SA3_TRACE) console.log(`[engine] ${m}`); }; // set self.SA3_TRACE = true to debug
trace("importing LiteRT.js");
const { loadAndCompile, loadLiteRt, Tensor } = await import(LITERT_ESM);
trace("LiteRT.js imported");

const SR = 44100, SPL = 4096, FPS = SR / SPL;
const LATENT_CH = 256, COND_TOKENS = 256, COND_DIM = 768, MEM = 64;
const WINDOW = 1292, WINDOW_S = 120; // DiT rung: 120 s
const CONTEXT_S = 60, KEEP_S = 90, OUTRO_S = 30;
const STEPS = 8, DEC_TRIM = 16, STITCH_TRIM = 8;
const CACHE = "sa3-models-v1", ROW_CACHE = "sa3-t5rows-v1";
const CHUNK = 16 << 20, PARALLEL = 4;
const MODEL_NAMES = ["t5", "dit", "dec"];

const here = (p) => new URL(p, import.meta.url).href;
const now = () => performance.now();
const frames = (sec) => Math.round(sec * FPS);
const tLat = (sec) => Math.max(1, Math.ceil(sec * FPS));
let progress = () => {};

// ---------------------------------------------------------------- model download + cache
async function recipe(name) {
  const r = await fetch(here(`../models/${name}.json`));
  if (!r.ok) throw new Error(`missing recipe ${name}`);
  return r.json();
}

async function cachedBytes(cacheName, key) {
  const cache = await caches.open(cacheName);
  const hit = await cache.match(key);
  return hit ? new Uint8Array(await hit.arrayBuffer()) : null;
}

async function fetchRange(url, start, length, tries = 4) {
  for (let attempt = 1; ; attempt++) {
    try {
      const r = await fetch(url, { headers: { Range: `bytes=${start}-${start + length - 1}` } });
      if (r.status !== 206) throw new Error(`HTTP ${r.status}`);
      const buf = new Uint8Array(await r.arrayBuffer());
      if (buf.length !== length) throw new Error(`short read ${buf.length}/${length}`);
      return { buf, finalUrl: r.url };
    } catch (e) {
      if (attempt >= tries) throw new Error(`download failed (${e.message})`);
      await new Promise((res) => setTimeout(res, 1000 * 2 ** attempt));
    }
  }
}

async function hex(bytes) {
  const d = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return [...d].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// Total bytes still to download for the models (0 when all are cached).
async function missingBytes() {
  let total = 0;
  const cache = await caches.open(CACHE);
  for (const name of MODEL_NAMES) {
    const r = await recipe(name);
    if (!(await cache.match(`${name}-${r.sha256}`))) total += r.size;
  }
  return total;
}

async function assemble(r, onBytes) {
  const out = new Uint8Array(r.size);
  const header = new Uint8Array(await (await fetch(here(`../models/${r.header}`))).arrayBuffer());
  out.set(header, 0);
  onBytes(header.length);
  const jobs = [];
  for (const [src, len, dst] of r.segments)
    for (let o = 0; o < len; o += CHUNK) jobs.push([src + o, Math.min(CHUNK, len - o), dst + o]);
  let url = r.source, next = 0;
  const worker = async () => {
    while (next < jobs.length) {
      const [src, len, dst] = jobs[next++];
      const { buf, finalUrl } = await fetchRange(url, src, len);
      url = finalUrl; // reuse the CDN location the Hub redirected to
      out.set(buf, dst);
      onBytes(len);
    }
  };
  await Promise.all(Array.from({ length: PARALLEL }, worker));
  if ((await hex(out)) !== r.sha256) throw new Error(`${r.name}: checksum mismatch after download`);
  return out;
}

async function ensureModels() {
  const recipes = await Promise.all(MODEL_NAMES.map(recipe));
  const cache = await caches.open(CACHE);
  const todo = [];
  for (const r of recipes) if (!(await cache.match(`${r.name}-${r.sha256}`))) todo.push(r);
  if (!todo.length) return recipes;
  const total = todo.reduce((s, r) => s + r.size, 0);
  let done = 0;
  try { await navigator.storage?.persist?.(); } catch { /* best effort */ }
  for (const r of todo) {
    const bytes = await assemble(r, (n) => {
      done += n;
      progress("download", done / total, `${(done / 2 ** 20).toFixed(0)} / ${(total / 2 ** 20).toFixed(0)} MB`);
    });
    try {
      await cache.put(`${r.name}-${r.sha256}`, new Response(bytes));
    } catch (e) {
      // Out of storage quota (or a private window): keep this job going from memory; the
      // page tells the user the models will download again next time.
      inMemory.set(r.name, bytes);
      self.postMessage({ type: "warning", message: `Couldn't save the ${r.name} model on this device (${e.message}). It will download again next time.` });
    }
  }
  // drop files from older recipe versions
  const keep = new Set(recipes.map((r) => `${r.name}-${r.sha256}`));
  for (const req of await cache.keys()) if (!keep.has(new URL(req.url).pathname.split("/").pop())) await cache.delete(req);
  return recipes;
}

const inMemory = new Map(); // models that couldn't be cached (quota), for this job only

async function compileModel(r) {
  const bytes = inMemory.get(r.name) || (await cachedBytes(CACHE, `${r.name}-${r.sha256}`));
  if (!bytes) throw new Error(`${r.name} not cached`);
  const threads = Math.max(1, Math.min(8, navigator.hardwareConcurrency || 4));
  const opts = { accelerator: "wasm" };
  if (self.crossOriginIsolated) opts.cpuOptions = { numThreads: threads };
  return loadAndCompile(bytes, opts);
}

// ---------------------------------------------------------------- tensors
async function runSig(model, sig, inputs) {
  const out = await model.run(sig, inputs);
  const tensors = Object.values(out);
  const arr = tensors[0].toTypedArray().slice();
  for (const t of tensors) t.delete();
  return arr;
}

function padLen(src, ch, L, R) {
  if (L === R) return src;
  const out = new Float32Array(ch * R);
  for (let c = 0; c < ch; c++) out.set(src.subarray(c * L, c * L + L), c * R);
  return out;
}

function sliceFrames(lat, Ltot, start, end) {
  const n = end - start, out = new Float32Array(LATENT_CH * n);
  for (let c = 0; c < LATENT_CH; c++) out.set(lat.subarray(c * Ltot + start, c * Ltot + end), c * n);
  return out;
}

function concatFrames(a, La, b, Lb) {
  const out = new Float32Array(LATENT_CH * (La + Lb));
  for (let c = 0; c < LATENT_CH; c++) {
    out.set(a.subarray(c * La, c * La + La), c * (La + Lb));
    out.set(b.subarray(c * Lb, c * Lb + Lb), c * (La + Lb) + La);
  }
  return out;
}

// ---------------------------------------------------------------- T5
function fp16ToFloat32(u16) {
  if (typeof Float16Array !== "undefined") return Float32Array.from(new Float16Array(u16.buffer, u16.byteOffset, u16.length));
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    out[i] = e === 0 ? s * 2 ** -14 * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + f / 1024);
  }
  return out;
}

async function embeddingRows(t5r, ids) {
  const { offset, dim } = t5r.embedding, rowBytes = dim * 2;
  const cache = await caches.open(ROW_CACHE);
  const rows = new Map();
  let url = t5r.source;
  await Promise.all([...new Set(ids)].map(async (id) => {
    const key = `row-${t5r.sha256.slice(0, 12)}-${id}`;
    let bytes = await cachedBytes(ROW_CACHE, key);
    if (!bytes) {
      const got = await fetchRange(url, offset + id * rowBytes, rowBytes);
      bytes = got.buf;
      url = got.finalUrl;
      await cache.put(key, new Response(bytes));
    }
    rows.set(id, fp16ToFloat32(new Uint16Array(bytes.buffer, bytes.byteOffset, dim)));
  }));
  const embeds = new Float32Array(ids.length * dim);
  ids.forEach((id, i) => embeds.set(rows.get(id), i * dim));
  return embeds;
}

let tokenizer = null;
async function encodePrompt(t5r, prompt) {
  if (!tokenizer) {
    const r = await fetch(here("../../optimized/tflite/models/tokenizer.model"));
    tokenizer = new SentencePieceBPE(new Uint8Array(await r.arrayBuffer()));
  }
  const { ids, mask } = tokenizer.encodePadded(prompt, COND_TOKENS);
  const embeds = await embeddingRows(t5r, [...ids]);
  const model = await compileModel(t5r);
  const inputs = {};
  const owned = [new Tensor(embeds, [1, COND_TOKENS, COND_DIM]), new Tensor(mask, [1, COND_TOKENS])];
  for (const d of model.getInputDetails()) inputs[d.name] = d.dtype === "float32" ? owned[0] : owned[1];
  const out = await model.run(inputs);
  const tensors = Object.values(out);
  const hidden = tensors[0].toTypedArray().slice();
  for (const t of [...owned, ...tensors]) t.delete();
  model.delete();
  return { hidden, mask: Float32Array.from(mask) };
}

// ---------------------------------------------------------------- DiT
class DiT {
  static async create(r) {
    const self = new DiT();
    self.model = await compileModel(r);
    const sigs = self.model.signatures;
    self.R = Math.max(...Object.keys(sigs).filter((k) => /^s\d+$/.test(k)).map((k) => Number(k.slice(1))));
    self.sig = `s${self.R}`;
    self.gcNames = sigs.gcond.getInputDetails().map((d) => d.name); // [seconds, t]
    self.slots = {};
    for (const d of sigs[self.sig].getInputDetails()) {
      const s = [...d.shape];
      if (s.length === 4) self.slots.am = d.name;
      else if (s.length === 2 && s[1] === COND_TOKENS) self.slots.t5m = d.name;
      else if (s.length === 2) { self.slots.gc = d.name; self.gce = s[1]; }
      else if (s.length === 3 && s[1] === 257) self.slots.lac = d.name;
      else if (s.length === 3 && s[2] === COND_DIM) self.slots.t5h = d.name;
      else if (s.length === 3 && s[1] === LATENT_CH) self.slots.x = d.name;
      else if (s.length === 1) self.slots.sec = d.name;
    }
    return self;
  }

  // L real frames of the R-frame rung; lac = [257, L] (keep mask + kept latents) or null
  bind(L, seconds, t5, lac) {
    const R = this.R;
    this.L = L;
    this.seconds = seconds;
    const am = new Float32Array(MEM + R);
    for (let i = MEM + L; i < MEM + R; i++) am[i] = -1e9;
    this.fixed = {
      t5h: [t5.hidden, [1, COND_TOKENS, COND_DIM]],
      t5m: [t5.mask, [1, COND_TOKENS]],
      sec: [new Float32Array([seconds]), [1]],
      lac: [lac ? padLen(lac, 257, L, R) : new Float32Array(257 * R), [1, 257, R]],
      am: [am, [1, 1, 1, MEM + R]],
    };
  }

  async forward(x, t) {
    const sec = new Tensor(new Float32Array([this.seconds]), [1]);
    const tt = new Tensor(new Float32Array([t]), [1]);
    const gc = await runSig(this.model, "gcond", { [this.gcNames[0]]: sec, [this.gcNames[1]]: tt });
    sec.delete(); tt.delete();
    const inputs = {}, owned = [];
    const add = (slot, data, shape) => { const ten = new Tensor(data, shape); owned.push(ten); inputs[this.slots[slot]] = ten; };
    for (const [slot, [data, shape]] of Object.entries(this.fixed)) add(slot, data, shape);
    add("x", padLen(x, LATENT_CH, this.L, this.R), [1, LATENT_CH, this.R]);
    add("gc", gc, [1, this.gce]);
    const v = await runSig(this.model, this.sig, inputs);
    for (const ten of owned) ten.delete();
    return this.L === this.R ? v : sliceFrames(v, this.R, 0, this.L);
  }
}

function schedule(steps) {
  const f = Math.fround, out = new Float32Array(steps + 1);
  for (let i = 0; i <= steps; i++) {
    const t = f(1 - i / steps), logsnr = f(2.0 - f(t * f(8.2)));
    out[i] = t <= 0 ? 0 : t >= 1 ? 1 : f(1 / f(1 + f(Math.exp(logsnr))));
  }
  out[0] = 1;
  return out;
}

function gaussian(seed) { // xoshiro128** + Box-Muller
  let a = seed >>> 0 || 1, b = 0x9e3779b9, c = 0x243f6a88, d = 0xb7e15162;
  const next = () => {
    const r = Math.imul(Math.imul(b, 5) << 7 | Math.imul(b, 5) >>> 25, 9) >>> 0, t = b << 9;
    c ^= a; d ^= b; b ^= c; a ^= d; c ^= t; d = d << 11 | d >>> 21;
    return (r + 0.5) / 4294967296;
  };
  for (let i = 0; i < 16; i++) next();
  let spare = null;
  return () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    const u = next(), v = next(), m = Math.sqrt(-2 * Math.log(u));
    spare = m * Math.sin(2 * Math.PI * v);
    return m * Math.cos(2 * Math.PI * v);
  };
}

// one rectified-flow pingpong render of L frames; paste = {init, keep} for continuation
async function render(dit, L, seed, paste, onStep) {
  const f = Math.fround, sig = schedule(STEPS), n = LATENT_CH * L, rnd = gaussian(seed);
  let x = new Float32Array(n);
  for (let j = 0; j < n; j++) x[j] = rnd();
  for (let i = 0; i < STEPS; i++) {
    const tc = f(sig[i]), tn = f(sig[i + 1]);
    const v = await dit.forward(x, tc);
    const renoise = i < STEPS - 1 && tn > 0, next = new Float32Array(n);
    for (let j = 0; j < n; j++) {
      const den = f(x[j] - f(tc * v[j]));
      next[j] = renoise ? f(f(f(1 - tn) * den) + f(tn * rnd())) : den;
    }
    if (paste) for (let c = 0; c < LATENT_CH; c++) for (let k = 0; k < L; k++) {
      if (paste.keep[k]) next[c * L + k] = paste.init[c * L + k];
    }
    x = next;
    onStep(i + 1);
  }
  return x;
}

// Plan the DiT windows that take a song from `len` to `total` frames. Each window is at most
// WINDOW frames (120 s). The model writes an ending at the end of every window, so:
//   - intermediate windows keep CONTEXT_S of existing music as context, and only the first
//     KEEP_S - CONTEXT_S (30 s) of new music; the rest, including their ending, is discarded;
//   - the final window ends exactly at `total` and is conditioned on its own length, so the
//     song's ending lands at the end.
export function plan(len, total) {
  const C = frames(CONTEXT_S), K = frames(KEEP_S), out = [];
  if (len === 0 && total <= WINDOW) return [{ start: 0, L: total, keepTo: total, final: true }];
  while (len < total) {
    if (len === 0) { out.push({ start: 0, L: WINDOW, keepTo: K }); len = K; continue; }
    const start = Math.max(0, len - C);
    if (start + WINDOW >= total) {
      const s0 = Math.max(0, total - WINDOW);
      out.push({ start: s0, L: total - s0, keepTo: total - s0, final: true });
      len = total;
    } else {
      out.push({ start, L: WINDOW, keepTo: len - start + (K - C) });
      len += K - C;
    }
  }
  return out;
}

async function compose(dit, t5, prior, priorLen, total, seed) {
  let song = prior, len = priorLen;
  const passes = plan(len, total);
  for (let p = 0; p < passes.length; p++) {
    const { start, L, keepTo } = passes[p];
    const tick = (s) => progress("compose", (p + s / STEPS) / passes.length, `pass ${p + 1}/${passes.length}`);
    const nCtx = len - start; // frames of existing music this window keeps as context
    let lac = null, paste = null;
    if (nCtx > 0) {
      const keep = new Uint8Array(L).fill(1, 0, nCtx);
      const init = new Float32Array(LATENT_CH * L);
      for (let c = 0; c < LATENT_CH; c++) init.set(song.subarray(c * len + start, c * len + len), c * L);
      lac = new Float32Array(257 * L);
      lac.fill(1, 0, nCtx);
      lac.set(init, L);
      paste = { init, keep };
    }
    dit.bind(L, L === WINDOW ? WINDOW_S : L / FPS, t5, lac);
    const lat = await render(dit, L, seed + p, paste, tick);
    const fresh = sliceFrames(lat, L, nCtx, keepTo);
    song = len ? concatFrames(song, len, fresh, keepTo - nCtx) : fresh;
    len += keepTo - nCtx;
  }
  return song;
}

// ---------------------------------------------------------------- decoder
async function decode(r, lat, L) {
  const model = await compileModel(r);
  const sizes = Object.keys(model.signatures).filter((k) => /^s\d+$/.test(k)).map((k) => Number(k.slice(1)));
  const C = Math.max(...sizes), S = SPL;
  let src = lat, n = L;
  if (n % 2) { src = concatFrames(lat, L, sliceFrames(lat, L, L - 1, L), 1); n += 1; } // SAME-S wants even L
  const inName = model.signatures[`s${C}`].getInputDetails()[0].name;
  const out = new Float32Array(2 * n * S);
  const starts = [];
  if (n <= C) starts.push(0);
  else {
    for (let s = 0; s < n - C; s += C - 2 * DEC_TRIM) starts.push(s);
    if (starts.at(-1) !== n - C) starts.push(n - C);
  }
  for (let k = 0; k < starts.length; k++) {
    const st = starts[k], m = Math.min(C, n - st), win = new Float32Array(LATENT_CH * C);
    for (let c = 0; c < LATENT_CH; c++) {
      const row = src.subarray(c * n + st, c * n + st + m);
      win.set(row, c * C);
      win.fill(row[m - 1], c * C + m, c * C + C);
    }
    const ten = new Tensor(win, [1, LATENT_CH, C]);
    const y = await runSig(model, `s${C}`, { [inName]: ten });
    ten.delete();
    const lo = n <= C || k === 0 ? 0 : STITCH_TRIM, hi = n <= C ? n : st + C >= n ? C : C - STITCH_TRIM;
    for (let ch = 0; ch < 2; ch++) out.set(y.subarray(ch * C * S + lo * S, ch * C * S + hi * S), ch * n * S + (st + lo) * S);
    progress("render", (k + 1) / starts.length, `${k + 1}/${starts.length}`);
  }
  model.delete();
  return { audio: out, samplesPerChannel: n * S };
}

function wavBlob(planar, perCh, nSamples) {
  const data = new DataView(new ArrayBuffer(44 + nSamples * 4));
  const w = (o, s) => [...s].forEach((ch, i) => data.setUint8(o + i, ch.charCodeAt(0)));
  w(0, "RIFF"); data.setUint32(4, 36 + nSamples * 4, true); w(8, "WAVE"); w(12, "fmt ");
  data.setUint32(16, 16, true); data.setUint16(20, 1, true); data.setUint16(22, 2, true);
  data.setUint32(24, SR, true); data.setUint32(28, SR * 4, true); data.setUint16(32, 4, true);
  data.setUint16(34, 16, true); w(36, "data"); data.setUint32(40, nSamples * 4, true);
  for (let i = 0; i < nSamples; i++) for (let c = 0; c < 2; c++) {
    const v = Math.max(-1, Math.min(1, planar[c * perCh + i]));
    data.setInt16(44 + (i * 2 + c) * 2, Math.round(v * 32767), true);
  }
  return new Blob([data], { type: "audio/wav" });
}

// ---------------------------------------------------------------- jobs
async function generate(job) {
  const timings = {}, t0 = now();
  trace("ensureModels");
  const [t5r, ditR, decR] = await ensureModels();
  timings.download_ms = now() - t0;
  // In a worker, Emscripten resolves the .wasm against the worker's own URL; point it at the
  // LiteRT files instead. LiteRT's loader hands a pre-set self.Module to the Emscripten factory.
  // (Thread workers start from engine-entry.js, which hands them the threaded glue.)
  const base = litertWasmBase();
  self.Module = { locateFile: (file) => base + file };
  trace(`loadLiteRt ${base} threads=${self.crossOriginIsolated}`);
  await loadLiteRt(base, self.crossOriginIsolated ? { threads: true } : {});
  trace("loadLiteRt done");

  let t1 = now();
  progress("prompt", 0, "reading your prompt");
  const t5 = job.extend && !job.prompt ? job.extend.t5 : await encodePrompt(t5r, job.prompt);
  timings.prompt_ms = now() - t1;

  t1 = now();
  progress("compose", 0, "loading");
  const dit = await DiT.create(ditR);
  let prior = null, priorLen = 0, total = tLat(job.duration);
  if (job.extend) {
    // Drop the old ending (up to OUTRO_S, at most a fifth of the song) before continuing.
    const { latents, frames: n } = job.extend;
    priorLen = n - Math.min(frames(OUTRO_S), Math.floor(n / 5));
    prior = sliceFrames(latents, n, 0, priorLen);
  }
  const song = await compose(dit, t5, prior, priorLen, total, job.seed);
  dit.model.delete();
  timings.compose_ms = now() - t1;

  t1 = now();
  progress("render", 0, "rendering audio");
  const { audio, samplesPerChannel } = await decode(decR, song, total);
  timings.render_ms = now() - t1;
  const nSamples = Math.round(job.duration * SR);
  const wav = wavBlob(audio, samplesPerChannel, nSamples);
  let peak = 0;
  for (let i = 0; i < audio.length; i += 97) peak = Math.max(peak, Math.abs(audio[i]));
  timings.total_ms = now() - t0;
  return {
    wav, peak, timings, frames: total, latents: song, t5,
    threads: self.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1,
  };
}

self.onmessage = async ({ data }) => {
  progress = (stage, frac, detail) => self.postMessage({ type: "progress", stage, frac, detail });
  try {
    if (data.type === "prefetch") { await ensureModels(); self.postMessage({ type: "done" }); }
    else if (data.type === "missing") self.postMessage({ type: "done", bytes: await missingBytes() });
    else if (data.type === "generate") {
      const out = await generate(data.job);
      self.postMessage({ type: "done", ...out }, [out.latents.buffer]);
    }
  } catch (e) {
    self.postMessage({ type: "error", message: String(e?.message || e), stack: String(e?.stack || "") });
  }
};
self.postMessage({ type: "ready" });
