// SA3 Studio: instrumental song maker running Stable Audio 3 in the browser.
// UI + job queue. Generation happens in a worker (engine-entry.js), one job at a time.
import { ensureIsolation } from "./coi.js";
import { drawCover } from "./cover.js";
import { songs } from "./store.js";

const $ = (sel) => document.querySelector(sel);
const engineUrl = new URL("./engine-entry.js", import.meta.url);
const mp3Url = new URL("./mp3.worker.js", import.meta.url);
const MAX_SECONDS = 360;

// ------------------------------------------------------------------ styles & examples
const STYLE_GROUPS = {
  Genre: ["Lo-fi hip hop", "House", "Synthwave", "Cinematic", "Indie rock", "Pop", "Jazz", "Ambient", "Funk", "Drum and bass", "Techno", "Trap", "Orchestral", "Bossa nova"],
  Mood: ["Uplifting", "Dreamy", "Dark", "Chill", "Energetic", "Melancholic", "Epic", "Playful"],
  Sound: ["Piano", "Acoustic guitar", "Electric guitar", "Synth lead", "808 bass", "Strings", "Brass", "Vinyl crackle"],
  Tempo: ["70 BPM", "90 BPM", "110 BPM", "124 BPM", "140 BPM", "174 BPM"],
};
const EXAMPLES = [
  "A triumphant UK bass-flavoured tech-house tune with a pumping four-to-the-floor kick, syncopated 808 bass and gliding emotional synth leads that build to a euphoric gospel house piano drop",
  "A quirky alternative pop instrumental with the vibe of a long car journey with friends: catchy synth bass, tight acoustic drums, dreamy colourful synths and subtle indie guitars",
  "A funky hip hop instrumental with live instrumentation and the vibe of a 70s TV theme: rhythm guitar, flanged lead guitar, close-mic'd electric piano and swinging old-school drums",
  "A cinematic outlaw country instrumental with blues pedal steel guitar, rustic mandolin, call-and-response fiddle and a tape-driven rattly drum kit",
  "Warm lo-fi hip hop beat with dusty drums, mellow Rhodes chords and vinyl crackle",
  "Euphoric festival house anthem with big piano chords, a rolling bassline and hands-in-the-air synth stabs",
  "Dark, slow-building cinematic score with deep taiko drums, low brass and tense strings",
];

// ------------------------------------------------------------------ helpers
const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
function toast(msg, ms = 3500) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.remove("show"), ms);
}
function titleFrom(description, styles) {
  const words = (description || styles.join(" ")).replace(/[^\p{L}\p{N}' -]/gu, " ").split(/\s+/)
    .filter((w) => w && !/^(a|an|the|with|and|of|in|on|for|to|that|is|by|bpm)$/i.test(w));
  const t = words.slice(0, 4).map((w) => w[0].toUpperCase() + w.slice(1).toLowerCase()).join(" ");
  return t || "Untitled";
}
function promptOf(song) { return [song.description, ...song.styles].filter(Boolean).join(", "); }
function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
const safeName = (s) => s.replace(/[^\p{L}\p{N} _-]/gu, "").trim().replace(/\s+/g, "_") || "song";
const b64 = { enc: (o) => btoa(unescape(encodeURIComponent(JSON.stringify(o)))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, ""),
  dec: (s) => JSON.parse(decodeURIComponent(escape(atob(s.replace(/-/g, "+").replace(/_/g, "/"))))) };

// ------------------------------------------------------------------ create form
const form = { styles: new Set(), seconds: 180 };

function renderChips() {
  const box = $("#chips");
  for (const [group, items] of Object.entries(STYLE_GROUPS)) {
    const g = document.createElement("div");
    g.className = "chip-group";
    g.textContent = group;
    box.append(g);
    for (const name of items) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chip";
      b.textContent = name;
      b.setAttribute("aria-pressed", "false");
      b.onclick = () => {
        form.styles.has(name) ? form.styles.delete(name) : form.styles.add(name);
        b.setAttribute("aria-pressed", String(form.styles.has(name)));
      };
      box.append(b);
    }
  }
}

function setLength(sec) {
  form.seconds = sec;
  for (const b of $("#length").children) b.setAttribute("aria-checked", String(Number(b.dataset.sec) === sec));
  updateEta();
}

function fillForm({ description = "", styles = [], seconds = 180, seed = "" }) {
  $("#description").value = description;
  form.styles = new Set(styles);
  for (const b of document.querySelectorAll(".chip")) b.setAttribute("aria-pressed", String(form.styles.has(b.textContent)));
  setLength(seconds);
  $("#seed").value = seed;
}

// ------------------------------------------------------------------ speed estimate
function speed() { try { return JSON.parse(localStorage.getItem("sa3-speed") || "null"); } catch { return null; } }
function updateEta() {
  const s = speed();
  $("#eta").textContent = s
    ? `About ${Math.max(1, Math.round((s.msPerSec * form.seconds) / 60000))} min on this device. Keep this tab open.`
    : "Your first song also downloads the model once. Keep this tab open.";
}

// ------------------------------------------------------------------ library + queue
const live = new Map(); // id -> {text, frac} for songs being made
let queue = [], running = null;

async function renderLibrary() {
  const list = await songs.all();
  $("#lib-count").textContent = list.length;
  $("#empty").hidden = list.length > 0;
  const ul = $("#songs");
  ul.replaceChildren(...list.map(songRow));
  $("#queue-note").textContent = queue.length ? `${queue.length} waiting` : "";
}

function songRow(song) {
  const li = document.createElement("li");
  li.className = "song" + (player.id === song.id ? " is-playing" : "");
  li.dataset.id = song.id;
  const cover = document.createElement("canvas");
  cover.width = cover.height = 112;
  cover.className = "cover";
  drawCover(cover, `${song.seed}-${song.title}`);
  cover.title = "Play";
  cover.onclick = () => song.status === "ready" && play(song);
  const meta = document.createElement("div");
  meta.className = "song-meta";
  meta.innerHTML = `<div class="song-title"></div><div class="song-sub"></div>`;
  meta.querySelector(".song-title").textContent = song.title;
  meta.querySelector(".song-sub").textContent = `${fmt(song.duration)} · ${promptOf(song)}`;
  if (song.status !== "ready") {
    const st = document.createElement("div");
    st.className = "status" + (song.status === "failed" ? " err" : "");
    const l = live.get(song.id);
    st.textContent = song.status === "failed" ? `Failed: ${song.error || "interrupted"}` : l ? l.text : "Waiting…";
    meta.append(st);
    if (l) { const bar = document.createElement("div"); bar.className = "bar"; bar.innerHTML = `<i style="width:${(l.frac * 100).toFixed(1)}%"></i>`; meta.append(bar); }
  }
  const actions = document.createElement("div");
  actions.className = "song-actions";
  if (song.status === "ready") actions.append(iconButton("▶", "Play", () => play(song)));
  actions.append(menu(song));
  li.append(cover, meta, actions);
  return li;
}

function iconButton(text, label, fn) {
  const b = document.createElement("button");
  b.className = "icon-btn";
  b.textContent = text;
  b.setAttribute("aria-label", label);
  b.title = label;
  b.onclick = fn;
  return b;
}

function menu(song) {
  const wrap = document.createElement("div");
  wrap.className = "menu";
  const btn = iconButton("⋯", "More", (e) => {
    e.stopPropagation();
    const open = wrap.querySelector(".menu-list");
    document.querySelectorAll(".menu-list").forEach((m) => m.remove());
    if (open) return;
    const list = document.createElement("div");
    list.className = "menu-list";
    const item = (label, fn, cls = "") => { const b = document.createElement("button"); b.textContent = label; b.className = cls; b.onclick = () => { list.remove(); fn(); }; list.append(b); };
    if (song.status === "ready") {
      item("Share", () => share(song));
      item("Download MP3", () => exportMp3(song).then((m) => m && download(m, `${safeName(song.title)}.mp3`)));
      item("Download WAV", () => download(song.wav, `${safeName(song.title)}.wav`));
      if (song.duration + 60 <= MAX_SECONDS) item("Extend +1:00", () => extend(song));
      item("Rename", () => rename(song));
    }
    if (song.status === "failed") item("Try again", () => retry(song));
    item("Reuse prompt", () => { fillForm({ description: song.description, styles: song.styles, seconds: Math.min(180, song.duration) }); showTab("create"); });
    item("Copy recipe link", () => copyRecipe(song));
    item("Delete", () => remove(song), "danger");
    wrap.append(list);
  });
  wrap.append(btn);
  return wrap;
}
document.addEventListener("click", () => document.querySelectorAll(".menu-list").forEach((m) => m.remove()));

async function enqueue(song, job) {
  await songs.put(song);
  queue.push({ id: song.id, job });
  renderLibrary();
  pump();
}

async function create() {
  const description = $("#description").value.trim();
  const styles = [...form.styles];
  if (!description && !styles.length) { toast("Describe your song or pick a style first."); return; }
  const seedIn = $("#seed").value.trim();
  const seed = seedIn ? Number(seedIn) >>> 0 : Math.floor(Math.random() * 2 ** 31);
  const song = {
    id: crypto.randomUUID(), title: titleFrom(description, styles), description, styles,
    duration: form.seconds, seed, createdAt: Date.now(), status: "queued",
  };
  await enqueue(song, { prompt: promptOf(song), duration: song.duration, seed });
  showTab("library");
  toast(running ? "Added to the queue." : "Making your song…");
}

async function extend(parent) {
  const song = {
    id: crypto.randomUUID(), title: `${parent.title} (extended)`, description: parent.description, styles: parent.styles,
    duration: parent.duration + 60, seed: parent.seed + 1000, createdAt: Date.now(), status: "queued", parentId: parent.id,
  };
  await enqueue(song, { duration: song.duration, seed: song.seed, extend: { latents: new Float32Array(parent.latents), frames: parent.frames, t5: parent.t5 } });
  toast("Extending by one minute…");
}

async function retry(song) {
  song.status = "queued";
  delete song.error;
  const parent = song.parentId ? await songs.get(song.parentId) : null;
  const job = parent
    ? { duration: song.duration, seed: song.seed, extend: { latents: new Float32Array(parent.latents), frames: parent.frames, t5: parent.t5 } }
    : { prompt: promptOf(song), duration: song.duration, seed: song.seed };
  await enqueue(song, job);
}

let wakeLock = null;
async function holdWake(on) {
  try {
    if (on && !wakeLock && navigator.wakeLock) { wakeLock = await navigator.wakeLock.request("screen"); wakeLock.onrelease = () => { wakeLock = null; }; }
    if (!on && wakeLock) { await wakeLock.release(); wakeLock = null; }
  } catch { /* not allowed (e.g. battery saver) */ }
}
document.addEventListener("visibilitychange", () => { if (running && document.visibilityState === "visible") holdWake(true); });

function runEngine(message, onProgress) {
  return new Promise((resolve, reject) => {
    const w = new Worker(engineUrl);
    w.onerror = (e) => { w.terminate(); reject(new Error(e.message || "engine crashed")); };
    w.onmessage = ({ data }) => {
      if (data.type === "ready") w.postMessage(message);
      else if (data.type === "progress") onProgress?.(data);
      else if (data.type === "warning") toast(data.message, 6000);
      else if (data.type === "error") { w.terminate(); reject(new Error(data.message)); }
      else if (data.type === "done") { w.terminate(); resolve(data); }
    };
  });
}

const STAGE = {
  download: (d) => `Downloading the model (one time) · ${d.detail}`,
  prompt: () => "Reading your prompt",
  compose: (d) => `Composing · ${d.detail || ""} · ${Math.round(d.frac * 100)}%`,
  render: (d) => `Rendering audio · ${Math.round(d.frac * 100)}%`,
};
const overall = (d) => (d.stage === "download" ? d.frac : d.stage === "compose" ? 0.05 + 0.85 * d.frac : d.stage === "render" ? 0.9 + 0.1 * d.frac : 0.03);

async function pump() {
  if (running || !queue.length) return;
  running = queue.shift();
  const { id, job } = running;
  const song = await songs.get(id);
  if (!song) { running = null; return pump(); }
  song.status = "generating";
  await songs.put(song);
  holdWake(true);
  let lastPaint = 0;
  try {
    const out = await runEngine({ type: "generate", job: { ...job, threads: navigator.hardwareConcurrency } }, (d) => {
      live.set(id, { text: (STAGE[d.stage] || (() => d.stage))(d), frac: overall(d) });
      const n = performance.now();
      if (n - lastPaint > 400) { lastPaint = n; patchRow(id); }
    });
    Object.assign(song, {
      status: "ready", wav: out.wav, latents: out.latents.buffer, frames: out.frames, t5: out.t5,
      timings: out.timings, threads: out.threads,
    });
    await songs.put(song);
    const ms = out.timings.total_ms - (out.timings.download_ms || 0);
    if (out.timings.download_ms < 2000) localStorage.setItem("sa3-speed", JSON.stringify({ msPerSec: ms / song.duration }));
    toast(`"${song.title}" is ready.`);
    if (!player.id) play(song, false);
  } catch (e) {
    song.status = "failed";
    song.error = e.message;
    await songs.put(song);
    toast(`Couldn't make "${song.title}": ${e.message}`, 7000);
  } finally {
    live.delete(id);
    running = null;
    if (!queue.length) holdWake(false);
    updateEta();
    checkModels();
    await renderLibrary();
    pump();
  }
}

async function patchRow(id) {
  const old = document.querySelector(`.song[data-id="${id}"]`);
  const song = await songs.get(id);
  if (old && song) old.replaceWith(songRow(song));
}

async function rename(song) {
  const t = prompt("Song title", song.title);
  if (!t) return;
  song.title = t.trim().slice(0, 80) || song.title;
  await songs.put(song);
  if (player.id === song.id) $("#player-title").textContent = song.title;
  renderLibrary();
}

async function remove(song) {
  if (!confirm(`Delete "${song.title}"?`)) return;
  queue = queue.filter((q) => q.id !== song.id);
  if (player.id === song.id) { player.audio.pause(); $("#player").hidden = true; document.body.classList.remove("has-player"); player.id = null; }
  await songs.delete(song.id);
  renderLibrary();
}

function recipeLink(song) {
  const url = new URL(location.href);
  url.hash = `recipe=${b64.enc({ d: song.description, st: song.styles, s: Math.min(180, song.duration), seed: song.seed })}`;
  return url.href;
}
async function copyRecipe(song) {
  try { await navigator.clipboard.writeText(recipeLink(song)); toast("Recipe link copied. Friends can open it to make the same song."); }
  catch { prompt("Copy this link", recipeLink(song)); }
}

function exportMp3(song) {
  toast("Making an MP3…");
  return new Promise((resolve) => {
    const w = new Worker(mp3Url);
    w.onmessage = ({ data }) => {
      if (data.type === "done") { w.terminate(); resolve(data.mp3); }
      if (data.type === "error") { w.terminate(); toast(`MP3 export failed: ${data.message}`); resolve(null); }
    };
    w.onerror = () => { w.terminate(); toast("MP3 export failed."); resolve(null); };
    w.postMessage({ wav: song.wav });
  });
}

async function share(song) {
  const mp3 = await exportMp3(song);
  if (!mp3) return;
  const file = new File([mp3], `${safeName(song.title)}.mp3`, { type: "audio/mpeg" });
  const text = `"${song.title}" made with Stable Audio 3. Make your own version: ${recipeLink(song)}`;
  if (navigator.canShare?.({ files: [file] })) {
    try { await navigator.share({ files: [file], title: song.title, text }); return; } catch (e) { if (e.name === "AbortError") return; }
  }
  download(file, file.name);
  copyRecipe(song);
}

// ------------------------------------------------------------------ player
const player = { audio: $("#audio"), id: null, url: null };
function play(song, autoplay = true) {
  if (player.url) URL.revokeObjectURL(player.url);
  player.url = URL.createObjectURL(song.wav);
  player.id = song.id;
  player.audio.src = player.url;
  $("#player").hidden = false;
  document.body.classList.add("has-player");
  $("#player-title").textContent = song.title;
  drawCover($("#player-cover"), `${song.seed}-${song.title}`);
  if (autoplay) player.audio.play().catch(() => {});
  if ("mediaSession" in navigator) navigator.mediaSession.metadata = new MediaMetadata({ title: song.title, artist: "SA3 Studio" });
  document.querySelectorAll(".song").forEach((r) => r.classList.toggle("is-playing", r.dataset.id === song.id));
}
$("#play-btn").onclick = () => (player.audio.paused ? player.audio.play() : player.audio.pause());
player.audio.onplay = player.audio.onpause = () => {
  $("#play-icon").setAttribute("d", player.audio.paused ? "M8 5v14l11-7z" : "M6 5h4v14H6zm8 0h4v14h-4z");
  $("#play-btn").setAttribute("aria-label", player.audio.paused ? "Play" : "Pause");
};
player.audio.ontimeupdate = () => {
  const d = player.audio.duration || 0;
  $("#t-cur").textContent = fmt(player.audio.currentTime);
  $("#t-dur").textContent = fmt(d);
  if (!player.seeking && d) $("#scrub").value = String(Math.round((player.audio.currentTime / d) * 1000));
};
player.audio.onloadedmetadata = player.audio.ontimeupdate;
$("#scrub").oninput = () => { player.seeking = true; };
$("#scrub").onchange = () => { player.audio.currentTime = (Number($("#scrub").value) / 1000) * (player.audio.duration || 0); player.seeking = false; };

// ------------------------------------------------------------------ models & settings
async function checkModels() {
  try {
    const out = await runEngine({ type: "missing" });
    $("#first-run").hidden = !out.bytes;
    $("#first-run-size").textContent = `${Math.round(out.bytes / 2 ** 20)} MB`;
    return out.bytes;
  } catch { return null; }
}

$("#prefetch-btn").onclick = async () => {
  const btn = $("#prefetch-btn"), bar = $("#prefetch-bar");
  btn.disabled = true;
  bar.hidden = false;
  try {
    await runEngine({ type: "prefetch" }, (d) => { bar.firstElementChild.style.width = `${(d.frac * 100).toFixed(1)}%`; btn.textContent = d.detail || "Downloading…"; });
    toast("Model saved. You're ready to create.");
    $("#first-run").hidden = true;
  } catch (e) { toast(`Download failed: ${e.message}`, 7000); btn.disabled = false; btn.textContent = "Try again"; }
};

$("#settings-btn").onclick = async () => {
  const est = (await navigator.storage?.estimate?.()) || {};
  const missing = await checkModels();
  const list = await songs.all();
  const rows = [
    ["Songs", `${list.length}`],
    ["Storage used", est.usage ? `${(est.usage / 2 ** 30).toFixed(2)} GB of ${(est.quota / 2 ** 30).toFixed(0)} GB allowed` : "unknown"],
    ["Model", missing === 0 ? "downloaded" : missing ? `not downloaded (${Math.round(missing / 2 ** 20)} MB)` : "unknown"],
    ["Speed mode", self.crossOriginIsolated ? `fast (${Math.min(8, navigator.hardwareConcurrency || 4)} threads)` : "slow (single thread; this browser blocked isolation)"],
  ];
  if (speed()) rows.push(["This device", `≈ ${(speed().msPerSec / 1000).toFixed(1)} s of work per second of music`]);
  $("#stats").replaceChildren(...rows.flatMap(([k, v]) => { const dt = document.createElement("dt"), dd = document.createElement("dd"); dt.textContent = k; dd.textContent = v; return [dt, dd]; }));
  $("#settings").showModal();
};
$("#delete-models").onclick = async () => {
  if (running) { toast("Wait for the current song to finish."); return; }
  if (!confirm("Delete the downloaded model? It will download again (about 710 MB) next time you create.")) return;
  await caches.delete("sa3-models-v1");
  await caches.delete("sa3-t5rows-v1");
  toast("Model deleted.");
  $("#settings").close();
  checkModels();
};
$("#delete-songs").onclick = async () => {
  if (!confirm("Delete every song in your library? This can't be undone.")) return;
  queue = [];
  player.audio.pause();
  $("#player").hidden = true;
  document.body.classList.remove("has-player");
  player.id = null;
  await songs.clear();
  $("#settings").close();
  renderLibrary();
};

// ------------------------------------------------------------------ tabs & boot
function showTab(name) {
  document.body.dataset.tab = name;
  for (const t of document.querySelectorAll(".tab")) t.classList.toggle("is-active", t.dataset.tab === name);
}
for (const t of document.querySelectorAll(".tab")) t.onclick = () => showTab(t.dataset.tab);
for (const b of $("#length").children) b.onclick = () => setLength(Number(b.dataset.sec));
$("#seed-dice").onclick = () => { $("#seed").value = Math.floor(Math.random() * 2 ** 31); };
$("#surprise-btn").onclick = () => { $("#description").value = EXAMPLES[Math.floor(Math.random() * EXAMPLES.length)]; };
$("#create-btn").onclick = create;

async function boot() {
  showTab("create");
  renderChips();
  setLength(180);
  const isolated = await ensureIsolation(new URL("../sw.js", import.meta.url));
  if (!isolated) toast("This browser blocked fast mode, so songs will take about 3x longer.", 6000);
  // songs left mid-generation by a closed tab
  for (const s of await songs.all()) {
    if (s.status === "queued" || s.status === "generating") { s.status = "failed"; s.error = "the tab was closed"; await songs.put(s); }
  }
  const m = /recipe=([\w-]+)/.exec(location.hash);
  if (m) {
    try {
      const r = b64.dec(m[1]);
      fillForm({ description: r.d || "", styles: r.st || [], seconds: [30, 60, 120, 180].includes(r.s) ? r.s : 180, seed: r.seed ?? "" });
      toast("Recipe loaded. Tap Create to make it.");
    } catch { toast("That recipe link looks broken."); }
    history.replaceState(null, "", location.pathname + location.search);
  }
  updateEta();
  await renderLibrary();
  checkModels();
}
boot();
