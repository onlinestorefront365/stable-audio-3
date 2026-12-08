// Generated cover art: a deterministic gradient + shapes picked from the song's seed and title.
function hash(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}

function rng(seed) {
  let s = seed || 1;
  return () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; return ((s >>> 0) % 100000) / 100000; };
}

export function drawCover(canvas, key) {
  const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height, r = rng(hash(String(key)));
  const hue = Math.floor(r() * 360), hue2 = (hue + 40 + r() * 140) % 360;
  const g = ctx.createLinearGradient(0, 0, w, h);
  g.addColorStop(0, `hsl(${hue} 70% 45%)`);
  g.addColorStop(1, `hsl(${hue2} 75% 22%)`);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);
  ctx.globalCompositeOperation = "screen";
  for (let i = 0; i < 5; i++) {
    ctx.beginPath();
    ctx.fillStyle = `hsla(${(hue + i * 47) % 360} 90% 65% / ${0.12 + r() * 0.2})`;
    ctx.arc(r() * w, r() * h, w * (0.15 + r() * 0.45), 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalCompositeOperation = "source-over";
  ctx.strokeStyle = "rgba(255,255,255,.55)";
  ctx.lineWidth = Math.max(1, w / 40);
  ctx.beginPath();
  const amp = h * (0.08 + r() * 0.12), freq = 2 + Math.floor(r() * 4), ph = r() * 6;
  for (let x = 0; x <= w; x += 2) ctx.lineTo(x, h * 0.62 + Math.sin((x / w) * Math.PI * freq + ph) * amp * Math.sin((x / w) * Math.PI));
  ctx.stroke();
}
