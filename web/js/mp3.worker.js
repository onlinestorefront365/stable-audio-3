// MP3 export (classic worker): decodes the song's 16-bit WAV and encodes 192 kbps stereo MP3
// with lamejs (LGPL-3.0, loaded unmodified from jsDelivr, pinned).
importScripts("https://cdn.jsdelivr.net/npm/lamejs@1.2.1/lame.min.js");

self.onmessage = async ({ data: { wav } }) => {
  try {
    const buf = await wav.arrayBuffer();
    const view = new DataView(buf);
    let p = 12, dataOff = 0, dataLen = 0, sr = 44100, ch = 2;
    while (p + 8 <= view.byteLength) {
      const id = String.fromCharCode(...new Uint8Array(buf, p, 4)), size = view.getUint32(p + 4, true);
      if (id === "fmt ") { ch = view.getUint16(p + 10, true); sr = view.getUint32(p + 12, true); }
      if (id === "data") { dataOff = p + 8; dataLen = size; break; }
      p += 8 + size + (size & 1);
    }
    const n = dataLen / (2 * ch), pcm = new Int16Array(buf, dataOff, n * ch);
    const left = new Int16Array(n), right = new Int16Array(n);
    for (let i = 0; i < n; i++) { left[i] = pcm[i * ch]; right[i] = pcm[i * ch + (ch > 1 ? 1 : 0)]; }
    const enc = new lamejs.Mp3Encoder(2, sr, 192), parts = [], BLOCK = 1152 * 20;
    for (let i = 0; i < n; i += BLOCK) {
      const out = enc.encodeBuffer(left.subarray(i, i + BLOCK), right.subarray(i, i + BLOCK));
      if (out.length) parts.push(new Uint8Array(out));
      self.postMessage({ type: "progress", frac: i / n });
    }
    const end = enc.flush();
    if (end.length) parts.push(new Uint8Array(end));
    self.postMessage({ type: "done", mp3: new Blob(parts, { type: "audio/mpeg" }) });
  } catch (e) {
    self.postMessage({ type: "error", message: String(e?.message || e) });
  }
};
