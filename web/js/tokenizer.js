// SentencePiece BPE encoder for T5Gemma's tokenizer.model (Gemma vocabulary, 256k pieces).
// Covers what this model uses: identity normalization, whitespace escaped to U+2581, no dummy
// prefix, user-defined pieces matched atomically, BPE merges by piece score, byte fallback.
// Checked against Python sentencepiece by web/tools/tokenizer_parity.mjs.

const NORMAL = 1, UNKNOWN = 2, CONTROL = 3, USER_DEFINED = 4, BYTE = 6, UNUSED = 5;

function parsePieces(bytes) {
  const pieces = [];
  const dec = new TextDecoder();
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let p = 0;
  const varint = () => {
    let r = 0, s = 0, b;
    do { b = bytes[p++]; r += (b & 0x7f) * 2 ** s; s += 7; } while (b & 0x80);
    return r;
  };
  const skip = (wire) => {
    if (wire === 0) varint();
    else if (wire === 1) p += 8;
    else if (wire === 2) { const n = varint(); p += n; } // not `p += varint()`: that reads p first
    else if (wire === 5) p += 4;
    else throw new Error(`unsupported wire type ${wire}`);
  };
  while (p < bytes.length) {
    const key = varint(), field = Math.floor(key / 8), wire = key & 7;
    if (field === 1 && wire === 2) { // SentencePiece
      const len = varint(), end = p + len;
      const sp = { piece: "", score: 0, type: NORMAL };
      while (p < end) {
        const k = varint(), f = Math.floor(k / 8), w = k & 7;
        if (f === 1 && w === 2) { const n = varint(); sp.piece = dec.decode(bytes.subarray(p, p + n)); p += n; }
        else if (f === 2 && w === 5) { sp.score = view.getFloat32(p, true); p += 4; }
        else if (f === 3 && w === 0) sp.type = varint();
        else skip(w);
      }
      pieces.push(sp);
    } else skip(wire);
  }
  return pieces;
}

export class SentencePieceBPE {
  constructor(modelBytes) {
    const pieces = parsePieces(modelBytes instanceof Uint8Array ? modelBytes : new Uint8Array(modelBytes));
    this.size = pieces.length;
    this.ids = new Map();
    this.scores = new Float32Array(pieces.length);
    this.types = new Uint8Array(pieces.length);
    this.byteIds = new Int32Array(256).fill(-1);
    this.userDefined = new Map(); // first char -> pieces (longest first)
    pieces.forEach((sp, id) => {
      this.ids.set(sp.piece, id);
      this.scores[id] = sp.score;
      this.types[id] = sp.type;
      if (sp.type === BYTE) this.byteIds[parseInt(sp.piece.slice(3, 5), 16)] = id;
      if (sp.type === USER_DEFINED) {
        const first = String.fromCodePoint(sp.piece.codePointAt(0));
        if (!this.userDefined.has(first)) this.userDefined.set(first, []);
        this.userDefined.get(first).push(sp.piece);
      }
      if (sp.type === UNKNOWN) this.unkId = id;
    });
    for (const list of this.userDefined.values()) list.sort((a, b) => b.length - a.length);
  }

  // Id of a piece usable as a merge result / output token, or -1.
  lookup(piece) {
    const id = this.ids.get(piece);
    if (id === undefined) return -1;
    const t = this.types[id];
    return t === UNUSED || t === CONTROL || t === UNKNOWN ? -1 : id;
  }

  encode(text) {
    const s = text.replace(/ /g, "▁");
    // initial symbols: user-defined pieces (frozen) or single code points
    const syms = [];
    for (let i = 0; i < s.length;) {
      const ch = String.fromCodePoint(s.codePointAt(i));
      const cands = this.userDefined.get(ch);
      const ud = cands?.find((u) => s.startsWith(u, i));
      if (ud) { syms.push({ text: ud, frozen: true }); i += ud.length; }
      else { syms.push({ text: ch, frozen: false }); i += ch.length; }
    }
    // BPE: repeatedly merge the adjacent pair whose concatenation has the highest score
    // (leftmost on ties), as sentencepiece's bpe_model does.
    for (;;) {
      let best = -1, bestScore = -Infinity;
      for (let i = 0; i + 1 < syms.length; i++) {
        if (syms[i].frozen || syms[i + 1].frozen) continue;
        const id = this.lookup(syms[i].text + syms[i + 1].text);
        if (id >= 0 && this.scores[id] > bestScore) { bestScore = this.scores[id]; best = i; }
      }
      if (best < 0) break;
      syms.splice(best, 2, { text: syms[best].text + syms[best + 1].text, frozen: false });
    }
    const out = [];
    const enc = new TextEncoder();
    for (const { text: t } of syms) {
      const id = this.lookup(t);
      if (id >= 0) { out.push(id); continue; }
      for (const b of enc.encode(t)) out.push(this.byteIds[b] >= 0 ? this.byteIds[b] : this.unkId);
    }
    return out;
  }

  // ids/mask int32 [maxLen], pad = 0, as optimized/tflite's Tokenizer does.
  encodePadded(text, maxLen = 256) {
    const toks = this.encode(text).slice(0, maxLen);
    const ids = new Int32Array(maxLen), mask = new Int32Array(maxLen);
    ids.set(toks);
    mask.fill(1, 0, toks.length);
    return { ids, mask, length: toks.length };
  }
}
