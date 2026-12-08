// node web/tools/tokenizer_parity.mjs TOKENIZER_MODEL REF_JSON
// REF_JSON: [{text, ids}] produced by Python sentencepiece. Exits 1 on any mismatch.
import { readFileSync } from "node:fs";
import { SentencePieceBPE } from "../js/tokenizer.js";

const [model, refPath] = process.argv.slice(2);
const t0 = performance.now();
const tok = new SentencePieceBPE(readFileSync(model));
const loadMs = performance.now() - t0;
const ref = JSON.parse(readFileSync(refPath, "utf8"));
let bad = 0;
const t1 = performance.now();
for (const { text, ids } of ref) {
  const got = tok.encode(text);
  if (got.length !== ids.length || got.some((v, i) => v !== ids[i])) {
    if (bad++ < 5) console.log("MISMATCH", JSON.stringify(text).slice(0, 120), "\n  py", ids.slice(0, 30).join(","), "\n  js", got.slice(0, 30).join(","));
  }
}
console.log(`${ref.length - bad}/${ref.length} match; load ${loadMs.toFixed(0)} ms; encode avg ${((performance.now() - t1) / ref.length).toFixed(2)} ms`);
process.exit(bad ? 1 : 0);
