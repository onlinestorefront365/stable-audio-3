// LiteRT.js is loaded from jsDelivr (pinned) so its ~11 MB WASM builds stay out of the repo.
export const LITERT_VERSION = "2.6.0";
export const LITERT_CDN = `https://cdn.jsdelivr.net/npm/@litertjs/core@${LITERT_VERSION}/`;
// jsDelivr's +esm build resolves the package's bare imports and sends CORS + CORP headers.
export const LITERT_ESM = `${LITERT_CDN}+esm`;

// Where loadLiteRt() finds its WASM glue. With threads, Emscripten starts its workers from the
// glue's URL, and workers must be same-origin, so the service worker (sw.js) serves the CDN files
// under ./vendor/litert/. Without the service worker there are no threads, so the CDN is fine.
export function litertWasmBase() {
  return self.crossOriginIsolated ? new URL("../vendor/litert/", import.meta.url).href : `${LITERT_CDN}wasm/`;
}
