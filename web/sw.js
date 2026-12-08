// Service worker for the song maker.
//  1. Cross-origin isolation: GitHub Pages can't set response headers, so this adds
//     COOP/COEP to every same-origin response. That enables SharedArrayBuffer, which the
//     multithreaded WASM build needs (about 3.5x faster than single-threaded).
//  2. Serves LiteRT.js's WASM files from jsDelivr under ./vendor/litert/ so that its thread
//     workers are same-origin.
//  3. Keeps the app shell available offline (network first, cache fallback).
// Models are cached by the engine itself (Cache Storage "sa3-models-v1"), not here.
const SHELL = "sa3-shell-v1";
const VENDOR = "sa3-vendor-v1";
const LITERT_WASM = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/";
const VENDOR_PATH = new URL("./vendor/litert/", self.registration.scope).pathname;

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));

function isolate(res) {
  if (res.status === 0) return res; // opaque responses can't be rewritten
  const headers = new Headers(res.headers);
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  headers.set("Cross-Origin-Resource-Policy", "same-origin");
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
}

async function vendor(req, url) {
  const cache = await caches.open(VENDOR);
  const hit = await cache.match(url.pathname);
  if (hit) return isolate(hit);
  const res = await fetch(LITERT_WASM + url.pathname.slice(VENDOR_PATH.length), { mode: "cors" });
  if (!res.ok) return res;
  const type = url.pathname.endsWith(".wasm") ? "application/wasm" : "text/javascript";
  const body = await res.arrayBuffer();
  const clean = new Response(body, { headers: { "Content-Type": type } });
  await cache.put(url.pathname, clean.clone());
  return isolate(clean);
}

async function shell(req) {
  try {
    const res = await fetch(req);
    if (req.method === "GET" && res.ok && !req.headers.has("range")) {
      const cache = await caches.open(SHELL);
      cache.put(req, res.clone()).catch(() => {});
    }
    return isolate(res);
  } catch (err) {
    const hit = await caches.match(req, { ignoreSearch: true });
    if (hit) return isolate(hit);
    throw err;
  }
}

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.cache === "only-if-cached" && req.mode !== "same-origin") return;
  const url = new URL(req.url);
  if (url.origin !== location.origin) return; // CORS requests to the Hub / jsDelivr pass through
  if (url.pathname.startsWith(VENDOR_PATH)) e.respondWith(vendor(req, url));
  else e.respondWith(shell(req));
});
