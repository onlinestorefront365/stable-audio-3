// Static dev server mirroring GitHub Pages: serves the repo root, sends NO isolation headers
// (the service worker adds them, as in production).  node web/tools/dev_server.mjs [port]
import { createReadStream, createWriteStream, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(fileURLToPath(new URL("../..", import.meta.url)));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
  ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png", ".webmanifest": "application/manifest+json",
  ".wasm": "application/wasm", ".bin": "application/octet-stream", ".model": "application/octet-stream" };
const UPLOAD = process.env.DEV_UPLOAD_DIR; // tests only: POST /__upload/NAME writes here
createServer((req, res) => {
  let p = decodeURIComponent(new URL(req.url, "http://x").pathname);
  if (req.method === "POST" && p.startsWith("/__upload/") && UPLOAD) {
    const ws = createWriteStream(join(UPLOAD, p.slice(10).replace(/[^\w.-]/g, "_")));
    req.pipe(ws).on("finish", () => res.writeHead(200).end("ok"));
    return;
  }
  if (p.endsWith("/")) p += "index.html";
  const file = normalize(join(ROOT, p));
  if (!file.startsWith(ROOT)) { res.writeHead(403).end(); return; }
  let st;
  try { st = statSync(file); if (!st.isFile()) throw 0; } catch { res.writeHead(404).end(); return; }
  res.writeHead(200, { "Content-Type": TYPES[extname(file)] || "application/octet-stream", "Content-Length": st.size, "Cache-Control": "no-cache" });
  createReadStream(file).pipe(res);
}).listen(Number(process.argv[2] || 8080), "127.0.0.1", () => console.log(`dev server: http://127.0.0.1:${process.argv[2] || 8080}/web/`));
