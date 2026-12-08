// Drive engine-test.html in headless Chromium: node web/tools/e2e_engine.mjs [duration] [uploadName]
// Needs the dev server (web/tools/dev_server.mjs) on :8080. Samples renderer RSS while it runs.
import { execSync } from "node:child_process";
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)("playwright");
const [duration = "30", upload = ""] = process.argv.slice(2);
const proxy = process.env.HTTPS_PROXY ? { server: process.env.HTTPS_PROXY, bypass: "127.0.0.1,localhost" } : undefined;
// Persistent profile: a default (incognito-like) context has too little storage quota for the models.
const profile = process.env.E2E_PROFILE || "/tmp/claude-0/-home-user-stable-audio-3/15981fe7-b5c9-5c1a-9f91-ec2e75763481/scratchpad/chrome-profile";
const browser = await chromium.launchPersistentContext(profile, { proxy });
const page = await browser.newPage();
page.on("console", (m) => { const t = m.text(); if (process.env.E2E_VERBOSE || t.startsWith("[engine-test]") || m.type() === "error") console.log(`[${m.type()}] ${t.slice(0, 400)}`); });
page.on("pageerror", (e) => console.log("[pageerror]", e.message));
browser.on("serviceworker", (w) => console.log("[sw]", w.url()));
page.on("worker", (w) => { console.log("[worker]", w.url()); w.on("console", (m) => console.log(`[worker:${m.type()}] ${m.text().slice(0, 300)}`)); });
let peak = 0;
const rss = () => { try { return execSync("ps -eo rss,args", { encoding: "utf8" }).split("\n").filter((l) => l.includes("--type=renderer")).reduce((s, l) => s + Number(l.trim().split(/\s+/)[0]) / 1024, 0); } catch { return 0; } };
const timer = setInterval(() => { peak = Math.max(peak, rss()); }, 250);
await page.goto(`http://127.0.0.1:8080/web/tools/engine-test.html?duration=${duration}${upload ? `&upload=${upload}` : ""}`);
await page.waitForFunction(() => window.__result, null, { timeout: 60 * 60 * 1000, polling: 1000 });
clearInterval(timer);
const result = await page.evaluate(() => window.__result);
console.log(JSON.stringify({ ...result, peak_renderer_rss_mb: Math.round(peak) }, null, 1));
await browser.close();
process.exit(result.error ? 1 : 0);
