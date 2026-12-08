// UI end-to-end test: node web/tools/e2e_ui.mjs [baseUrl] [outDir]
// Phone-sized viewport: create a 30 s song, wait for it, export MP3, extend it by a minute,
// open its recipe link, and take screenshots. Needs the dev server (or the live site).
import { mkdirSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
const { chromium } = createRequire(import.meta.url)("playwright");

const base = process.argv[2] || "http://127.0.0.1:8080/web/";
const out = process.argv[3] || "/tmp/claude-0/-home-user-stable-audio-3/15981fe7-b5c9-5c1a-9f91-ec2e75763481/scratchpad/ui";
mkdirSync(out, { recursive: true });
const profile = process.env.E2E_PROFILE || "/tmp/claude-0/-home-user-stable-audio-3/15981fe7-b5c9-5c1a-9f91-ec2e75763481/scratchpad/chrome-profile";
const proxy = process.env.HTTPS_PROXY ? { server: process.env.HTTPS_PROXY, bypass: "127.0.0.1,localhost" } : undefined;
const ctx = await chromium.launchPersistentContext(profile, {
  proxy, viewport: { width: 412, height: 915 }, isMobile: true, hasTouch: true, acceptDownloads: true,
  permissions: ["clipboard-read", "clipboard-write"],
});
const page = await ctx.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => { if (m.type() === "error" && !/INFO:|WARNING:/.test(m.text())) errors.push(m.text()); });
page.on("dialog", (d) => d.accept());
const step = (m) => console.log(`[ui] ${m}`);
const shot = (name) => page.screenshot({ path: join(out, name) });

await page.goto(base);
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 30000 });
await page.waitForSelector(".chip");
step(`isolated; library has ${await page.locator(".song").count()} songs`);
await page.evaluate(async () => { const { songs } = await import("./js/store.js"); await songs.clear(); });
await page.reload();
await page.waitForSelector(".chip");
await shot("1-create.png");

await page.fill("#description", "Warm lo-fi hip hop beat with dusty drums, mellow Rhodes chords and vinyl crackle");
await page.click('.chip:text-is("Chill")');
await page.click('.chip:text-is("90 BPM")');
await page.click('#length button[data-sec="30"]');
await page.click(".advanced summary");
await page.fill("#seed", "1234");
await page.click("#create-btn");
step("created");
await page.waitForSelector(".song .status", { timeout: 20000 });
await page.waitForTimeout(8000);
await shot("2-progress.png");
step(`progress: ${await page.locator(".song .status").first().textContent()}`);

const t0 = Date.now();
await page.waitForSelector('.song .icon-btn[aria-label="Play"]', { timeout: 10 * 60 * 1000 });
step(`song ready in ${((Date.now() - t0) / 1000).toFixed(0)} s (after the screenshot)`);
await page.waitForTimeout(1500);
await shot("3-ready.png");
const playerTitle = await page.locator("#player-title").textContent();
step(`player shows "${playerTitle}"`);

// MP3 export
await page.click('.song .icon-btn[aria-label="More"]');
const [dl] = await Promise.all([page.waitForEvent("download", { timeout: 120000 }), page.click('.menu-list button:text-is("Download MP3")')]);
const mp3Path = join(out, dl.suggestedFilename());
await dl.saveAs(mp3Path);
step(`MP3 saved: ${dl.suggestedFilename()}`);

// recipe link
await page.click('.song .icon-btn[aria-label="More"]');
await page.click('.menu-list button:text-is("Copy recipe link")');
await page.waitForTimeout(500);
const link = await page.evaluate(() => navigator.clipboard.readText());
step(`recipe link: ${link.slice(0, 80)}…`);

// extend by one minute
await page.click('.song .icon-btn[aria-label="More"]');
await page.click('.menu-list button:text-is("Extend +1:00")');
const t1 = Date.now();
await page.waitForFunction(() => document.querySelectorAll('.song .icon-btn[aria-label="Play"]').length >= 2, null, { timeout: 15 * 60 * 1000, polling: 1000 });
step(`extended song ready in ${((Date.now() - t1) / 1000).toFixed(0)} s: ${await page.locator(".song .song-sub").first().textContent()}`);
await shot("4-extended.png");

// open the recipe link in a fresh page: the form should be prefilled
const p2 = await ctx.newPage();
await p2.goto(link);
await p2.waitForSelector(".chip");
await p2.waitForTimeout(1000);
const prefill = await p2.evaluate(() => ({ d: document.querySelector("#description").value, seed: document.querySelector("#seed").value, chips: [...document.querySelectorAll('.chip[aria-pressed="true"]')].map((c) => c.textContent) }));
step(`recipe prefill: ${JSON.stringify(prefill)}`);
await p2.close();

await page.setViewportSize({ width: 1280, height: 860 });
await page.waitForTimeout(500);
await shot("5-desktop.png");
step(`errors: ${errors.length ? errors.join(" | ").slice(0, 800) : "none"}`);
await ctx.close();
