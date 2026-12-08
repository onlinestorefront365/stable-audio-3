# SA3 Studio

A Suno-style song maker for **instrumental** music, up to 3 minutes per song (extendable), that
runs Stable Audio 3 (Small-Music) **entirely in the visitor's browser**. There is no server and
no database: the page is static, the model streams from Stability's Hugging Face repo, and songs
are stored in the browser.

**Live:** https://onlinestorefront365.github.io/stable-audio-3/web/ (once GitHub Pages is on; see below)

## What it does

- **Create:** description, style chips (genre, mood, sound, tempo) and length (0:30 to 3:00), with an optional seed.
- **Library:** generated cover art, live progress, a queue (one song at a time per device), and a player bar with lock-screen controls.
- **Song menu:**
  - **Extend +1:00:** continues the song from its own music.
  - **Share:** sends an MP3 through the phone's share sheet.
  - **Download:** MP3 or WAV.
  - **Recipe link:** opens the app with the same prompt and seed filled in.
  - **Reuse prompt**, **Rename**, **Delete**.
- **Install:** add it to your home screen and it runs like an app (PWA).

Instrumental only: Stable Audio 3 doesn't sing lyrics.

## Speed and requirements

| | |
|---|---|
| First visit | downloads ~710 MB once (Wi-Fi recommended), then cached |
| 3-minute song | 2 min 4 s on a 4-core cloud VM (measured); phones are probably slower (not yet measured) |
| 30-second song | ~45 s on the same VM |
| Memory | ~2.2 GB peak while generating |
| Browser | Chrome or Edge (desktop or Android) for full speed. Without cross-origin isolation it falls back to one thread, ~3.5× slower |

Keep the tab open while a song is being made. The page holds a screen wake lock, so the phone
won't fall asleep while it works.

## How it works

```
prompt ─► SentencePiece (js/tokenizer.js) ─► T5Gemma body + embedding rows fetched by HTTP Range
       ─► DiT, 2-minute window; longer songs are three or more continuation passes
       ─► SAME-S decoder ─► WAV in IndexedDB
```

- **Engine** (`js/engine.worker.js`) runs in a worker using [LiteRT.js](https://www.npmjs.com/package/@litertjs/core)
  2.6.0 (WebAssembly + XNNPACK, multithreaded), loaded from jsDelivr.
- **Models** are reworked versions of `stabilityai/stable-audio-3-optimized`'s files, because
  LiteRT.js caps the WASM heap at 2 GB (see `optimized/web-spike/README.md`). Weights aren't
  re-hosted:
  - `models/*.json` + `*.header.bin` are recipes: a small flatbuffer header plus byte ranges of
    the official file, pinned to a revision.
  - The browser fetches those ranges, assembles each model, checks its SHA-256, and saves it in
    Cache Storage.
  - `tools/build_recipes.py` builds the recipes and checks that the assembled models match the
    native runtime exactly.
- **3-minute songs:** the small model renders at most 2 minutes, so longer songs are chained
  continuation windows. Each keeps 60 s of the song so far as context; intermediate windows keep
  30 s of new music and drop their ending; the last window ends exactly at the requested length.
- **GitHub Pages can't send the cross-origin isolation headers** that threads need, so `sw.js`
  adds them. It also serves LiteRT's WASM under `vendor/litert/`, so its thread workers are
  same-origin.
- **No database:** songs, their latents (for Extend) and prompt encodings live in IndexedDB.
  The model lives in Cache Storage. Settings shows usage and can delete either.

## Publish on GitHub Pages (one-time)

1. Repository **Settings → Pages**.
2. **Source:** "Deploy from a branch".
3. **Branch:** the branch with this folder, folder **`/ (root)`**, then **Save**.

The site appears at `https://<owner>.github.io/<repo>/` and redirects to `web/`. A `.nojekyll`
file at the repo root makes Pages serve the files as they are.

## Develop and test

```bash
node web/tools/dev_server.mjs 8080           # http://127.0.0.1:8080/web/ (no special headers, like Pages)
NODE_PATH=$(npm root -g) node web/tools/e2e_engine.mjs 180   # one 3-minute generation, timings + memory
NODE_PATH=$(npm root -g) node web/tools/e2e_ui.mjs           # UI flow: create, MP3, recipe link, extend

# tokenizer parity with Python sentencepiece
python web/tools/tokenizer_ref.py optimized/tflite/models/tokenizer.model /tmp/ref.json
node web/tools/tokenizer_parity.mjs optimized/tflite/models/tokenizer.model /tmp/ref.json

# rebuild recipes (needs the native runtime's downloaded files; see optimized/tflite)
python web/tools/build_recipes.py optimized/tflite/models/tflite web/models --verify optimized/web-spike/parity
```

## License

The app code is part of this repository. The model weights stay on Stability AI's Hugging Face
repo and are covered by the [Stability AI Community License](https://stability.ai/license).
MP3 export uses [lamejs](https://github.com/zhuker/lamejs) (LGPL-3.0, loaded unmodified from jsDelivr).
