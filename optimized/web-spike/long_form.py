"""Long-form test: a 3-minute song from the small music DiT (max 2 min per render) via continuation.

Each render is a 120 s window. Later windows keep earlier latents as context (inpainting
local_add_cond + paste-back) and generate only the new part. The model tends to write an
ending at the window's end, so intermediate windows discard their last 30 s; only the final
window's ending is kept.

    pass 1: window   0-120 s, generate all           -> keep   0-90
    pass 2: window  30-150 s, context  30-90         -> keep  90-120
    pass 3: window  60-180 s, context  60-120        -> keep 120-180 (ending at 180)

    python long_form.py --out out/long_form --seconds 180
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

TFLITE_DIR = Path(__file__).resolve().parent.parent / "tflite"
sys.path.insert(0, str(TFLITE_DIR))
sys.path.insert(0, str(TFLITE_DIR / "scripts"))

from models.defs import tflite_pipeline as P  # noqa: E402
from rung_decoder import RungDecoder  # noqa: E402
from rung_dit import RungDiT  # noqa: E402
from weights import dec_rel, dit_rel, ensure_local  # noqa: E402

SR, SPL = 44100, 4096
FPS = SR / SPL  # latents per second


def frames(sec):
    return int(round(sec * FPS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="Uplifting indie pop instrumental with bright electric guitars, driving drums, warm bass and a catchy synth lead, 120 BPM")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--window", type=float, default=120.0)
    ap.add_argument("--keep", type=float, default=90.0, help="seconds of each intermediate window to keep")
    ap.add_argument("--context", type=float, default=60.0, help="seconds of context per continuation window")
    ap.add_argument("--seconds", type=float, default=180.0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    W, K, C = frames(args.window), frames(args.keep), frames(args.context)
    total = frames(args.seconds)
    sigmas = P.build_pingpong_schedule(8, 1.0)
    timings = {}

    t0 = time.perf_counter()
    ids, mask = P.Tokenizer()(args.prompt)
    t5h = P.T5GemmaTFLite(ensure_local("models/tflite/t5gemma/encoder_fp16.tflite"), args.threads)(ids, mask)
    timings["t5_s"] = time.perf_counter() - t0

    dit = RungDiT(ensure_local(dit_rel("sm-music", "w8a8")), W, t5h, mask.astype(np.float32), args.window, threads=args.threads)
    song = np.zeros((1, 256, 0), np.float32)
    passes = []
    p = 0
    while song.shape[2] < total:
        start = max(0, song.shape[2] - C)                 # window start (global frames)
        ctx = song[:, :, start:]                          # context latents
        n_ctx = ctx.shape[2]
        final = start + W >= total
        lac = paste = None
        if n_ctx:
            keep = np.zeros((1, 1, W), np.float32)
            keep[:, :, :n_ctx] = 1.0
            init = np.zeros((1, 256, W), np.float32)
            init[:, :, :n_ctx] = ctx
            lac = np.concatenate([keep, init * keep], axis=1)
            paste = (init, keep)
        dit.set_conditioning(W, t5h, mask.astype(np.float32), args.window, local_add_cond=lac)
        x0, noise = P.make_noise(W, 8, args.seed + p)
        t0 = time.perf_counter()
        lat = P.sample(dit, x0, noise, sigmas, None, None, paste_back=paste)
        dt = time.perf_counter() - t0
        keep_to = (total - start) if final else min(W, K if n_ctx == 0 else n_ctx + (K - C))
        song = np.concatenate([song, lat[:, :, n_ctx:keep_to]], axis=2)
        passes.append({"window_s": [start / FPS, (start + W) / FPS], "context_s": n_ctx / FPS,
                       "kept_to_s": song.shape[2] / FPS, "dit_s": dt})
        print(passes[-1], flush=True)
        p += 1

    del dit
    dec = RungDecoder(ensure_local(dec_rel("same-s", "w8a8")), threads=args.threads, trim=16)
    lat = song if song.shape[2] % 2 == 0 else np.concatenate([song, song[:, :, -1:]], 2)
    t0 = time.perf_counter()
    audio = dec.decode(lat)[0][:, : int(args.seconds * SR)]
    timings["decode_s"] = time.perf_counter() - t0
    timings["dit_total_s"] = sum(x["dit_s"] for x in passes)

    P.save_wav(out / "song_3min.wav", audio)
    audio.astype("<f4").tofile(out / "song_3min.f32")
    # loudness envelope (1 s RMS, dB): an ending inside the song or a jump at a seam shows here
    rms = [float(20 * np.log10(np.sqrt((audio[:, i * SR:(i + 1) * SR] ** 2).mean()) + 1e-9)) for i in range(int(args.seconds))]
    seams = sorted({round(x["kept_to_s"]) for x in passes[:-1]})
    report = {"prompt": args.prompt, "passes": passes, "timings": timings, "seams_s": seams, "rms_db_per_s": rms}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "rms_db_per_s"}, indent=1))
    for s in seams:
        print(f"seam {s}s: RMS dB around it", [round(v, 1) for v in rms[s - 3:s + 3]])
    print("RMS dB last 12 s", [round(v, 1) for v in rms[-12:]])


if __name__ == "__main__":
    main()
