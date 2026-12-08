"""Reference tokenizations for web/tools/tokenizer_parity.mjs (needs `sentencepiece`).

python web/tools/tokenizer_ref.py optimized/tflite/models/tokenizer.model OUT.json
"""

import json
import random
import re
import sys

import sentencepiece as spm

model, out = sys.argv[1:3]
random.seed(0)
sp = spm.SentencePieceProcessor()
sp.Load(model)
guide = open("docs/guides/prompting.md").read()
quotes = [q.strip("> ").strip() for q in re.findall(r"^> .+$", guide, re.M)]
genres = "rock jazz lo-fi house techno trap ambient cinematic orchestral funk soul disco metal synthwave drum and bass bossa nova".split()
words = re.findall(r"[A-Za-z][A-Za-z'-]+", guide)
extras = [
    "Café",
    "naïve",
    "東京",
    "🎸🔥",
    "ß",
    "Ångström",
    "100%",
    "C# minor",
    "4/4",
    "BPM:128",
    "e.g.",
    "rock'n'roll",
    "—",
    "…",
    "<b>",
    "\t",
    "\n",
    "  ",
    "   ",
    " ",
    "Ⅳ",
    "ﬁ",
    "x́",
    "😀👍🏽",
    "(stereo)",
    "[intro]",
    "TrackType: Instrument",
    "Genre: Funk, Genre: Jazz",
]
prompts = quotes + [
    "",
    " ",
    "a",
    "  leading and trailing  ",
    "\n\nnewlines\n",
    "UPPER lower MiXeD",
    "12345678901234567890",
    "x" * 600,
]
for _ in range(400):
    parts = []
    for _ in range(random.randint(1, 40)):
        r = random.random()
        parts.append(
            random.choice(extras)
            if r < 0.12
            else random.choice(genres)
            if r < 0.3
            else random.choice(words)
        )
    s = random.choice([" ", ", ", " ", "  ", "-", " / "]).join(parts)
    if random.random() < 0.3:
        s += f" {random.randint(60, 180)} BPM"
    prompts.append(s)
json.dump([{"text": p, "ids": sp.Encode(p)} for p in prompts], open(out, "w"))
print(len(prompts), "prompts ->", out)
