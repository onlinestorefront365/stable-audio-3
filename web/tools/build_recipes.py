"""Build the browser "model recipes" for the song maker.

The browser can't run Stability's .tflite files as published (LiteRT.js caps the WASM heap at
2 GB; see optimized/web-spike/README.md). It needs three reworked files:

  dit   the sm-music DiT cut to the 'gcond' + 's1292' signatures (2-minute window)
  t5    the T5Gemma encoder without its 256000 x 768 embedding lookup
  dec   the SAME-S decoder cut to its 's256' signature

Rather than re-hosting weights, each recipe is a small flatbuffer header (graph, quantization
params, and every buffer stored out-of-band) plus a list of byte ranges to fetch from the
official file at a pinned revision. The browser allocates the output, writes the header, and
fills each segment with an HTTP Range request. Each buffer keeps its position modulo 64 so
weights stay aligned.

    python build_recipes.py MODELS_DIR OUT_DIR [--verify PARITY_DIR]

MODELS_DIR is optimized/tflite/models/tflite (files downloaded by the native runtime).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as schema

REPO = "stabilityai/stable-audio-3-optimized"
REVISION = "30cb2644da54bfa63275d1bc7f1fa67fc718680f"
ALIGN = 64
MERGE_GAP = 1 << 20  # coalesce source ranges closer than this into one Range request
OPS = {v: k for k, v in vars(schema.BuiltinOperator).items() if not k.startswith("_")}


def source_ranges(raw):
    """(start, size) of every buffer's bytes in the original file, or None if empty."""
    model = schema.Model.GetRootAs(raw, 0)
    out = []
    for i in range(model.BuffersLength()):
        b = model.Buffers(i)
        if b.Offset() > 1:
            out.append((b.Offset(), b.Size()))
            continue
        o = b._tab.Offset(4)  # field 0: data
        n = b._tab.VectorLen(o) if o else 0
        out.append((b._tab.Vector(o), n) if n else None)
    return model, out


def keep_signatures(mt, keep):
    """Drop every subgraph whose signature isn't in `keep`. Returns nothing; edits mt."""

    def key(s):
        return (
            s.signatureKey.decode()
            if isinstance(s.signatureKey, bytes)
            else s.signatureKey
        )

    sigs = [s for s in mt.signatureDefs if key(s) in keep]
    assert {key(s) for s in sigs} == set(keep), [key(s) for s in mt.signatureDefs]
    mt.subgraphs = [mt.subgraphs[s.subgraphIndex] for s in sigs]
    for i, s in enumerate(sigs):
        s.subgraphIndex = i
    mt.signatureDefs = sigs


def cut_embedding_lookup(mt):
    """T5Gemma: remove ids->RESHAPE->EMBEDDING_LOOKUP(DEQUANTIZE(table))->RESHAPE.
    The looked-up embeddings [1,256,768] float32 become the first input ('embeds').
    Returns the buffer index of the fp16 table (left unreferenced)."""
    sg = mt.subgraphs[0]

    def name(op):
        return OPS[
            max(
                mt.operatorCodes[op.opcodeIndex].builtinCode,
                mt.operatorCodes[op.opcodeIndex].deprecatedBuiltinCode,
            )
        ]

    producer = {t: i for i, op in enumerate(sg.operators) for t in op.outputs}
    consumers = {}
    for i, op in enumerate(sg.operators):
        for t in op.inputs:
            consumers.setdefault(t, []).append(i)
    (lookup,) = [
        i for i, op in enumerate(sg.operators) if name(op) == "EMBEDDING_LOOKUP"
    ]
    ids_t, table_t = sg.operators[lookup].inputs
    deq, pre = producer[table_t], producer[ids_t]
    assert (
        name(sg.operators[deq]) == "DEQUANTIZE" and name(sg.operators[pre]) == "RESHAPE"
    )
    (post,) = consumers[sg.operators[lookup].outputs[0]]
    embeds = sg.operators[post].outputs[0]
    assert list(sg.tensors[embeds].shape) == [1, 256, 768]
    table_tensor = sg.operators[deq].inputs[0]
    table_buffer = sg.tensors[table_tensor].buffer
    sg.tensors[
        table_tensor
    ].buffer = 0  # orphaned tensor: don't keep the 393 MB table alive
    old_input = sg.inputs[0]
    sg.operators = [
        op for i, op in enumerate(sg.operators) if i not in {pre, deq, lookup, post}
    ]
    sg.inputs = [embeds] + list(sg.inputs[1:])
    sg.tensors[embeds].name = b"embeds"
    for sig in mt.signatureDefs:
        for tm in sig.inputs:
            if tm.tensorIndex == old_input:
                tm.tensorIndex, tm.name = embeds, b"embeds"
    return table_buffer


def build(name, src_path, hf_path, edit, out_dir):
    raw = bytearray(Path(src_path).read_bytes())
    model, ranges = source_ranges(raw)
    mt = schema.ModelT.InitFromObj(model)
    extra = edit(mt) or {}

    # Buffers still referenced after the edit (0 is the empty sentinel).
    used = {0}
    for sg in mt.subgraphs:
        used.update(t.buffer for t in sg.tensors)
    used.update(md.buffer for md in (mt.metadata or []))
    order = sorted(used)
    remap = {old: new for new, old in enumerate(order)}
    mt.buffers = [mt.buffers[i] for i in order]
    for sg in mt.subgraphs:
        for t in sg.tensors:
            t.buffer = remap[t.buffer]
    for md in mt.metadata or []:
        md.buffer = remap[md.buffer]
    mt.metadataBuffer = None
    src = [ranges[i] for i in order]

    # Coalesce source ranges into 64-aligned segments.
    live = sorted((r[0], r[0] + r[1]) for r in src if r)
    segments = []  # [src_start, src_end]
    for s, e in live:
        s = s - s % ALIGN
        if segments and s - segments[-1][1] <= MERGE_GAP:
            segments[-1][1] = max(segments[-1][1], e)
        else:
            segments.append([s, e])

    def pack():
        b = flatbuffers.Builder(1 << 20)
        b.Finish(mt.Pack(b), file_identifier=b"TFL3")
        return bytes(b.Output())

    for b, r in zip(mt.buffers, src):
        b.data = None
        b.offset, b.size = (1 << 40, r[1]) if r else (0, 0)  # fixed-width placeholder
    header_len = len(pack())
    data_start = -(-header_len // ALIGN) * ALIGN
    out_pos, seg_out = data_start, []
    for s, e in segments:
        seg_out.append(out_pos)
        out_pos = -(-(out_pos + e - s) // ALIGN) * ALIGN
    total = out_pos
    starts = [s for s, _ in segments]
    for b, r in zip(mt.buffers, src):
        if r:
            k = int(np.searchsorted(starts, r[0], side="right")) - 1
            b.offset = seg_out[k] + (r[0] - segments[k][0])
    header = pack()
    assert len(header) == header_len, "header length changed between packs"

    # Assemble locally to hash and verify.
    out = bytearray(total)
    out[: len(header)] = header
    for (s, e), o in zip(segments, seg_out):
        out[o : o + e - s] = raw[s:e]
    digest = hashlib.sha256(out).hexdigest()

    (out_dir / f"{name}.header.bin").write_bytes(header)
    recipe = {
        "name": name,
        "source": f"https://huggingface.co/{REPO}/resolve/{REVISION}/{hf_path}",
        "header": f"{name}.header.bin",
        "size": total,
        "sha256": digest,
        "segments": [[s, e - s, o] for (s, e), o in zip(segments, seg_out)],
        **extra,
    }
    (out_dir / f"{name}.json").write_text(json.dumps(recipe, indent=1))
    print(
        f"{name}: header {len(header) / 1024:.0f} KB, {len(segments)} segments, assembled {total / 2**20:.1f} MB"
    )
    return bytes(out), recipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models_dir")
    ap.add_argument("out_dir")
    ap.add_argument(
        "--verify", help="parity dir from optimized/web-spike/native_ref.py"
    )
    args = ap.parse_args()
    md, out_dir = Path(args.models_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    table_info = {}

    def t5_edit(mt):
        tb = cut_embedding_lookup(mt)
        table_info["buffer"] = tb
        return {}

    dit, _ = build(
        "dit",
        md / "sa3-sm-music/dit_w8a8.tflite",
        "tflite/sa3-sm-music/dit_w8a8.tflite",
        lambda mt: keep_signatures(mt, ["gcond", "s1292"]),
        out_dir,
    )
    dec, _ = build(
        "dec",
        md / "same-s/dec_w8a8.tflite",
        "tflite/same-s/dec_w8a8.tflite",
        lambda mt: keep_signatures(mt, ["s256"]),
        out_dir,
    )
    t5, t5_recipe = build(
        "t5",
        md / "t5gemma/encoder_fp16.tflite",
        "tflite/t5gemma/encoder_fp16.tflite",
        t5_edit,
        out_dir,
    )

    # Where the fp16 embedding rows live in the official encoder file.
    raw = bytearray((md / "t5gemma/encoder_fp16.tflite").read_bytes())
    _, ranges = source_ranges(raw)
    off, size = ranges[table_info["buffer"]]
    assert size == 256000 * 768 * 2
    t5_recipe["embedding"] = {
        "offset": off,
        "rows": 256000,
        "dim": 768,
        "dtype": "float16",
    }
    (out_dir / "t5.json").write_text(json.dumps(t5_recipe, indent=1))
    table = np.frombuffer(raw, dtype="<f2", count=256000 * 768, offset=off).reshape(
        256000, 768
    )

    if args.verify:
        verify(Path(args.verify), dit, dec, t5, table)


def verify(parity, dit, dec, t5, table):
    import tempfile

    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / "optimized/tflite/scripts")
    )
    from ai_edge_litert.interpreter import Interpreter
    from rung_decoder import RungDecoder
    from rung_dit import RungDiT

    man = json.loads((parity / "manifest.json").read_text())
    A = {
        k: np.fromfile(parity / v["file"], dtype=v["dtype"]).reshape(v["shape"])
        for k, v in man["arrays"].items()
    }
    tmp = Path(tempfile.mkdtemp())
    for n, b in [("dit", dit), ("dec", dec), ("t5", t5)]:
        (tmp / f"{n}.tflite").write_bytes(b)

    it = Interpreter(model_path=str(tmp / "t5.tflite"), num_threads=4)
    it.allocate_tensors()
    for d in it.get_input_details():
        it.set_tensor(
            d["index"],
            table[A["ids"][0]].astype(np.float32)[None]
            if "embeds" in d["name"]
            else A["mask"].astype(np.int32),
        )
    it.invoke()
    h = it.get_tensor(it.get_output_details()[0]["index"])
    print("t5  max|diff| vs native:", float(np.abs(h - A["t5_hidden"]).max()))

    T = man["T_lat"]
    d = RungDiT(
        str(tmp / "dit.tflite"),
        T,
        A["t5_hidden"],
        A["mask"].astype(np.float32),
        man["seconds"],
        threads=4,
        weight_cache_path="",
    )
    v = d(A["x0"], float(A["sigmas"][0]))
    print(
        "dit max|diff| vs native:",
        float(np.abs(v - A["v_step1"]).max()),
        "(rung",
        d.R,
        ")",
    )

    dd = RungDecoder(str(tmp / "dec.tflite"), threads=4, trim=16, weight_cache_path="")
    lat = (
        np.concatenate([A["latents"], A["latents"][:, :, -1:]], 2)
        if T % 2
        else A["latents"]
    )
    audio = dd.decode(lat)[0][:, : A["audio"].shape[1]]
    print("dec max|diff| vs native:", float(np.abs(audio - A["audio"]).max()))


if __name__ == "__main__":
    main()
