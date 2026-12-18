"""Test vectors for the C simulation and the RTL simulation: real images through the integer reference model.

A vector file holds the layers of one frame in execution order: packet, input pixels (first layers of a branch only),
and every 64-bit word the accelerator must return. Both simulators read the same file.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from y8head import data
from y8head.onnx_model import FloatReference
from y8head.program import golden_head, head_program, pixels, record_words
from y8head.quant import Bits, Calibration, Decode, build_branch

MAGIC = 0x5938484541443031
BOX_BITS, CLS_BITS, DECODE = Bits(w=8, a=8, out=10), Bits(w=8, a=8, out=8), Decode(exp=12, frac=6)


def branches(box_bits=BOX_BITS, cls_bits=CLS_BITS):
    cal = Calibration.load(ROOT / "results" / "calibration.json")
    return build_branch("box", box_bits, cal), build_branch("cls", cls_bits, cal)


def frame_layers(feats, box, cls, conf=0.25, gated=True, dec=DECODE, no=4, size=640):
    """List of dicts: name, source, packet, pixels, expect. feats: float maps of the neck."""
    q = [box.quantise_input(f, s) for s, f in enumerate(feats)]   # both branches share the 8-bit input
    maps, rec = golden_head(q, box, cls, dec, conf, size)
    prog = head_program(box, cls, conf, gated, size, no)
    out, index, skip = [], {}, set()
    tail = lambda n: np.array([n | 0xC << 60], np.uint64)
    for e in prog:
        p = e["name"][:2]
        if p in skip and e["branch"] == "box":
            continue
        y = maps[e["name"]]
        n = int(maps[p + ".M"].sum())
        if not gated or e["branch"] == "cls" and e["pos"] < 3:
            expect = pixels((y & 0xFF).astype(np.uint8))
        elif e["branch"] == "cls":
            expect = tail(n)
            if n == 0:
                skip.add(p)
        elif e["pos"] < 3:
            keep = maps[p + (".D" if e["pos"] == 1 else ".M")].reshape(-1)
            expect = pixels(y.reshape(1, -1, y.shape[-1])[:, keep])
        else:
            expect = np.concatenate([record_words(rec[rec[:, 6] == e["scale"]]), tail(n)])
        src = -1 if e["source"] in ("P3", "P4", "P5") else index[e["source"]]
        x = pixels(q[e["scale"]]) if src == -1 else np.empty(0, np.uint64)
        index[e["name"]] = len(out)
        out.append(dict(name=e["name"], source=src, packet=e["packet"], pixels=x, expect=expect, n=e["n"],
                        shape=e["shape"], cells=n, dilated=int(maps[p + ".D"].sum())))
    return out, maps, rec


def write_file(path, layers):
    u = lambda v: np.array([v & 0xFFFFFFFFFFFFFFFF], np.uint64)
    parts = [u(MAGIC), u(len(layers))]
    for l in layers:
        parts += [u(l["source"]), u(len(l["packet"])), u(len(l["pixels"])), u(len(l["expect"])), l["packet"], l["pixels"], l["expect"]]
    np.concatenate(parts).tofile(path)


def image_layers(dataset="coco8", index=0, **kw):
    ds = data.load(dataset, ROOT / "data")
    ref = FloatReference(ROOT / "data" / "yolov8n.pt")
    box, cls = branches()
    f = ref.features(data.to_input(data.read_image(ds.images[index])[0]))
    return frame_layers(f, box, cls, **kw)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="coco8")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--full", action="store_true", help="no candidate gating: every layer returns its feature map")
    ap.add_argument("--out", default=str(ROOT / "build" / "frame.bin"))
    a = ap.parse_args()
    layers, maps, rec = image_layers(a.dataset, a.index, conf=a.conf, gated=not a.full)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    write_file(a.out, layers)
    for l in layers:
        print(f"{l['name']:8s} packet {len(l['packet']):6d}  pixels {len(l['pixels']):6d}  expect {len(l['expect']):6d}")
    print(len(rec), "candidates")
