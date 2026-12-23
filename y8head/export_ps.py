"""Write the model file of the ARM engine (ps/): one flat list of operations, buffer offsets, packed weights.

    header   8 uint32: 'Y8PS', version, type (0 float32, 1 int8), image size, operations, arena bytes, data bytes, 0
    ops      one record of 40 int32 per operation, see ps/engine.h
    data     packed weights, biases, multipliers, shifts, SiLU tables; every array aligned to 64 bytes
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from .fullnet import IntNetwork, buffer_schedule, load_stats, plan_views
from .graph import build_graph
from .quant import Bits, Calibration, build_branch
from .weights import load_yolov8n

OPS = {"conv": 0, "add": 1, "maxpool": 2, "upsample": 3}


class _Blob:
    def __init__(self):
        self.parts, self.size = [], 0

    def add(self, a):
        raw = np.ascontiguousarray(a).tobytes()
        off = self.size
        raw += b"\0" * (-len(raw) % 64)
        self.parts.append(raw)
        self.size += len(raw)
        return off


def pack_int8(w):
    """OHWI int8 -> groups of 4 outputs, one run per kernel row, chunks of 16 inputs (zero padded)."""
    c2, k, _, c1 = w.shape
    run = k * c1
    n = -(-run // 16) * 16
    g = -(-c2 // 4)
    a = np.zeros((g * 4, k, n), np.int8)
    a[:c2, :, :run] = w.reshape(c2, k, run)
    return a.reshape(g, 4, k, n // 16, 16).transpose(0, 2, 3, 1, 4)


def pack_float(w):
    """OHWI float -> groups of 8 outputs, one run per kernel row, interleaved by input."""
    c2, k, _, c1 = w.shape
    g = -(-c2 // 8)
    a = np.zeros((g * 8, k, k * c1), np.float32)
    a[:c2] = w.reshape(c2, k, k * c1)
    return a.reshape(g, 8, k, k * c1).transpose(0, 2, 3, 1)


@lru_cache(maxsize=1)
def _integer_layers(root):
    """The network and its 63 integer layers: the slow part, and the same for every size of the frame."""
    stats, grid = load_stats(root / "results" / "calibration_full.npz")
    net = IntNetwork(stats, grid, root / "data" / "yolov8n.pt")
    cal = Calibration.load(root / "results" / "calibration.json")
    layers = dict(net.layers)
    for br, key, bits in (("box", "cv2", Bits(out=10)), ("cls", "cv3", Bits(out=8))):
        b = build_branch(br, bits, cal)
        for s in range(3):
            for l in range(3):
                layers[f"model.22.{key}.{s}.{l}"] = b.layers[s][l]
    return net, layers


def export(path, kind="int8", root=Path(__file__).resolve().parents[1], size=640):
    g, feats, box, cls = build_graph()
    views, bufs = plan_views(g)
    integer = kind == "int8"
    out16 = {t for t in box + cls}
    elem = 1 if integer else 4
    offs, total, live, shape = buffer_schedule(g, views, len(bufs), size, elem)
    if integer:
        # the six logit maps hold 16-bit words: they get their own space behind the arena
        extra = {}
        at = (total + 63) // 64 * 64
        for t in box + cls:
            extra[t] = at
            at += views[t].c * (size // views[t].stride) ** 2 * 2
        total = at
    weights, names = load_yolov8n(root / "data" / "yolov8n.pt")
    if integer:
        net, layers = _integer_layers(root)
    blob, recs, meta = _Blob(), [], []

    def view(t):
        v = views[t]
        n = size // v.stride
        off = extra[t] if integer and t in out16 else offs[v.buf] + v.c0 * elem
        return [off, v.c, v.pitch, n]

    for n in g.nodes:
        if n["op"] in ("split", "concat"):
            continue
        r = np.zeros(40, np.int64)
        r[0] = OPS[n["op"]]
        r[1:5] = view(n["i"][0])
        r[5:9] = view(n["i"][1] if n["op"] == "add" else n["i"][0])
        r[9:13] = view(n["o"][0])
        r[13] = {"backbone": 0, "neck": 1, "head": 2}[n["part"]]
        if n["op"] == "conv":
            r[14:17] = n["k"], n["s"], n["act"]
            if integer:
                L = layers[n["name"]]
                r[17] = blob.add(pack_int8(L.weight))
                pad = lambda a: np.concatenate([a, np.zeros(-len(a) % 4, a.dtype)])
                # activations are stored as q - 128 in signed bytes: move the offset into the bias
                r[18] = blob.add(pad(L.bias + 128 * L.weight.reshape(len(L.bias), -1).astype(np.int32).sum(1)).astype(np.int32))
                r[19] = blob.add(pad(L.mul).astype(np.int32))
                r[20] = blob.add(pad(L.shift).astype(np.int32))
                if L.lut is not None:
                    r[21] = blob.add((L.lut.astype(np.int16) - 128).astype(np.int8))
                r[22], r[23] = L.zx - 128, L.out_bits
            else:
                w, b = weights[n["name"]]
                r[17] = blob.add(pack_float(w.transpose(0, 2, 3, 1)))
                r[18] = blob.add(np.concatenate([b, np.zeros(-len(b) % 8, np.float32)]))
        elif n["op"] == "add" and integer:
            r[22] = net.grid[views[n["o"][0]].buf][1] - 128
        recs.append(r)
        meta.append(n["name"])
    data = b"".join(blob.parts)
    head = np.array([int.from_bytes(b"Y8PS", "little"), 1, int(integer), size, len(recs), total, len(data), 0], np.uint32)
    with open(path, "wb") as f:
        f.write(head.tobytes())
        f.write(np.array(recs, np.int64).astype(np.int32).tobytes())
        f.write(b"\0" * (-(32 + 160 * len(recs)) % 64))
        f.write(data)
    return meta, total, len(data)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "build/ps")
    out.mkdir(parents=True, exist_ok=True)
    for k in ("int8", "float32"):
        meta, arena, data = export(out / f"yolov8n_{k}.bin", k)
        print(f"{k:8s} {len(meta)} operations, arena {arena / 2**20:.2f} MiB, weights and tables {data / 2**20:.2f} MiB")
