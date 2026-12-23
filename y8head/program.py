"""The stream program of the accelerator: what the processor sends for every layer, and what it gets back.

One layer is one packet of 64-bit words, followed by the input pixels:

    2 words            configuration (bit fields below)
    C2 words           per output channel: bias [31:0], multiplier [47:32], shift - 16 [51:48]
    256 words          SiLU table, 2048 bytes, entry i for index i - 1024             (hidden layers only)
    9*NO words x WN    weights: one address holds NO x 8 kernels of 9 bytes
    pixels             CI words of 8 channels per pixel, raster order

Weight address: co*CI + ci for a 3x3 layer (group co of NO outputs, word ci of 8 inputs); co*S + step for a 1x1
layer, where the nine kernel positions carry nine input words at once (S = ceil(CI/9)).

Configuration word 0: W[9:0] H[19:10] CI[26:20] CO[33:27] K1[34] S2[35] SINK[37:36] GATE[39:38] COMPACT[40] LUT[41]
                      ZX[49:42] SCALE[51:50]
Configuration word 1: THR[15:0] (signed) WN[31:16] C2[47:32]
SINK  0 features to the processor, 1 class filter, 2 box decoder
GATE  0 every cell, 1 cells marked in plane M (candidates), 2 cells marked in plane D (candidates and neighbours)
COMPACT the input holds only marked pixels: plane D for a 3x3 layer, plane M for a 1x1 layer

A candidate comes back as two words:  x1[15:0] y1[31:16] x2[47:32] y2[63:48], signed, unit 2^(3-F) pixels;
score logit [15:0], class [23:16], scale [25:24], column [39:32], row [47:40]. A trailer word (count[15:0],
overflow[16], 0xC[63:60]) ends the box layer; the class filter returns only such a trailer.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .graph import SCALES
from .quant import Decode, IntBranch, IntConv, exp_table

NI, NO = 8, 4
FEATURE, CLASS, BOX = 0, 1, 2
ALL, CELLS, DILATED = 0, 1, 2
MAX_CAND = 1024


def steps(c1, k):
    """Clocks per group of NO outputs."""
    ci = -(-c1 // NI)
    return ci if k == 3 else -(-ci // 9)


def pack_weights(w, no=NO):
    """OHWI int8 -> [addresses, no, 8, 9] in the order of the weight memory."""
    c2, k, _, c1 = w.shape
    co, ci = -(-c2 // no), -(-c1 // NI)
    full = np.zeros((co * no, k, k, ci * NI), np.int8)
    full[:c2, :, :, :c1] = w
    if k == 3:
        a = full.reshape(co, no, 9, ci, NI).transpose(0, 3, 1, 4, 2)          # co ci o i k
        return a.reshape(co * ci, no, NI, 9)
    s = -(-ci // 9)
    p = np.zeros((co * no, s * 9, NI), np.int8)
    p[:, :ci] = full.reshape(co * no, ci, NI)
    a = p.reshape(co, no, s, 9, NI).transpose(0, 2, 1, 4, 3)                  # co step o i k
    return a.reshape(co * s, no, NI, 9)


def in_reach(layer: IntConv) -> IntConv:
    """The same layer with every shift at 16 or more, the least the requantiser has.

    Weights of three or four bits have large steps, and large steps want small shifts. Doubling the weights and the bias of
    such a layer and shifting by one bit more gives the same integers: (2 acc mul + 2^s) >> (s + 1) = (acc mul + 2^(s-1)) >> s.
    """
    more = 16 - int(layer.shift.min())
    if more <= 0:
        return layer
    weight, bias = layer.weight.astype(np.int64) << more, layer.bias.astype(np.int64) << more
    assert np.abs(weight).max() <= 127, "this layer needs larger multipliers than the logic has"
    return replace(layer, weight=weight.astype(np.int8), bias=bias.astype(np.int32), shift=layer.shift + more)


def layer_packet(layer: IntConv, h, w, sink=FEATURE, gate=ALL, compact=False, scale=0, thr=0, no=NO, stride2=False):
    layer = in_reach(layer)
    c2, k, _, c1 = layer.weight.shape
    ci, co = -(-c1 // NI), -(-c2 // no)
    weights = pack_weights(layer.weight, no)
    has_lut = layer.lut is not None
    f = lambda v, lo: int(v) << lo
    c0 = (f(w, 0) | f(h, 10) | f(ci, 20) | f(co, 27) | f(k == 1, 34) | f(stride2, 35) | f(sink, 36) | f(gate, 38)
          | f(compact, 40) | f(has_lut, 41) | f(layer.zx, 42) | f(scale, 50))
    c1w = (int(thr) & 0xFFFF) | f(len(weights), 16) | f(co * no, 32)
    assert layer.shift.min() >= 16 and layer.shift.max() <= 31, (layer.shift.min(), layer.shift.max())
    assert np.abs(layer.bias.astype(np.int64)).max() < 2**24, "the accumulators have 25 bits"
    assert not has_lut or len(layer.lut) == 2048
    pad = lambda a: np.concatenate([a, np.zeros(co * no - c2, a.dtype)])
    prm = (pad(layer.bias.astype(np.int64)) & 0xFFFFFFFF) | (pad(layer.mul.astype(np.int64)) << 32) | (
        (pad(np.where(layer.shift, layer.shift - 16, 0).astype(np.int64))) << 48)
    parts = [np.array([c0, c1w], np.uint64), prm.astype(np.uint64)]
    if has_lut:
        parts.append(np.frombuffer(layer.lut.astype(np.uint8).tobytes(), np.uint64))
    parts.append(np.frombuffer(np.ascontiguousarray(weights).tobytes(), np.uint64))
    return np.concatenate(parts)


def pixels(x):
    """HWC uint8 map -> 64-bit words, channels padded to a multiple of 8."""
    h, w, c = x.shape
    ci = -(-c // NI)
    p = np.zeros((h * w, ci * NI), np.uint8)
    p[:, :c] = x.reshape(h * w, c)
    return np.frombuffer(p.tobytes(), np.uint64)


def head_program(box: IntBranch, cls: IntBranch, conf_thr: float, gated=True, size=640, no=NO):
    """Packets of the 18 layers in the order they run: for each scale the class branch, then the box branch.

    Returns [dict(name, packet, source)] where source names the map the layer reads ('P3' or the previous layer).
    """
    import math

    thr = math.floor(math.log(conf_thr / (1 - conf_thr)) * 2.0**cls.frac)
    out = []
    for s, p in enumerate(SCALES):
        n = size // (8 << s)
        for br, b in (("cls", cls), ("box", box)):
            src = p
            for l, layer in enumerate(b.layers[s]):
                kw = dict(scale=s, no=no)
                if br == "cls" and l == 2 and gated:
                    kw.update(sink=CLASS, thr=thr)
                if br == "box" and gated:
                    kw.update(gate=DILATED if l == 0 else CELLS, compact=l > 0)
                    if l == 2:
                        kw.update(sink=BOX)
                name = f"{p}.{br}{l + 1}"
                out.append(dict(name=name, source=src, scale=s, branch=br, pos=l + 1, n=n, packet=layer_packet(layer, n, n, **kw),
                                shape=(n, n, layer.weight.shape[0]), gated=gated))
                src = name
    return out


def golden_head(feats_q, box: IntBranch, cls: IntBranch, dec: Decode, conf_thr: float, size=640):
    """Reference result of the whole feature-to-box accelerator: per-layer maps, marks and candidate records."""
    import math

    from . import core

    thr = math.floor(math.log(conf_thr / (1 - conf_thr)) * 2.0**cls.frac)
    table = exp_table(box.bits.out, box.frac, dec.exp)
    maps, records = {}, []
    for s, p in enumerate(SCALES):
        n = size // (8 << s)
        x = feats_q[s]
        for l, layer in enumerate(cls.layers[s]):
            x = core.conv(x, layer)
            maps[f"{p}.cls{l + 1}"] = x
        z = x.reshape(n * n, -1)
        best = z.argmax(1)
        score = z[np.arange(n * n), best]
        cells = np.flatnonzero(score > thr)[:MAX_CAND]
        m = np.zeros((n, n), bool)
        m.reshape(-1)[cells] = True
        pad = np.pad(m, 1)
        d = np.zeros_like(m)
        for dy in range(3):
            for dx in range(3):
                d |= pad[dy:dy + n, dx:dx + n]
        maps[f"{p}.M"], maps[f"{p}.D"] = m, d
        x = feats_q[s]
        for l, layer in enumerate(box.layers[s]):
            x = core.conv(x, layer)
            maps[f"{p}.box{l + 1}"] = x
        dist = core.dfl_int(x.reshape(n * n, -1)[cells], table, dec.frac)
        cy, cx = np.divmod(cells, n)
        ax, ay = (2 * cx + 1) << (dec.frac - 1), (2 * cy + 1) << (dec.frac - 1)
        xyxy = np.stack([ax - dist[:, 0], ay - dist[:, 1], ax + dist[:, 2], ay + dist[:, 3]], 1) << s
        for q, c in enumerate(cells):
            records.append((*xyxy[q], int(score[c]), int(best[c]), s, int(cx[q]), int(cy[q])))
    return maps, np.array(records, np.int64).reshape(-1, 9)


def record_words(rec):
    """Candidate records -> the words the accelerator sends."""
    out = []
    for x1, y1, x2, y2, score, c, s, cx, cy in rec.tolist():
        out.append((x1 & 0xFFFF) | (y1 & 0xFFFF) << 16 | (x2 & 0xFFFF) << 32 | (y2 & 0xFFFF) << 48)
        out.append((score & 0xFFFF) | c << 16 | s << 24 | cx << 32 | cy << 40)
    return np.array(out, np.uint64)


def parse_records(words, frac, cls_frac):
    """The record words -> (boxes in network pixels, class logits, classes)."""
    w = np.asarray(words, np.uint64).reshape(-1, 2)
    c = np.frombuffer(w[:, 0].tobytes(), np.int16).reshape(-1, 4).astype(np.float32) * 2.0 ** (3 - frac)
    f = np.frombuffer(w[:, 1].tobytes(), np.int16).reshape(-1, 4)
    return c, f[:, 0].astype(np.float32) * 2.0**-cls_frac, (f[:, 1] & 0xFF).astype(np.int32)
