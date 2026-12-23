"""Backbone and neck as a program for the accelerator: 51 packets, the maps they share, and the operations between them.

The head keeps its own program (program.py). Here every step names views of buffers:

    buffer   a map of `pitch` channels per pixel; tensors that meet in a concatenation are channel ranges of one buffer
    view     (buffer, first channel, channels): what a layer reads or writes. Narrower than its buffer, it is strided in
             memory: a run of words for every pixel, then a gap. The DMA of the overlay moves such a view in one transfer.
    step     a layer in the logic, or a 5 x 5 maximum or an upsampling on the processor

The six additions of the network are layers as well, 1 x 1 convolutions whose weights are two identity matrices side by side:
the two summands always lie next to each other in one buffer, so a single view holds both (addition(), below).

Buffers that only the logic touches lie in one arena and share memory when their lifetimes do not overlap. A buffer that the
processor reads or writes gets memory of its own, because the processor keeps its caches in order buffer by buffer.

Everything scales with the image: sizes and offsets are stored in bytes per cell of the coarsest grid (stride 32) and are
multiplied by the number of those cells, (size / 32)^2. The width and height fields of the headers are filled in then, too.
"""
from __future__ import annotations

import numpy as np

from .fullnet import IntNetwork, plan_views
from .program import layer_packet
from .quant import IntConv

CONV, POOL, UPSAMPLE = range(3)
KIND = {"conv": CONV, "add": CONV, "maxpool": POOL, "upsample": UPSAMPLE}
IMAGE_PITCH = 8                      # a pixel of the image fills one word: red, green, blue and five empty bytes
CLIP = np.clip(np.arange(-1024, 1024), 0, 255).astype(np.uint8)


def addition(channels, zero):
    """a + b - zero, limited to 0..255, as a layer whose input holds the channels of a and then those of b.

    Weights of 64 and a multiplier of 2^15 / 2^21 cancel out, the bias subtracts the zero point, and in place of the SiLU
    table stands the limiter. The integers are those of IntNetwork's addition.
    """
    one = np.eye(channels, dtype=np.int8) * np.int8(64)
    same = lambda v: np.full(channels, v, np.int32)
    return IntConv(np.concatenate([one, one], 1).reshape(channels, 1, 1, 2 * channels), same(-64 * zero), same(1 << 15), same(21), 0, CLIP, 11, 8)


def network_program(net: IntNetwork):
    """Arrays of the program file: words, starts, steps, views, buffers, features, names (see below)."""
    g = net.g
    views, channels = plan_views(g)
    pitch = [IMAGE_PITCH if c == 3 else c for c in channels]
    body = [n for n in g.nodes if n["part"] != "head" and n["op"] in KIND]
    end = len(body)                                      # the head runs after the last step and reads P3, P4, P5
    first, last, stride, shared = {}, {}, {}, {}
    table, index, steps, words, names = [], {}, [], [], []

    def view(tensor, channels=None):
        v = views[tensor]
        key = (v.buf, v.c0, channels or (IMAGE_PITCH if tensor == "image" else v.c))
        if key not in index:
            index[key] = len(table)
            table.append(key)
        stride[v.buf] = v.stride
        return index[key]

    for i, n in enumerate(body):
        a, y, header = view(n["i"][0]), view(n["o"][0]), -1
        for t in (*n["i"], *n["o"]):
            u = views[t].buf
            first.setdefault(u, i)
            last[u] = i
            shared[u] = shared.get(u, False) or KIND[n["op"]] != CONV or t == "image"
        if n["op"] == "add":
            p, q, r = (views[t] for t in (*n["i"], *n["o"]))
            assert p.buf == q.buf == r.buf and q.c0 == r.c0 == p.c0 + p.c, "the summands do not lie side by side"
            a, layer = view(n["i"][0], 2 * p.c), addition(p.c, net.grid[p.buf][1])
        elif n["op"] == "conv":
            layer = net.layers[n["name"]]
        if KIND[n["op"]] == CONV:
            header = len(words)
            words.append(layer_packet(layer, 0, 0, stride2=n["op"] == "conv" and n["s"] == 2))
        steps.append((KIND[n["op"]], header, a, y))
        names.append(n["name"])
    features = [view(t) for t in net.feats]
    for t in net.feats:
        last[views[t].buf] = end
    used = sorted(first)
    number = {u: k for k, u in enumerate(used)}
    size = {u: pitch[u] * (32 // stride[u]) ** 2 for u in used}
    offset = arena({u: (size[u], first[u], last[u]) for u in used if not shared[u]})
    return dict(words=np.concatenate(words), starts=np.concatenate([[0], np.cumsum([len(w) for w in words])]).astype(np.int32),
                steps=np.array(steps, np.int32), names=np.array(names),
                views=np.array([(number[u], c0, c) for u, c0, c in table], np.int32),
                buffers=np.array([(pitch[u], stride[u], int(shared[u]), offset.get(u, 0)) for u in used], np.int32),
                arena=max(offset[u] + size[u] for u in offset), features=np.array(features, np.int32))


def arena(items):
    """First fit, largest first. items: {name: (size, first step, last step)}. Returns {name: offset}."""
    placed = {}
    for u in sorted(items, key=lambda u: -items[u][0]):
        size, a, b = items[u]
        at = 0
        for lo, hi in sorted((placed[q], placed[q] + items[q][0]) for q in placed if items[q][1] <= b and a <= items[q][2]):
            if at + size <= lo:
                break
            at = max(at, hi)
        placed[u] = at
    return placed
