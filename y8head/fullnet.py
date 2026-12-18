"""The whole of YOLOv8n in 8-bit integers, for the version that runs entirely on the processor.

Every feature map lives in a buffer; tensors that meet in a concatenation share one buffer and therefore one scale, so
concatenation, splitting, pooling and upsampling move no data and need no arithmetic, and a residual addition is
q = sat(q1 + q2 - z). The head uses the very same integer layers as the accelerator: its logits are identical words.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import core
from .graph import build_graph
from .quant import Calibration, _best_grid, make_layer
from .weights import load_yolov8n


@dataclass
class View:
    """A tensor: channels [c0, c0 + c) of a buffer whose pixels are `pitch` channels apart."""
    buf: int
    c0: int
    c: int
    pitch: int
    stride: int


def plan_views(g):
    """Assign every tensor of the graph to a channel range of a buffer. Returns ({tensor: View}, [channels per buffer])."""
    parent = {}      # tensor -> (container tensor, channel offset)
    for n in g.nodes:
        if n["op"] == "concat":
            off = 0
            for x in n["i"]:
                parent.setdefault(x, (n["o"][0], off))
                off += g.channels[x]
        elif n["op"] == "add":
            parent[n["i"][1]] = (n["o"][0], 0)       # the convolution in front of the addition writes in place
    for n in g.nodes:
        if n["op"] == "split":                        # the halves of y sit side by side at the head of the concatenation
            y, (a, b) = n["i"][0], n["o"]
            assert parent[a][0] == parent[b][0] and parent[b][1] == parent[a][1] + g.channels[a]
            parent[y] = parent[a]
    views, bufs, index = {}, [], {}

    def locate(t):
        off = 0
        while t in parent:
            t, o = parent[t]
            off += o
        return t, off

    for t, c in g.channels.items():
        root, off = locate(t)
        if root not in index:
            index[root] = len(bufs)
            bufs.append(g.channels[root])
        views[t] = View(index[root], off, c, g.channels[root], g.stride[t])
    return views, bufs


def buffer_schedule(g, views, n_buf, size=640, bytes_per=1):
    """First and last use of every buffer, and a first-fit arena: (offsets, total bytes, live bytes per node)."""
    first, last, shape = [None] * n_buf, [0] * n_buf, [0] * n_buf
    for i, n in enumerate(g.nodes):
        for t in n["i"] + n["o"]:
            v = views[t]
            first[v.buf] = i if first[v.buf] is None else first[v.buf]
            last[v.buf] = i
            shape[v.buf] = v.pitch * (size // v.stride) ** 2 * bytes_per
    _, feats, box, cls = build_graph()
    for t in box + cls:
        last[views[t].buf] = len(g.nodes)
    order = sorted(range(n_buf), key=lambda b: -shape[b])
    offs, placed = [0] * n_buf, []
    for b in order:
        busy = sorted((offs[q], offs[q] + shape[q]) for q in placed if not (last[q] < first[b] or last[b] < first[q]))
        at = 0
        for lo, hi in busy:
            if at + shape[b] <= lo:
                break
            at = max(at, hi)
        offs[b] = (at + 63) // 64 * 64
        placed.append(b)
    live = [sum(shape[b] for b in range(n_buf) if first[b] <= i <= last[b]) for i in range(len(g.nodes))]
    return offs, max(o + s for o, s in zip(offs, shape)), live, shape


def calibrate_full(reference_taps, inputs, per_image=2048, seed=0):
    """reference_taps(x) -> {tensor: HWC float map} for every convolution and addition. Moments and samples per tensor."""
    rng = np.random.default_rng(seed)
    acc = {}
    for x in inputs:
        for name, a in reference_taps(x).items():
            f = a.reshape(-1, a.shape[-1]).astype(np.float64)
            d = acc.setdefault(name, dict(n=0, sum=0.0, sq=0.0, max=-np.inf, sample=[]))
            d["n"] += len(f)
            d["sum"] = d["sum"] + f.sum(0)
            d["sq"] = d["sq"] + (f * f).sum(0)
            d["max"] = max(d["max"], float(f.max()))
            d["sample"].append(rng.choice(f.ravel(), min(per_image, f.size), replace=False).astype(np.float32))
    return {k: dict(mean=d["sum"] / d["n"], second=d["sq"] / d["n"], max=d["max"], sample=np.concatenate(d["sample"])) for k, d in acc.items()}


def buffer_grids(stats, calib: Calibration):
    """One scale and zero point per buffer; the head's inputs keep the grids that the accelerator expects."""
    g, feats, *_ = build_graph()
    views, _ = plan_views(g)
    members, grid = {}, {}
    for t, v in views.items():
        members.setdefault(v.buf, []).append(t)
    head_in = {t: calib.activation(p, 8) for t, p in zip(feats, ("P3", "P4", "P5"))}
    for b, ts in members.items():
        known = [head_in[t] for t in ts if t in head_in]
        s = [stats[t] for t in ts if t in stats]
        if "image" in ts:
            grid[b] = (1 / 255.0, 0)                 # the pixels themselves: no normalisation step is left
        elif known:
            grid[b] = known[0]
        elif s:
            grid[b] = _best_grid(np.concatenate([d["sample"] for d in s]), max(d["max"] for d in s), 8)
    return grid


def save_stats(path, stats, grid):
    out = {f"mean/{k}": d["mean"].astype(np.float32) for k, d in stats.items()}
    out.update({f"second/{k}": d["second"].astype(np.float32) for k, d in stats.items()})
    out["grid"] = np.array([(b, s, z) for b, (s, z) in grid.items()], np.float64)
    np.savez_compressed(path, **out)


def load_stats(path="results/calibration_full.npz"):
    z = np.load(path)
    stats = {k[5:]: dict(mean=z[k], second=z["second/" + k[5:]]) for k in z.files if k.startswith("mean/")}
    return stats, {int(b): (float(s), int(zp)) for b, s, zp in z["grid"]}


class IntNetwork:
    """Reference model of the 8-bit network: used for its accuracy, and as the expected result of the ARM engine."""

    def __init__(self, stats, grid, weights_path="data/yolov8n.pt"):
        self.g, self.feats, self.box, self.cls = build_graph()
        self.views, self.bufs = plan_views(self.g)
        weights, self.names = load_yolov8n(weights_path)
        self.grid = grid
        self.layers = {}
        moments = self._moments(stats)
        for n in self.g.nodes:
            if n["op"] != "conv" or n["part"] == "head":
                continue
            w, b = weights[n["name"]]
            sx, zx = self.grid[self.views[n["i"][0]].buf]
            sy, zy = self.grid[self.views[n["o"][0]].buf]
            mean, second = moments(n["i"][0])
            self.layers[n["name"]] = make_layer(w, b, sx, zx, 8, 8, mean=mean, energy=second, hidden=(sy, zy, 8, 11))
            self.layers[n["name"]].stride = n["s"]

    def _moments(self, stats):
        g = self.g
        prod = {o: n for n in g.nodes for o in n["o"]}

        def get(t):
            if t == "image":
                return np.full(3, 0.45), np.full(3, 0.27)
            if t in stats:
                return stats[t]["mean"], stats[t]["second"]
            n = prod[t]
            parts = [get(x) for x in n["i"]]
            if n["op"] == "concat":
                return tuple(np.concatenate([p[i] for p in parts]) for i in (0, 1))
            if n["op"] == "split":
                c = g.channels[t]
                k = slice(0, c) if t.endswith(".a") else slice(c, 2 * c)
                return tuple(parts[0][i][k] for i in (0, 1))
            return parts[0]          # pooling and upsampling: close enough for a bias correction
        return get

    def run(self, rgb, taps=None):
        """rgb: [640, 640, 3] uint8. Returns the three integer feature maps of the neck."""
        size = rgb.shape[0]
        buf = {}
        for t, v in self.views.items():
            if v.buf not in buf:
                n = size // v.stride
                buf[v.buf] = np.zeros((n, n, v.pitch), np.uint8)
        at = lambda t: buf[self.views[t].buf][:, :, self.views[t].c0:self.views[t].c0 + self.views[t].c]
        at("image")[:] = rgb
        for n in self.g.nodes:
            if n["part"] == "head":
                continue
            x, y = at(n["i"][0]), at(n["o"][0])
            if n["op"] == "conv":
                y[:] = core.conv(x, self.layers[n["name"]])
            elif n["op"] == "add":
                z = self.grid[self.views[n["o"][0]].buf][1]
                y[:] = np.clip(at(n["i"][0]).astype(np.int32) + at(n["i"][1]) - z, 0, 255)
            elif n["op"] == "maxpool":
                y[:] = _maxpool(x, n["k"])
            elif n["op"] == "upsample":
                y[:] = x.repeat(2, 0).repeat(2, 1)
            if taps is not None:
                taps[n["name"]] = np.array(y)
        return [np.array(at(t)) for t in self.feats]


def _maxpool(x, k):
    p = k // 2
    a = np.pad(x, ((p, p), (p, p), (0, 0)))
    r = np.lib.stride_tricks.sliding_window_view(a, k, 0).max(-1)
    return np.lib.stride_tricks.sliding_window_view(r, k, 1).max(-1)


__all__ = ["IntNetwork", "View", "buffer_grids", "buffer_schedule", "calibrate_full", "load_stats", "plan_views", "save_stats"]
