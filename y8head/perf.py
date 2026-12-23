"""Clock counts of the accelerator. Equal to the RTL simulation, clock for clock (sim/test_clocks.py)."""
from __future__ import annotations

import numpy as np

from . import core
from .graph import conv_table, head_layers
from .program import NI

OVERHEAD = 70        # configuration (4), PREP (1), DRAIN (64), TAIL (1)


def load_clocks(c1, c2, k, hidden, no=4):
    """Parameters, SiLU table and weights of one layer."""
    ci, co = -(-c1 // NI), -(-c2 // no)
    depth = co * (ci if k == 3 else -(-ci // 9))
    return co * no + 512 * hidden + 9 * no * depth


def layer_clocks(w, c1, c2, k, hidden=True, no=4, s2=False, gate=None, present=None, marks=None):
    """(total, RUN) clocks of one layer; w: width = height of its input; marks: candidates of a class-filter layer."""
    ci, co = -(-c1 // NI), -(-c2 // no)
    run, _ = core.run_clocks(w, w, ci, co, k == 1, s2, gate, present)
    t = load_clocks(c1, c2, k, hidden, no) + OVERHEAD + run
    if marks is not None:
        t += 128 + 5 * marks
    return t, run


def head_clocks(masks=None, no=4, size=640, per_layer=False):
    """Clocks of the 18 layers. masks: [(M, D)] per scale for the gated box branch, None for a dense head."""
    out = {}
    for r in head_layers(size):
        s, hidden = r["scale"], r["pos"] < 3
        kw = {}
        if masks is not None:
            m, d = masks[s]
            if r["branch"] == "cls" and not hidden:
                kw["marks"] = int(m.sum())
            if r["branch"] == "box":
                if not m.any():
                    continue
                kw = dict(gate=d if r["pos"] == 1 else m, present=None if r["pos"] == 1 else d if r["pos"] == 2 else m)
        out[f"P{s + 3}.{r['branch']}{r['pos']}"] = layer_clocks(r["h_in"], r["c1"], r["c2"], r["k"], hidden, no, **kw)[0]
    return out if per_layer else sum(out.values())


def dilate(m):
    p = np.pad(m, 1)
    d = np.zeros_like(m)
    for dy in range(3):
        for dx in range(3):
            d |= p[dy:dy + m.shape[0], dx:dx + m.shape[1]]
    return d


def addition_clocks(no=4, size=640):
    """The six additions of the backbone, 1 x 1 convolutions over both summands (network_program.py)."""
    from .graph import build_graph

    g, *_ = build_graph()
    adds = [n["o"][0] for n in g.nodes if n["op"] == "add"]
    return sum(layer_clocks(size // g.stride[t], 2 * g.channels[t], g.channels[t], 1, True, no)[0] for t in adds)


def network_clocks(no=4, size=640):
    """Every convolution of YOLOv8n on the same engine, part by part."""
    out = {"backbone": 0, "neck": 0, "head": 0}
    for r in conv_table(size):
        out[r["part"]] += layer_clocks(r["h_in"], r["c1"], r["c2"], r["k"], not r["name"].endswith(".2") or r["part"] != "head", no, s2=r["s"] == 2)[0]
    return out
