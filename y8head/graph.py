"""YOLOv8n as a flat list of operations.

One list serves every consumer: the ONNX builder, the ARM engine of the PS-only version, the 8-bit
quantiser and the operation counts of the documentation. A node is a dict with

    op     conv | split | add | maxpool | upsample | concat
    name   the module path of the checkpoint for convolutions, a derived name otherwise
    i, o   names of the input and output tensors
    part   backbone | neck | head
    and, for a convolution, c1, c2, k, s, p, act (True: SiLU follows)
"""
from __future__ import annotations

from dataclasses import dataclass, field

REG_MAX = 16
NC = 80
STRIDES = (8, 16, 32)
SCALES = ("P3", "P4", "P5")
HEAD_CHANNELS = (64, 128, 256)
BOX_CHANNELS, CLS_CHANNELS = 64, 80


@dataclass
class Graph:
    nodes: list = field(default_factory=list)
    channels: dict = field(default_factory=dict)
    stride: dict = field(default_factory=dict)

    def conv(self, name, x, c2, k=1, s=1, act=True, part="backbone", out=None):
        out = out or name
        self.nodes.append(dict(op="conv", name=name, i=[x], o=[out], part=part,
                               c1=self.channels[x], c2=c2, k=k, s=s, p=k // 2, act=act))
        self.channels[out], self.stride[out] = c2, self.stride[x] * s
        return out

    def other(self, op, name, xs, outs, channels, part, stride=None, **kw):
        self.nodes.append(dict(op=op, name=name, i=list(xs), o=list(outs), part=part, **kw))
        for o, c in zip(outs, channels):
            self.channels[o], self.stride[o] = c, stride or self.stride[xs[0]]
        return outs[0] if len(outs) == 1 else outs

    def c2f(self, name, x, c2, n, shortcut, part):
        """Two 1x1 convolutions around n bottlenecks; every intermediate result is concatenated."""
        c = c2 // 2
        y = self.conv(f"{name}.cv1", x, 2 * c, part=part)
        a, b = self.other("split", f"{name}.split", [y], [f"{name}.a", f"{name}.b"], [c, c], part)
        parts, last = [a, b], b
        for j in range(n):
            t = self.conv(f"{name}.m.{j}.cv1", last, c, 3, part=part)
            t = self.conv(f"{name}.m.{j}.cv2", t, c, 3, part=part)
            if shortcut:
                t = self.other("add", f"{name}.m.{j}.add", [last, t], [f"{name}.m.{j}.add"], [c], part)
            parts.append(t)
            last = t
        z = self.other("concat", f"{name}.cat", parts, [f"{name}.cat"], [(2 + n) * c], part)
        return self.conv(f"{name}.cv2", z, c2, part=part, out=name)


def build_graph() -> tuple[Graph, list, list, list]:
    """Return (graph, head inputs [P3, P4, P5], box outputs, class outputs)."""
    g = Graph()
    g.channels["image"], g.stride["image"] = 3, 1
    x = g.conv("model.0", "image", 16, 3, 2)
    x = g.conv("model.1", x, 32, 3, 2)
    x = g.c2f("model.2", x, 32, 1, True, "backbone")
    x = g.conv("model.3", x, 64, 3, 2)
    l4 = g.c2f("model.4", x, 64, 2, True, "backbone")
    x = g.conv("model.5", l4, 128, 3, 2)
    l6 = g.c2f("model.6", x, 128, 2, True, "backbone")
    x = g.conv("model.7", l6, 256, 3, 2)
    x = g.c2f("model.8", x, 256, 1, True, "backbone")
    y = g.conv("model.9.cv1", x, 128)  # SPPF
    ys = [y]
    for j in range(3):
        ys.append(g.other("maxpool", f"model.9.m{j}", [ys[-1]], [f"model.9.m{j}"], [128], "backbone", k=5))
    z = g.other("concat", "model.9.cat", ys, ["model.9.cat"], [512], "backbone")
    l9 = g.conv("model.9.cv2", z, 256, out="model.9")
    up = lambda n, x: g.other("upsample", n, [x], [n], [g.channels[x]], "neck", stride=g.stride[x] // 2)
    cat = lambda n, xs: g.other("concat", n, xs, [n], [sum(g.channels[t] for t in xs)], "neck")
    l12 = g.c2f("model.12", cat("model.11", [up("model.10", l9), l6]), 128, 1, False, "neck")
    p3 = g.c2f("model.15", cat("model.14", [up("model.13", l12), l4]), 64, 1, False, "neck")
    x = g.conv("model.16", p3, 64, 3, 2, part="neck")
    p4 = g.c2f("model.18", cat("model.17", [x, l12]), 128, 1, False, "neck")
    x = g.conv("model.19", p4, 128, 3, 2, part="neck")
    p5 = g.c2f("model.21", cat("model.20", [x, l9]), 256, 1, False, "neck")
    box, cls = [], []
    for s, feat in enumerate((p3, p4, p5)):
        for branch, c, n_out, outs in (("cv2", BOX_CHANNELS, 4 * REG_MAX, box), ("cv3", CLS_CHANNELS, NC, cls)):
            t = g.conv(f"model.22.{branch}.{s}.0", feat, c, 3, part="head")
            t = g.conv(f"model.22.{branch}.{s}.1", t, c, 3, part="head")
            outs.append(g.conv(f"model.22.{branch}.{s}.2", t, n_out, 1, act=False, part="head"))
    return g, [p3, p4, p5], box, cls


def conv_table(imgsz=640) -> list[dict]:
    """Shape, weights and multiply-accumulates of every convolution at the given input size."""
    g, *_ = build_graph()
    rows = []
    for n in g.nodes:
        if n["op"] != "conv":
            continue
        hin, hout = imgsz // g.stride[n["i"][0]], imgsz // g.stride[n["o"][0]]
        w = n["c1"] * n["c2"] * n["k"] ** 2
        rows.append(dict(name=n["name"], part=n["part"], k=n["k"], s=n["s"], c1=n["c1"], c2=n["c2"],
                         h_in=hin, h_out=hout, weights=w, macs=w * hout * hout,
                         act_in=n["c1"] * hin * hin, act_out=n["c2"] * hout * hout))
    return rows


def head_layers(imgsz=640) -> list[dict]:
    """The 18 convolutions of the head with their scale (0..2), branch (box/cls) and position (1..3)."""
    rows = []
    for r in conv_table(imgsz):
        if r["part"] != "head":
            continue
        _, _, branch, scale, pos = r["name"].split(".")
        rows.append(dict(r, branch={"cv2": "box", "cv3": "cls"}[branch], scale=int(scale), pos=int(pos) + 1))
    return rows
