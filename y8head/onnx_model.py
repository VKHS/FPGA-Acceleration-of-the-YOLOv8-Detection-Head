"""Floating-point reference: YOLOv8n written as ONNX graphs from the checkpoint's weights.

features.onnx   image -> P3, P4, P5           (backbone and neck: what feeds the detection head)
head.onnx       P3, P4, P5 -> box and class logits of the three scales
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from .graph import SCALES, build_graph
from .weights import load_yolov8n


def _nodes(nodes, weights):
    out, init = [], []

    def tensor(name, a):
        init.append(numpy_helper.from_array(a, name))
        return name

    tensor("up_scales", np.array([1, 1, 2, 2], np.float32))
    for n in nodes:
        i, o, name = n["i"], n["o"], n["name"]
        if n["op"] == "conv":
            w, b = weights[name]
            y = o[0] + ":pre" if n["act"] else o[0]
            out.append(helper.make_node(
                "Conv", [i[0], tensor(name + ".w", w), tensor(name + ".b", b)], [y], name=name,
                kernel_shape=[n["k"]] * 2, strides=[n["s"]] * 2, pads=[n["p"]] * 4))
            if n["act"]:
                out.append(helper.make_node("Sigmoid", [y], [y + ":s"], name=name + ".sig"))
                out.append(helper.make_node("Mul", [y, y + ":s"], [o[0]], name=name + ".silu"))
        elif n["op"] == "split":
            out.append(helper.make_node("Split", i, o, name=name, axis=1, num_outputs=2))
        elif n["op"] == "add":
            out.append(helper.make_node("Add", i, o, name=name))
        elif n["op"] == "concat":
            out.append(helper.make_node("Concat", i, o, name=name, axis=1))
        elif n["op"] == "maxpool":
            k = n["k"]
            out.append(helper.make_node("MaxPool", i, o, name=name, kernel_shape=[k, k], strides=[1, 1], pads=[k // 2] * 4))
        elif n["op"] == "upsample":
            out.append(helper.make_node("Resize", [i[0], "", "up_scales"], o, name=name, mode="nearest",
                                        nearest_mode="floor", coordinate_transformation_mode="asymmetric"))
        else:
            raise ValueError(n["op"])
    return out, init


def _model(nodes, init, inputs, outputs, name):
    vi = lambda n, c: helper.make_tensor_value_info(n, TensorProto.FLOAT, ["n", c, None, None])
    used = {x for n in nodes for x in n.input}
    g = helper.make_graph(nodes, name, [vi(*t) for t in inputs], [vi(*t) for t in outputs],
                          [t for t in init if t.name in used])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    return m


def build_models(weights_path="data/yolov8n.pt"):
    weights, names = load_yolov8n(weights_path)
    g, feats, box, cls = build_graph()
    body = [n for n in g.nodes if n["part"] != "head"]
    head = [n for n in g.nodes if n["part"] == "head"]
    ch = g.channels
    features = _model(*_nodes(body, weights), [("image", 3)], [(f, ch[f]) for f in feats], "yolov8n_features")
    taps = [o for n in head for o in n["o"]]
    headm = _model(*_nodes(head, weights), [(f, ch[f]) for f in feats], [(t, ch[t]) for t in taps], "yolov8n_head")
    return features, headm, names


class FloatReference:
    """Runs the two graphs. Feature maps are returned as HWC float32 arrays, one per scale."""

    def __init__(self, weights_path="data/yolov8n.pt", threads=2):
        features, head, self.names = build_models(weights_path)
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.log_severity_level = 3
        self._path, self._options = weights_path, o
        mk = lambda m: ort.InferenceSession(m.SerializeToString(), o, providers=["CPUExecutionProvider"])
        self._body, self._head = mk(features), mk(head)
        _, self.feat_names, self.box_names, self.cls_names = build_graph()

    def body_taps(self, image):
        """Output of every convolution (after its SiLU) and addition of the backbone and neck, as HWC maps."""
        if not hasattr(self, "_taps"):
            weights, _ = load_yolov8n(self._path)
            g, *_ = build_graph()
            body = [n for n in g.nodes if n["part"] != "head"]
            names = [n["o"][0] for n in body if n["op"] in ("conv", "add")]
            m = _model(*_nodes(body, weights), [("image", 3)], [(t, g.channels[t]) for t in names], "yolov8n_taps")
            self._taps = ort.InferenceSession(m.SerializeToString(), self._options, providers=["CPUExecutionProvider"])
        outs = self._taps.run(None, {"image": image[None].astype(np.float32)})
        return {o.name: a[0].transpose(1, 2, 0) for o, a in zip(self._taps.get_outputs(), outs)}

    def features(self, image):
        """image: [3, H, W] in 0..1."""
        y = self._body.run(None, {"image": image[None].astype(np.float32)})
        return [a[0].transpose(1, 2, 0) for a in y]

    def head(self, feats, taps=False):
        """HWC features -> ([box logits per scale], [class logits per scale]) as [cells, channels] arrays."""
        feed = {n: f.transpose(2, 0, 1)[None].astype(np.float32) for n, f in zip(self.feat_names, feats)}
        names = None if taps else self.box_names + self.cls_names
        outs = self._head.run(names, feed)
        if taps:
            return {o.name: a[0].transpose(1, 2, 0) for o, a in zip(self._head.get_outputs(), outs)}
        flat = [a[0].transpose(1, 2, 0).reshape(-1, a.shape[1]) for a in outs]
        return flat[:3], flat[3:]


def save_models(folder="build/onnx", weights_path="data/yolov8n.pt"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f, h, _ = build_models(weights_path)
    onnx.save(f, folder / "features.onnx")
    onnx.save(h, folder / "head.onnx")
    return folder


__all__ = ["FloatReference", "build_models", "save_models", "SCALES"]
