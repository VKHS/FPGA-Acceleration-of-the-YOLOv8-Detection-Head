"""How wide must the accumulator be? A bound for the trained weights that holds for every possible input.

A partial sum of w*x with x in 0..255 lies between 255 * (sum of the negative weights) and 255 * (sum of the positive
ones), whatever the order of the products. The bias is added at the end. Bits are log2 of the largest magnitude; a signed
register needs one more.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from y8head.fullnet import IntNetwork, load_stats
from y8head.quant import Bits, Calibration, build_branch


def bound(layer):
    w = layer.weight.reshape(layer.weight.shape[0], -1).astype(np.int64)
    pos, neg = 255 * np.maximum(w, 0).sum(1), 255 * np.minimum(w, 0).sum(1)
    b = layer.bias.astype(np.int64)
    return int(max(pos.max(), -neg.min())), int(max((pos + b).max(), -(neg + b).min())), int(np.abs(b).max())


def main():
    cal = Calibration.load(ROOT / "results" / "calibration.json")
    net = IntNetwork(*load_stats(ROOT / "results" / "calibration_full.npz"), ROOT / "data" / "yolov8n.pt")
    layers = dict(net.layers)
    for key, br, bits in (("cv2", "box", Bits(out=10)), ("cv3", "cls", Bits())):
        for s, row in enumerate(build_branch(br, bits, cal).layers):
            layers.update({f"model.22.{key}.{s}.{l}": L for l, L in enumerate(row)})
    rows = {n: dict(zip(("sum", "with_bias", "bias"), bound(L))) for n, L in layers.items()}
    top = max(rows, key=lambda n: max(rows[n]["sum"], rows[n]["with_bias"], rows[n]["bias"]))
    worst = max(rows[top].values())
    out = dict(layers=rows, largest=dict(layer=top, value=worst, bits=float(np.log2(worst)), signed_register=int(np.floor(np.log2(worst))) + 2))
    (ROOT / "results" / "accumulator_bounds.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out["largest"])
    head = {n: r for n, r in rows.items() if "model.22" in n}
    print("head:", max(max(r.values()) for r in head.values()), np.log2(max(max(r.values()) for r in head.values())))


if __name__ == "__main__":
    main()
