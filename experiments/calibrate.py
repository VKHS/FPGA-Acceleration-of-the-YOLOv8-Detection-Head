"""Measure the ranges of the head's tensors on 128 images of VOC2007 trainval (none of them is evaluated)."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from y8head import data
from y8head.onnx_model import FloatReference
from y8head.quant import calibrate

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=128)
    ap.add_argument("--out", default=str(ROOT / "results" / "calibration.json"))
    a = ap.parse_args()
    ds = data.load("voc07trainval", ROOT / "data")
    pick = np.linspace(0, len(ds.images) - 1, a.images).round().astype(int)
    ref = FloatReference(ROOT / "data" / "yolov8n.pt")
    cal = calibrate(ref, (data.to_input(data.read_image(ds.images[i])[0]) for i in pick))
    cal.save(a.out)
    for k, v in cal.table.items():
        print(f"{k:20s} min {v['min']:8.3f}  max {v['max']:8.3f}", "  8-bit scale %.5f zero %d" % tuple(v["grid"]["8"]) if "grid" in v else "")
