"""Ranges and moments of every feature map of the backbone and neck, on the same 128 calibration images."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from y8head import data
from y8head.fullnet import buffer_grids, calibrate_full, save_stats
from y8head.onnx_model import FloatReference
from y8head.quant import Calibration

if __name__ == "__main__":
    ds = data.load("voc07trainval", ROOT / "data")
    pick = np.linspace(0, len(ds.images) - 1, 128).round().astype(int)
    ref = FloatReference(ROOT / "data" / "yolov8n.pt")
    stats = calibrate_full(ref.body_taps, (data.to_input(data.read_image(ds.images[i])[0]) for i in pick))
    grid = buffer_grids(stats, Calibration.load(ROOT / "results" / "calibration.json"))
    save_stats(ROOT / "results" / "calibration_full.npz", stats, grid)
    print(len(stats), "tensors,", len(grid), "buffers")
