"""Write what the detector on the board needs into pynq/files/: the 18 layer headers and the model file of the processor engine.

    python3 pynq/export_program.py [--conf 0.25]

Runs on the board as well as on a PC; setup_board.py calls it. Both files contain weights of YOLOv8n and are therefore not stored in the
repository.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from y8head import export_ps
from y8head.program import NI, head_program
from y8head.quant import Bits, Calibration, build_branch


def export(out, conf=0.25, gated=True, size=640, weights=None, names=None):
    """The program as one .npz: words of all headers, and one row per layer. `weights`: instead of the pretrained ones."""
    cal = Calibration.load(ROOT / "results" / "calibration.json")
    box = build_branch("box", Bits(out=10 if gated else 8), cal, weights)
    cls = build_branch("cls", Bits(), cal, weights)
    prog = head_program(box, cls, conf, gated, size)
    index = {p["name"]: i for i, p in enumerate(prog)}
    rows = []
    for p in prog:
        words = p["packet"]
        c1 = int(words[0]) >> 20 & 0x7F                       # words per input pixel
        out_words = p["n"] ** 2 * -(-p["shape"][2] // NI)      # of a dense output map
        rows.append((len(words), index.get(p["source"], -1), p["scale"], p["branch"] == "box", p["pos"], p["n"], c1, out_words))
    np.savez_compressed(out, words=np.concatenate([p["packet"] for p in prog]), layers=np.array(rows, np.int32), names=[p["name"] for p in prog],
                        gated=gated, conf=conf, fraction=cls.frac, classes=names or _names())
    return prog


def _names():
    from y8head.weights import load_yolov8n

    return load_yolov8n(ROOT / "data" / "yolov8n.pt")[1]


def write_files(folder=ROOT / "pynq" / "files", conf=0.25):
    folder.mkdir(parents=True, exist_ok=True)
    export(folder / "head_program.npz", conf)
    export_ps.export(folder / "yolov8n_int8.bin", "int8")
    return folder


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, default=0.25)
    for f in sorted(write_files(conf=ap.parse_args().conf).iterdir()):
        print(f"{f.relative_to(ROOT)}  {f.stat().st_size / 1e6:.2f} MB")
