"""Write what the detector on the board needs into pynq/files/: headers for the accelerator and the model file of the processor engine.

    python3 pynq/export_program.py [--conf 0.25] [--sizes 640 320]

    head_program.npz       18 layers of the detection head
    network_program.npz    the 45 layers in front of them, and the operations in between
    yolov8n_int8.bin       the whole network for the engine on the processor, one file per size of the frame

Runs on the board as well as on a PC; setup_board.py calls it. All files contain weights of YOLOv8n and are therefore not stored in the
repository. The first two serve every size: the driver fills in width and height.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "pynq")]
from y8pynq import FORMAT

from y8head import export_ps
from y8head.program import NI, head_program
from y8head.quant import Bits, Calibration, build_branch


def export(out, conf=0.25, gated=True, size=640, weights=None, names=None, box_bits=8, class_bits=8):
    """The program as one .npz: words of all headers, and one row per layer. `weights`: instead of the pretrained ones.
    `box_bits`, `class_bits`: precision of the weights of either branch; the accelerator takes any up to 8."""
    cal = Calibration.load(ROOT / "results" / "calibration.json")
    box = build_branch("box", Bits(w=box_bits, out=10 if gated else 8), cal, weights)
    cls = build_branch("cls", Bits(w=class_bits), cal, weights)
    prog = head_program(box, cls, conf, gated, size)
    index = {p["name"]: i for i, p in enumerate(prog)}
    rows = []
    for p in prog:
        words = p["packet"]
        c1 = int(words[0]) >> 20 & 0x7F                       # words per input pixel
        out_words = p["n"] ** 2 * -(-p["shape"][2] // NI)      # of a dense output map
        rows.append((len(words), index.get(p["source"], -1), p["scale"], p["branch"] == "box", p["pos"], p["n"], c1, out_words))
    np.savez_compressed(out, words=np.concatenate([p["packet"] for p in prog]), layers=np.array(rows, np.int32), names=[p["name"] for p in prog],
                        format=FORMAT, gated=gated, conf=conf, size=size, fraction=cls.frac, classes=names or _names())
    return prog


def export_network(out):
    """Backbone and neck for the accelerator, y8head/network_program.py."""
    from y8head.fullnet import IntNetwork, load_stats
    from y8head.network_program import network_program

    net = IntNetwork(*load_stats(ROOT / "results" / "calibration_full.npz"), ROOT / "data" / "yolov8n.pt")
    np.savez(out, format=FORMAT, **network_program(net))
    return net


def _names():
    from y8head.weights import load_yolov8n

    return load_yolov8n(ROOT / "data" / "yolov8n.pt")[1]


def write_files(folder=ROOT / "pynq" / "files", conf=0.25, sizes=(640,)):
    folder.mkdir(parents=True, exist_ok=True)
    export(folder / "head_program.npz", conf)
    export_network(folder / "network_program.npz")
    for s in sizes:
        export_ps.export(folder / ("yolov8n_int8.bin" if s == 640 else f"yolov8n_int8_{s}.bin"), "int8", size=s)
    return folder


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--sizes", type=int, nargs="+", default=[640])
    a = ap.parse_args()
    for f in sorted(write_files(conf=a.conf, sizes=a.sizes).iterdir()):
        print(f"{f.relative_to(ROOT)}  {f.stat().st_size / 1e6:.2f} MB")
