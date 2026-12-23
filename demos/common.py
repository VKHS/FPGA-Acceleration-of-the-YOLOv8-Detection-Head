"""What the demos share: the board, the photographs, the known results, times, and the shape of a result."""
import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "pynq"), str(ROOT)]
from measure import read_rgb
from y8pynq import FILES, Detector, letterbox, open_board, unletterbox

PHOTOS = ("desk", "street", "room", "cats", "airport")
PL, PS, INK, SOFT, GRID = "#00b894", "#6a4ce2", "#191919", "#5c5c5c", "#dcdcdc"         # as in the figures of the documents
WAYS = {"none": "processor alone", "head": "detection head in the logic", "all": "all convolutions in the logic"}


@dataclass
class Result:
    """What a demo found out. `checks` are statements that must hold; the demo has failed if one does not."""
    title: str
    text: str = ""
    checks: list = field(default_factory=list)            # (statement, True or False)
    table: list = field(default_factory=list)             # rows, the first one is the head
    pictures: list = field(default_factory=list)          # paths

    def check(self, statement, holds):
        self.checks.append((statement, bool(holds)))

    @property
    def passed(self):
        return bool(self.checks) and all(ok for _, ok in self.checks)

    def show(self):
        print(f"\n{self.title}\n{self.text}")
        if self.table:
            width = [max(len(str(r[i])) for r in self.table) for i in range(len(self.table[0]))]
            print("\n".join("  " + "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, width))) for r in self.table))
        for statement, ok in self.checks:
            print(f"  {'ok  ' if ok else 'FAIL'}  {statement}")
        for p in self.pictures:
            print(f"  -> {os.path.relpath(p)}")


def arguments(doc, photo="desk", **more):
    """The options that every demo has."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photo", default=photo, help=f"one of {', '.join(PHOTOS)}, or a file")
    ap.add_argument("--size", type=int, choices=[640, 480, 320], help="width and height of the frame (default 640, in the simulation 320)")
    ap.add_argument("--simulate", action="store_true", help="without a board: the Verilog of the overlay in Verilator")
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "demos", help="folder for the pictures")
    for name, options in more.items():
        ap.add_argument(f"--{name.replace('_', '-')}", **options)
    a = ap.parse_args()
    if a.simulate:
        os.environ["Y8_SIMULATE"] = "1"
    a.size = a.size or (320 if os.environ.get("Y8_SIMULATE") else 640)
    a.out.mkdir(parents=True, exist_ok=True)
    return a


def photograph(name):
    path = HERE / "photos" / f"{name}.jpg"
    return read_rgb(path if path.exists() else Path(name))


def known(name, size, frame):
    """What the integer reference finds in one of the five photographs; None for other pictures, and where the image library of
    this system decodes the file to other pixels."""
    entry = json.loads((ROOT / "pynq" / "golden.json").read_text()).get(str(size), {}).get(f"{name}.jpg")
    return entry if entry and entry["frame"] == digest(frame) else None


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def as_known(entry, found):
    boxes, scores, classes = found
    want = np.array(entry["detections"], float).reshape(-1, 6)
    return (len(boxes) == len(want) and np.array_equal(classes, want[:, 0]) and np.abs(boxes - want[:, 2:]).max(initial=0) < 0.06
            and np.abs(scores - want[:, 1]).max(initial=0) < 0.001)


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def processor_model(size):
    """Milliseconds of the processor's share, from the model in results/system.json: only for pictures of the simulation."""
    rows = {r["name"]: r for r in json.loads((ROOT / "results" / "system.json").read_text())["sizes"][str(size)]["rows"]}
    mean = lambda name: 500 * sum(rows[name]["ps"])                               # of the low and the high estimate
    return dict(none=mean("processor only"), head=mean("gated head in logic, candidates returned"), all=mean("all convolutions in logic, gated head"))


def records_of(words):
    """Candidate words -> {(scale, column, row): (score, class, corners)}. Corners in pixels."""
    w = np.asarray(words, np.uint64).reshape(-1, 2)
    corner = np.frombuffer(w[:, 0].tobytes(), np.int16).reshape(-1, 4) * 0.125
    f = np.frombuffer(w[:, 1].tobytes(), np.uint8).reshape(-1, 8)
    logit = np.frombuffer(w[:, 1].tobytes(), np.int16).reshape(-1, 4)[:, 0]
    return {(int(q[3]), int(q[4]), int(q[5])): (float(1 / (1 + np.exp(-z / 16))), int(q[2]), c) for c, z, q in zip(corner, logit, f)}


def figure(width, height, **grid):
    """A matplotlib figure in the look of the documents."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#8d8d8d", "axes.titlesize": 10, "axes.titlelocation": "left", "text.color": INK,
                         "xtick.color": SOFT, "ytick.color": INK, "axes.labelcolor": INK, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 9})
    return plt.subplots(figsize=(width, height), gridspec_kw=grid.pop("gridspec", None), **grid)


def save(fig, path):
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def finish(result):
    result.show()
    print("passed" if result.passed else "FAILED")
    return 0 if result.passed else 1
