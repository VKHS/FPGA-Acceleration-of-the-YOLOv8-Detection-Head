"""The first experiment of the notebooks as a figure: one layer with eight filters on a drawn picture.

Runs the code of pynq/notebooks/1_first_layer.ipynb on the simulated overlay and draws what came back from the logic.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *


def main():
    os.environ["Y8_SIMULATE"] = "1"
    folder = ROOT / "pynq" / "notebooks"
    cells = ["".join(c["source"]) for c in json.loads((folder / "1_first_layer.ipynb").read_text())["cells"] if c["cell_type"] == "code"]
    here, ns = Path.cwd(), {}
    os.chdir(folder)
    for c in cells:
        if "subplots" not in c:
            exec(c, ns)
    os.chdir(here)
    assert np.array_equal(ns["ps"], ns["pl"])
    fig = plt.figure(figsize=(11, 5.75))
    fig.text(0.02, 0.955, f"Step 1: one layer, eight 3 × 3 filters, {ns['clocks']:,} clocks of the simulated overlay. Every pixel equals the same filter in NumPy.", fontsize=BASE + 1)
    w, h = 0.158, 0.158 * 11 / 5.75
    pos = [(0.02, 0.40)] + [(0.235 + 0.195 * (i % 4), 0.525 if i < 4 else 0.055) for i in range(8)]
    for i, (x, y) in enumerate(pos):
        ax = fig.add_axes([x, y, w, h])
        ax.imshow(ns["picture"] if i == 0 else ns["pl"][:, :, i - 1], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set(visible=True, color=PL if i else PS, linewidth=1.6)
        if i:
            name = list(ns["kernels"])[i - 1]
            k, div, off = ns["kernels"][name]
            ax.set_title(name, pad=20, fontweight="bold")
            around = {k[r][c] for r in range(3) for c in range(3) if (r, c) != (1, 1)}
            rows = "   ".join(" ".join(f"{v}" for v in r) for r in k)
            if len(around) == 1 and len(rows) > 34:
                rows = f"{k[1][1]} in the middle, {around.pop()} around it"
            rows = rows.replace("-", "−")
            ax.text(0, 1.045, rows, transform=ax.transAxes, fontsize=TICK - 0.5, color=SOFT)
        else:
            ax.set_title("picture, drawn in NumPy", pad=6, fontweight="bold")
            ax.text(0, -0.05, "128 × 128 pixels in shared\nmemory, one 64-bit word each;\nonly the first of the eight\nchannels is used", transform=ax.transAxes, fontsize=TICK, color=SOFT, va="top", linespacing=1.3)
    save_plot(fig, "first_layer")


if __name__ == "__main__":
    main()
