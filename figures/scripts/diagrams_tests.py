"""The smoke test as a staircase, the time of a whole frame layer by layer, and which test finds which fault."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *

STEPS = [("files", "SHA-256 of the bitstream and its description", "another version, or a damaged download"),
         ("bitstream", "load the overlay, read its name", "no bitstream in the chip, or another one"),
         ("clock", "count for 0.3 s, compare with the processor's clock", "the logic runs at another frequency"),
         ("registers", "68 patterns through a spare register", "a bit of port GP0 does not get through"),
         ("reset", "both channels stop, the accelerator waits", "the DMA does not come to rest"),
         ("memory", "2 MB from the DRAM through the logic and back", "port HP0, or memory that is not contiguous"),
         ("strides", "a channel range into the middle of another map", "a bitstream older than the driver"),
         ("one layer", "eight filters, every pixel against NumPy", "timing: clock, supply, temperature"),
         ("errors", "a result that is too long; reset; the layer again", "errors stay unnoticed, or do not go away"),
         ("head", "photographs, boxes against the stored ones", "program files of another version"),
         ("network", "all 63 convolutions in the logic, the same boxes", "a cache operation is missing"),
         ("processor", "the same frames without the logic, bit for bit", "the C++ engine was compiled differently"),
         ("endurance", "50 times the same frame, every word equal", "heat: right at first, wrong later")]


def smoke():
    c = Canvas(11, 5.85)
    c.text(0.3, 5.63, "Each step of the board's smoke test adds one part to those that have worked: the first failure names the culprit", size=BASE + 1, ha="left")
    x0, u, top, h = 1.75, 0.185, 5.0, 0.355
    for x, t in ((0.3, "step"), (x0, "works already, and new"), (4.4, "what happens"), (7.75, "if this one fails")):
        c.text(x, top + 0.15, t, ha="left", va="baseline", color=SOFT)
    for i, (name, does, means) in enumerate(STEPS):
        y = top - (i + 1) * h + 0.02
        if i == 9:
            c.ax.plot([0.3, 10.7], [y + h - 0.02] * 2, color=GRID, lw=1)
        row = dict(ha="left", va="baseline")
        c.text(0.3, y + 0.1, f"{i + 1}", bold=True, size=NOTE, **row)
        c.text(0.6, y + 0.1, name, bold=True, size=NOTE, **row)
        for k in range(i + 1):
            c.rect(x0 + k * u, y + 0.06, u - 0.035, u - 0.02, PL if k == i else TINT["pl"], ec=PL if k == i else "#a9dccf", lw=0.8)
        c.text(4.4, y + 0.1, does, size=TICK, **row)
        c.text(7.75, y + 0.1, means, size=TICK, color=SOFT, **row)
    c.text(0.3, 0.15, "Steps 1 to 9 need no weights: python3 pynq/smoke.py --hardware", ha="left", color=SOFT)
    return c.save("smoke")


def frame():
    """Every layer of one frame in the logic, and where the processor steps in."""
    run = next(r for r in load("network_verilog") if r["size"] == 640)
    steps, mhz = run["steps"], 100
    fig, ax = plt.subplots(figsize=(11, 3.2), gridspec_kw=dict(left=0.02, right=0.985, top=0.66, bottom=0.32))
    col = dict(backbone=("#3d3d3d", "#9a9a9a"), neck=("#0f7f8c", "#7cc6ce"), cls=(CLS, "#f9b999"), box=(BOX, "#9dc8f7"))
    spans, t, k = {}, 0.0, 0
    for s in steps:
        d = s["clocks"] / mhz / 1e3
        if not s["clocks"]:
            ax.plot([t], [1.16], marker="v", ms=6, color=PS, clip_on=False)
            continue
        ax.add_patch(Rectangle((t, 0), max(d - 0.12, 0.05), 1, fc=col[s["part"]][k % 2], ec="none"))
        spans.setdefault(s["part"], [t, t])[1] = t + d
        t, k = t + d, k + 1
    ax.text(t + 0.8, 0.5, f"{t:.1f} ms", va="center", fontsize=NOTE, fontweight="bold")
    for part, name in (("backbone", "backbone, 27 convolutions and 6 additions"), ("neck", "neck, 18 convolutions")):
        a, b = spans[part]
        ax.plot([a, b - 0.4], [1.42, 1.42], color=SOFT, lw=1.2, clip_on=False)
        ax.text((a + b) / 2, 1.5, name, ha="center", va="bottom", fontsize=TICK, color=SOFT)
    a = min(spans["cls"][0], spans["box"][0])
    ax.plot([a, t], [1.42, 1.42], color=SOFT, lw=1.2, clip_on=False)
    ax.text((a + t) / 2, 1.5, "head, gated", ha="center", va="bottom", fontsize=TICK, color=SOFT)
    ax.set_xlim(0, t * 1.075)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("milliseconds at 100 MHz, counted in the simulation of the overlay; neighbouring layers in two shades")
    h = [Rectangle((0, 0), 1, 1, fc=col[p][0]) for p in ("backbone", "neck", "cls", "box")] + [plt.Line2D([], [], marker="v", ms=6, color=PS, lw=0)]
    fig.legend(h, ["backbone", "neck", "class branch", "box branch", "the processor: 3 maxima (first mark), 2 upsamplings"], loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.01), handlelength=1.2, columnspacing=1.8)
    fig.suptitle(f"A whole frame of 640 × 640 in the logic: {k} layers on one engine", x=0.02, ha="left", fontsize=BASE + 1, y=0.975)
    fig.savefig(DIAGRAMS / "frame.png", dpi=200)
    plt.close(fig)
    print("frame.png")
    return True


LEVELS = (("smoke", "S", "#00b894", "smoke test, 3 seconds, no weights"), ("random", "R", "#257de0", "random layers, random head, units alone; no weights"),
          ("network", "N", "#f47230", "the whole network on a photograph"), (None, "–", "#dc3c3d", "not found"))
PARTS = dict(y8_dsp_pair="packed multiplier", y8_mac_array="adder trees", y8_requant="requantiser, table", y8_linebuf="line buffer", y8_weights="weight memory", y8_head_core="control",
             y8_class_filter="class filter", y8_marks="marks", y8_box_decoder="box decoder", y8_dma="DMA", y8_regs="register bus", y8_pl="register slices")


def faults():
    """One square per deliberate fault, coloured and lettered by the test that found it."""
    rows = load("mutants")
    files = [f for f in PARTS if any(r["file"] == f for r in rows)]
    c = Canvas(11, 0.36 * len(files) + 1.5)
    top = 0.36 * len(files) + 0.4
    x1 = 2.0 + 0.33 * max(sum(r["file"] == f for r in rows) for f in files) + 0.3
    found = sum(r["found"] is not None for r in rows)
    c.text(0.3, c.h - 0.24, f"{len(rows)} deliberate faults in the Verilog, one at a time: {found} are found, and by which test", size=BASE + 1, ha="left")
    for x, t in ((0.3, "part of the logic"), (2.0, "one square per fault"), (x1, "for example")):
        c.text(x, top + 0.31, t, ha="left", va="baseline", color=SOFT)
    for i, f in enumerate(files):
        y = top - i * 0.36
        c.text(0.3, y - 0.05, PARTS[f], ha="left", va="baseline", size=NOTE)
        mine = [r for r in rows if r["file"] == f]
        for k, r in enumerate(sorted(mine, key=lambda r: [l[0] for l in LEVELS].index(r["found"]))):
            _, sign, colour, _ = next(l for l in LEVELS if l[0] == r["found"])
            c.rect(2.0 + k * 0.33, y - 0.13, 0.29, 0.27, colour)
            c.text(2.0 + k * 0.33 + 0.145, y + 0.0, sign, color=PAPER, bold=True)
        c.text(x1, y - 0.05, mine[0]["fault"], ha="left", va="baseline", size=TICK)
    x = 0.3
    for name, sign, colour, text in LEVELS:
        n = sum(r["found"] == name for r in rows)
        if not n:
            continue
        c.rect(x, 0.13, 0.27, 0.25, colour)
        c.text(x + 0.135, 0.25, sign, color=PAPER, bold=True)
        a = c.text(x + 0.36, 0.25, f"{n}: {text}", ha="left")
        c.fig.canvas.draw()
        x = c.ax.transData.inverted().transform(a.get_window_extent().get_points())[1][0] + 0.4
    return c.save("faults")


if __name__ == "__main__":
    fs = dict(smoke=smoke, frame=frame, faults=faults)
    pick = sys.argv[1:] or list(fs)
    sys.exit(not all([fs[n]() for n in pick]))
