"""Shared look of every figure: sizes, colours, frames, and a small kit for block diagrams.

Colours are bound to entities everywhere: box branch blue, class branch orange, programmable logic aqua, processor
violet, memory and everything neutral grey. Widths are chosen for a README column: text is never below 8 pt at 11 inches.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DIAGRAMS = ROOT / "figures" / "diagrams"
PLOTS = ROOT / "figures" / "results"

BOX, CLS, PL, PS = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, SOFT, FAINT, GRID, PAPER = "#191919", "#5c5c5c", "#8d8d8d", "#dcdcdc", "#ffffff"
ALERT = "#dc3c3d"
TINT = {"box": "#e4effc", "cls": "#fdeadf", "pl": "#dcf5ef", "ps": "#ebe7fb", "mem": "#efefef", "none": "#ffffff", "hot": "#fbe3e3"}
EDGE = {"box": BOX, "cls": CLS, "pl": PL, "ps": PS, "mem": "#a5a5a5", "none": "#a5a5a5", "hot": ALERT}
BASE, NOTE, TICK = 10, 9, 8.5

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": BASE,
    "axes.titlesize": BASE, "axes.titlelocation": "left", "axes.labelsize": NOTE, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "legend.fontsize": NOTE, "legend.frameon": True, "legend.facecolor": "white", "legend.edgecolor": "none", "legend.framealpha": 1.0, "legend.borderpad": 0.2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8d8d8d", "axes.linewidth": 0.8, "xtick.color": SOFT, "ytick.color": SOFT, "axes.labelcolor": INK,
    "text.color": INK, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.markersize": 6, "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "mathtext.fontset": "dejavusans",
})


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def letter(ax, s, dx=-0.02, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=BASE + 1, fontweight="bold", ha="right", va="bottom")


def title(ax, text, pad=8):
    ax.set_title(text, pad=pad)


def ring(ax, x, y, color, marker="o", size=7, **kw):
    """Markers with a ring in the paper colour, so they stay apart where they cross."""
    return ax.plot(x, y, marker, color=color, markersize=size, markeredgecolor=PAPER, markeredgewidth=1.2, **kw)


class Canvas:
    """A drawing surface in inches for block diagrams. Every text placed in a block is measured against it."""

    def __init__(self, w, h):
        self.fig = plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")
        self.w, self.h, self.checks, self.free = w, h, [], []

    def block(self, x, y, w, h, text="", sub="", kind="none", size=NOTE, bold=True, subsize=TICK, radius=0.06, lw=1.1, fill=None, edge=None,
              color=INK, align="center", gap=0.17, zorder=3, dashed=False):
        """Box with its lower left corner at (x, y): a first line and smaller lines under it, centred."""
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={min(radius, h / 2, w / 2)}", fc=fill or TINT[kind], ec=edge or EDGE[kind],
                                         lw=lw, zorder=zorder, ls=(0, (4, 2)) if dashed else "-"))
        lines = ([(t, size, "bold" if bold else "normal", color) for t in text.split("\n")] if text else []) + (
            [(t, subsize, "normal", SOFT if color == INK else color) for t in sub.split("\n")] if sub else [])
        step = [gap * (s / TICK) for _, s, _, _ in lines]
        top = y + h / 2 + sum(step) / 2
        for (t, s, wt, c), d in zip(lines, step):
            tx = x + w / 2 if align == "center" else x + 0.1
            a = self.ax.text(tx, top - d / 2, t, fontsize=s, fontweight=wt, color=c, ha="center" if align == "center" else "left", va="center", zorder=zorder + 1)
            self.checks.append((a, (x, y, w, h)))
            top -= d
        return (x, y, w, h)

    def frame(self, x, y, w, h, label="", kind="none", size=NOTE, fill=None, lw=1.2, zorder=1, dashed=False, dx=0.12, dy=0.12, color=None):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc=fill or PAPER, ec=EDGE[kind], lw=lw, zorder=zorder, ls=(0, (5, 3)) if dashed else "-"))
        if label:
            a = self.ax.text(x + dx, y + h - dy, label, fontsize=size, fontweight="bold", color=color or {"pl": "#00725c", "ps": "#4a30b8", "box": "#1757ac", "cls": "#b8460f"}.get(kind, INK), ha="left", va="top", zorder=zorder + 5)
            self.checks.append((a, (x, y, w, h)))

    def text(self, x, y, s, size=TICK, color=INK, ha="center", va="center", bold=False, zorder=8, rotation=0, box=False, style="normal"):
        a = self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight="bold" if bold else "normal", zorder=zorder, rotation=rotation, style=style,
                         bbox=dict(fc=PAPER, ec="none", pad=1.2) if box else None, linespacing=1.25)
        self.free.append(a)
        return a

    def lines(self, x, y, rows, size=TICK, color=INK, ha="center", gap=0.17, bold_first=False, **kw):
        """Lines of text from the top down with an even spacing."""
        for i, t in enumerate(rows):
            self.text(x, y - i * gap, t, size=size, color=color, ha=ha, bold=bold_first and i == 0, **kw)

    def arrow(self, pts, color=SOFT, lw=1.4, label=None, at=0.5, off=(0, 0.1), size=TICK, head=True, zorder=2, dashed=False, both=False, lcolor=None, ha="center", box=False):
        """Polyline through pts with an arrow head at its end."""
        pts = [tuple(map(float, p)) for p in pts]
        segs = list(zip(pts[:-1], pts[1:]))
        for i, (a, b) in enumerate(segs):
            first, last = both and i == 0, i == len(segs) - 1 and head
            if first or last:
                style = "<|-|>" if first and last else "-|>"
                p0, p1 = (b, a) if first and not last else (a, b)
                self.ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=9, color=color, lw=lw, zorder=zorder, shrinkA=0, shrinkB=0,
                                                  ls=(0, (4, 2)) if dashed else "-"))
            else:
                self.ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=zorder, solid_capstyle="round", ls=(0, (4, 2)) if dashed else "-")
        if label:
            i = min(int(at * (len(pts) - 1)), len(pts) - 2)
            f = at * (len(pts) - 1) - i
            x, y = pts[i][0] + f * (pts[i + 1][0] - pts[i][0]), pts[i][1] + f * (pts[i + 1][1] - pts[i][1])
            self.text(x + off[0], y + off[1], label, size=size, color=lcolor or SOFT, ha=ha, box=box)

    def rect(self, x, y, w, h, fc, ec="none", lw=0.8, zorder=3, **kw):
        self.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=zorder, **kw))

    def save(self, name, dpi=200, folder=DIAGRAMS):
        folder.mkdir(parents=True, exist_ok=True)
        self.fig.canvas.draw()
        r = self.fig.canvas.get_renderer()
        inv = self.ax.transData.inverted()
        bad = []
        for a, (x, y, w, h) in self.checks:
            (x0, y0), (x1, y1) = inv.transform(a.get_window_extent(r).get_points())
            if x0 < x - 0.005 or x1 > x + w + 0.005 or y0 < y - 0.02 or y1 > y + h + 0.02:
                bad.append(f"does not fit: {a.get_text()!r} ({x1 - x0:.2f} x {y1 - y0:.2f} in {w:.2f} x {h:.2f})")
        ext = [(a, a.get_window_extent(r)) for a in self.free + [c[0] for c in self.checks] if a.get_text().strip()]
        for i, (a, p) in enumerate(ext):
            (x0, y0), (x1, y1) = inv.transform(p.get_points())
            if x0 < 0.02 or y0 < 0.02 or x1 > self.w - 0.02 or y1 > self.h - 0.02:
                bad.append(f"leaves the canvas: {a.get_text()!r}")
            for b, q in ext[i + 1:]:
                if p.x0 < q.x1 - 1 and q.x0 < p.x1 - 1 and p.y0 < q.y1 - 1 and q.y0 < p.y1 - 1:
                    bad.append(f"overlap: {a.get_text()!r} / {b.get_text()!r}")
        self.fig.savefig(folder / f"{name}.png", dpi=dpi)
        plt.close(self.fig)
        print(f"{name}.png" + ("" if not bad else f"  {len(bad)} layout problems"))
        for b in bad:
            print("   ", b)
        return not bad


def save_plot(fig, name, dpi=200):
    """Save a plot and report texts that collide or leave the figure."""
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [t for ax in fig.axes for t in ax.texts + [ax.title, ax._left_title, ax.xaxis.label, ax.yaxis.label] if t.get_visible() and t.get_text().strip()]
    for ax in fig.axes:
        for axis, (lo, hi) in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            if ax.axison and axis.get_visible():
                texts += [t.label1 for t in axis.get_major_ticks() if t.label1.get_visible() and t.label1.get_text().strip() and lo <= t.get_loc() <= hi]
    texts += [t for ax in fig.axes if ax.get_legend() for t in ax.get_legend().get_texts()] + list(fig.texts)
    ext = [(t, t.get_window_extent(r)) for t in texts]
    bad = []
    for i, (a, p) in enumerate(ext):
        if p.x0 < 0 or p.y0 < 0 or p.x1 > fig.bbox.x1 or p.y1 > fig.bbox.y1:
            bad.append(f"leaves the figure: {a.get_text()!r}")
        for b, q in ext[i + 1:]:
            if p.x0 < q.x1 - 1 and q.x0 < p.x1 - 1 and p.y0 < q.y1 - 1 and q.y0 < p.y1 - 1:
                bad.append(f"overlap: {a.get_text()!r} / {b.get_text()!r}")
    fig.savefig(PLOTS / f"{name}.png", dpi=dpi)
    plt.close(fig)
    print(f"{name}.png" + ("" if not bad else f"  {len(bad)} layout problems"))
    for b in bad[:20]:
        print("   ", b)
    return not bad
