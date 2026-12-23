"""Work only where something is: the threshold in the class branch decides how much the box branch has to do.

    python3 demos/gate.py                                    # on the board
    python3 demos/gate.py --photo street --simulate

The class branch looks at every cell. Cells whose best score is over the threshold are marked, and the box branch, which has
more work per cell, runs for the marked cells only. This demo turns the threshold up and down on the maps of one photograph and
looks at the records and at the clock counter. It also runs the head with the gate switched off, and on an empty picture.
"""
import sys

from common import PL, SOFT, Detector, Result, arguments, digest, figure, finish, known, letterbox, np, open_board, photograph, records_of, save

LEVELS = (0.05, 0.1, 0.25, 0.4, 0.6, 0.8)
SCALE_COLOURS = ("#00b894", "#f47230", "#257de0")                                 # strides 8, 16, 32


def run(board, name="desk", size=640, out=None):
    from export_program import export
    from y8pynq import HeadAccelerator

    rgb = photograph(name)
    frame, scale, left, top = letterbox(rgb, size)
    det = Detector(board, logic="all", size=size)
    head, words, ms = det.head, {}, {}
    head.load(frame)
    first = head.run()
    for conf in LEVELS:
        head.set_confidence(conf)
        words[conf], ms[conf] = head.again(), head.ms
    head.set_confidence(0.25)
    result = Result("The gate: work only where something is", f"{name}, {size} x {size}, the detection head at several thresholds, {board.mhz:g} MHz")
    sets = {c: set(map(tuple, w.tolist())) for c, w in words.items()}
    pairs = list(zip(LEVELS, LEVELS[1:]))
    result.check("a higher threshold returns a subset of the records of a lower one, bit for bit", all(sets[b] <= sets[a] for a, b in pairs))
    result.check("every score is above its threshold", all(s > c - 0.02 for c, w in words.items() for s, _, _ in records_of(w).values()))
    result.check("a higher threshold never costs more clocks", all(ms[b] <= ms[a] for a, b in pairs))
    result.check("back at 0.25: the records of the first run again", np.array_equal(head.again(), first))
    entry = known(name, size, frame)
    if entry:
        result.check(f"at 0.25 these are the {entry['candidates']} records of the integer reference", digest(words[0.25]) == entry["records"])

    path = out / "head_without_gate.npz"
    export(path, gated=False, names=det.classes)
    every = HeadAccelerator(board, path, size)
    for f, g in zip(every.features, head.features):
        g.invalidate()
        f[:] = g
    every.run()
    empty = np.full_like(frame, 114)
    head.load(empty)
    nothing = head.run()
    head.again()
    idle = head.ms
    result.check("an empty picture: no candidate, and the box branch does not run at all", len(nothing) == 0 and all(".box" not in t[0] for t in head.trace))
    result.check("without the gate the head takes longer than at any threshold", every.ms > max(ms.values()) and min(ms.values()) >= idle)
    result.table = [["threshold", "candidates", "head, ms", "of the time without the gate"]] + [
        [f"{c:g}", len(words[c]), f"{ms[c]:.1f}", f"{ms[c] / every.ms:.0%}"] for c in LEVELS] + [
        ["empty picture", 0, f"{idle:.1f}", f"{idle / every.ms:.0%}"], ["without the gate", "all cells", f"{every.ms:.1f}", "100%"]]
    if out:
        result.pictures.append(picture(rgb, words[0.25], (scale, left, top), ms, every.ms, idle, size, out / f"gate_{name}_{size}.png"))
    return result


def picture(rgb, words, fit, ms, every, idle, size, path):
    from matplotlib.patches import Rectangle

    scale, left, top = fit
    fig, (a, b) = figure(11, 3.9, ncols=2, gridspec=dict(width_ratios=[1.05, 1], wspace=0.2))
    a.imshow(rgb)
    a.axis("off")
    cells = records_of(words)
    for (s, column, row), (score, _, _) in cells.items():
        stride = (8 << s) / scale
        x, y = column * stride - left / scale, row * stride - top / scale
        a.add_patch(Rectangle((x, y), stride, stride, fc=SCALE_COLOURS[s], ec="white", lw=0.8, alpha=0.35 + 0.6 * score))
    a.set_xlim(0, rgb.shape[1])
    a.set_ylim(rgb.shape[0], 0)
    total = sum((size // (8 << s)) ** 2 for s in range(3))
    a.set_title(f"threshold 0.25: {len(cells)} of {total:,} cells get a box")
    for k, (stride, colour) in enumerate(zip((8, 16, 32), SCALE_COLOURS)):
        a.text(0.26 * k, -0.07, "■", transform=a.transAxes, color=colour, fontsize=11)
        a.text(0.26 * k + 0.035, -0.07, f"stride {stride}", transform=a.transAxes, color=SOFT, fontsize=9)
    c = list(ms)
    b.plot(c, [ms[k] for k in c], color=PL, lw=2, marker="o", ms=6, mec="white", mew=1.2)
    b.axhline(every, color=SOFT, lw=1.2, ls=(0, (5, 3)))
    b.axhline(idle, color=SOFT, lw=1.2, ls=(0, (1, 2)))
    b.text(0.99, every, f"without the gate: {every:.1f} ms", ha="right", va="bottom", color=SOFT, fontsize=9, transform=b.get_yaxis_transform())
    b.annotate(f"empty picture: {idle:.1f} ms", (0.45, idle), textcoords="offset points", xytext=(0, -5), ha="center", va="top", color=SOFT, fontsize=9)
    for k in c:
        if k != 0.1:                                                              # too close to its neighbour; the table has it
            b.annotate(f"{ms[k]:.1f}", (k, ms[k]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
    b.set_ylim(0, 1.12 * every)
    b.set_xlim(0, 0.85)
    b.set_xlabel("threshold on the class score")
    b.set_title("milliseconds of the detection head per frame")
    b.grid(axis="y", color="#e6e6e6", lw=0.8)
    b.set_axisbelow(True)
    return save(fig, path)


if __name__ == "__main__":
    a = arguments(__doc__)
    sys.exit(finish(run(open_board(), a.photo, a.size, a.out)))
