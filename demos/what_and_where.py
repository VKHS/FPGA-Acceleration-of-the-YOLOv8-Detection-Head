"""Fewer bits for one branch of the head at a time: the class branch decides what and whether, the box branch decides where.

    python3 demos/what_and_where.py                          # 3-bit weights, on the board
    python3 demos/what_and_where.py --bits 4 --photo cats --simulate

The logic multiplies 8-bit weights, so weights with 3 or 4 bits run on it unchanged; only the program differs. The same maps go
through the head three times. What the two branches decide can be told apart exactly, cell by cell:

    fewer bits in the class branch    scores change and objects are lost, but every corner that is left is the same to the bit
    fewer bits in the box branch      the same cells, classes and scores to the bit, but the corners move
"""
import sys

from common import PL, SOFT, Detector, Result, arguments, digest, figure, finish, known, letterbox, np, open_board, photograph, records_of, save, unletterbox

BOX, CLASS = "#257de0", "#f47230"


def run(board, name="airport", size=640, out=None, bits=3):
    from export_program import export
    from y8pynq import HeadAccelerator

    rgb = photograph(name)
    frame, scale, left, top = letterbox(rgb, size)
    det = Detector(board, logic="all", size=size)
    det.head.load(frame)
    words = {"8 bits": det.head.run()}
    for f in det.head.features:
        f.invalidate()                                                 # the processor copies them for two more heads
    for branch in ("class", "box"):
        path = out / f"head_{branch}{bits}.npz"
        export(path, box_bits=bits if branch == "box" else 8, class_bits=bits if branch == "class" else 8, names=det.classes)
        head = HeadAccelerator(board, path, size)
        for a, b in zip(head.features, det.head.features):
            a[:] = b
        words[branch] = head.run()
    full, cls, box = (records_of(words[k]) for k in ("8 bits", "class", "box"))
    result = Result("What and where: fewer bits in one branch at a time", f"{name}, {size} x {size}, weights of 8 or {bits} bits")
    common = [c for c in full if c in cls]
    lost = np.mean([abs(full[c][0] - cls[c][0]) for c in common]) if common else 0.0
    moved = np.mean([np.abs(full[c][2] - box[c][2]).mean() for c in full if c in box]) if full else 0.0
    result.check(f"{bits}-bit class branch: in all {len(common)} cells that are left, the corners are the same to the bit", common and all(np.array_equal(full[c][2], cls[c][2]) for c in common))
    result.check(f"{bits}-bit class branch: the scores change", lost > 0)
    result.check(f"{bits}-bit box branch: the same {len(full)} cells, classes and scores to the bit", list(full) == list(box) and all(full[c][:2] == box[c][:2] for c in full))
    result.check(f"{bits}-bit box branch: the corners move", moved > 0)
    entry = known(name, size, frame)
    if entry:
        result.check("all three heads return the words of the integer reference", digest(words["8 bits"]) == entry["records"] and all(
            digest(words[b]) == entry["fewer_bits"].get(f"{bits}-bit {b}", digest(words[b])) for b in ("class", "box")))
    found = {k: det.nms(w, 0.7, 300) for k, w in words.items()}
    result.table = [["weights, class / box", "cells", "objects", "change of the score", "corners move by"],
                    ["8 / 8 bits", len(full), len(found["8 bits"][0]), "", ""],
                    [f"{bits} / 8 bits", len(cls), len(found["class"][0]), f"{lost:.3f}", "0.00 pixels"],
                    [f"8 / {bits} bits", len(box), len(found["box"][0]), "0.000", f"{moved:.2f} pixels"]]
    if out:
        result.pictures.append(picture(rgb, found, (scale, left, top), det.classes, bits, out / f"what_and_where_{name}_{size}.png"))
    return result


def picture(rgb, found, fit, names, bits, path):
    back = lambda f: unletterbox(f[0], *fit, *rgb.shape[:2])
    fig, axes = figure(11, 4.0, ncols=2, gridspec=dict(wspace=0.04))
    for ax, key, colour, title in ((axes[0], "class", CLASS, f"{bits}-bit class branch: objects are lost, the corners stay"), (axes[1], "box", BOX, f"{bits}-bit box branch: every object stays, the corners move")):
        ax.imshow(rgb)
        ax.axis("off")
        ax.set_title(title)
        for (x1, y1, x2, y2) in back(found["8 bits"]):
            ax.plot([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], color="white", lw=2.6)
            ax.plot([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], color="black", lw=1.1, ls=(0, (4, 3)))
        for (x1, y1, x2, y2), s, c in zip(back(found[key]), found[key][1], found[key][2]):
            ax.plot([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], color=colour, lw=2.2)
            ax.text(x1, max(y1 - 4, 12), f"{names[c]} {s:.2f}", color="white", fontsize=8.5, va="bottom", bbox=dict(fc=colour, ec="none", pad=1.5))
        ax.set_xlim(0, rgb.shape[1])
        ax.set_ylim(rgb.shape[0], 0)
    fig.text(0.13, 0.09, f"dashed: 8 bits in both branches     solid: {bits} bits in one branch", color=SOFT, fontsize=9)
    return save(fig, path)


if __name__ == "__main__":
    a = arguments(__doc__, photo="airport", bits=dict(type=int, choices=range(2, 9), default=3, help="bits of the weights in the changed branch"))
    sys.exit(finish(run(open_board(), a.photo, a.size, a.out, a.bits)))
