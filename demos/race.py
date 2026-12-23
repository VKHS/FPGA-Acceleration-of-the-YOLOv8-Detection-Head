"""One photograph, three ways through the detector: the processor alone, the head in the logic, all convolutions in the logic.

    python3 demos/race.py                                   # on the board
    python3 demos/race.py --photo street --simulate         # on a PC

All three compute with the same integers. So they have to find the same boxes, with the same scores, to the last bit; the only
thing that may differ is the time.
"""
import sys

from common import PL, PS, SOFT, WAYS, Detector, Result, arguments, as_known, figure, finish, known, letterbox, np, open_board, photograph, processor_model, same, save, unletterbox


def times(det, way, simulated, size):
    """[(who, milliseconds)] of one frame. In the simulation the logic is counted in clocks, the processor comes from the model."""
    if simulated:
        model = processor_model(size)[way]
        return [("PS", model)] + ([("PL", det.head.ms)] if way != "none" else [])
    steps = [("PL" if k.endswith("PL") else "PS", v) for k, v in det.ms.items()]
    return [(who, sum(v for w, v in steps if w == who)) for who in ("PS", "PL") if any(w == who for w, _ in steps)]


def run(board, name="desk", size=640, out=None):
    rgb = photograph(name)
    frame, scale, left, top = letterbox(rgb, size)
    result = Result("Race: one photograph, three ways", f"{name}, {size} x {size}")
    found, clock = {}, {}
    head, every = Detector(board, logic="head", size=size), Detector(board, logic="all", size=size)
    for way, det in (("none", head), ("head", head), ("all", every)):
        found[way] = det.processor_only(frame) if way == "none" else det(frame)
        clock[way] = times(det, way, board.simulated, size)
    entry = known(name, size, frame)
    if entry:
        result.check(f"the processor alone finds the {len(entry['detections'])} objects of the reference", as_known(entry, found["none"]))
    result.check("with the head in the logic: the same boxes, scores and classes, bit for bit", same(found["none"], found["head"]))
    result.check("with all convolutions in the logic: again the same", same(found["none"], found["all"]))
    total = {w: sum(ms for _, ms in t) for w, t in clock.items()}
    result.check("the more runs in the logic, the shorter the frame", total["none"] > total["head"] > total["all"])
    share = lambda way, who: next((f"{ms:,.0f}" for w, ms in clock[way] if w == who), "-")
    result.table = [["", "processor, ms", "logic, ms", "frame, ms", "faster by"]] + [
        [WAYS[w], share(w, "PS"), share(w, "PL"), f"{total[w]:,.0f}", f"{total['none'] / total[w]:.1f}"] for w in WAYS]
    result.text += ". Times of the processor come from a model, those of the logic are counted clocks at 100 MHz." if board.simulated else ". Measured."
    if out:
        result.pictures.append(picture(rgb, found["all"], (scale, left, top), clock, every.classes, board.simulated, out / f"race_{name}_{size}.png"))
    return result


def picture(rgb, found, fit, clock, names, simulated, path):
    from draw import draw

    boxes, scores, classes = found
    im = draw(rgb, unletterbox(boxes, *fit, *rgb.shape[:2]), scores, classes, names, size=15)
    fig, (a, b) = figure(11, 3.9, ncols=2, gridspec=dict(width_ratios=[1.05, 1], wspace=0.62))
    a.imshow(np.asarray(im))
    a.axis("off")
    a.set_title(f"{len(boxes)} objects, the same in all three ways")
    longest = max(sum(ms for _, ms in t) for t in clock.values())
    for y, (way, parts) in enumerate(clock.items()):
        at = 0
        for who, ms in parts:
            b.barh(y, ms, left=at, height=0.5, color=PS if who == "PS" else PL, edgecolor="white", linewidth=1.5)
            if ms > 0.13 * longest:
                b.text(at + ms / 2, y, f"{ms:,.0f}", ha="center", va="center", color="white", fontsize=9)
            at += ms
        b.text(at + 0.015 * longest, y, f"{at:,.0f} ms, {1000 / at:.1f} frames per second", va="center", fontsize=9)
    b.set_yticks(range(3))
    b.set_yticklabels([WAYS[w].replace(" in the logic", "\nin the logic") for w in clock])
    b.invert_yaxis()
    b.set_xlim(0, 1.32 * longest)
    b.spines["left"].set_visible(False)
    b.tick_params(length=0)
    b.set_xlabel("milliseconds per frame" + (": processor from the model, logic counted in the simulation at 100 MHz" if simulated else ", measured on the board"))
    for k, (label, colour) in enumerate((("processor (PS)", PS), ("logic (PL)", PL))):
        b.text(0.34 * k, 1.03, "■ ", transform=b.transAxes, color=colour, fontsize=10)
        b.text(0.34 * k + 0.04, 1.03, label, transform=b.transAxes, color=SOFT, fontsize=9)
    return save(fig, path)


if __name__ == "__main__":
    a = arguments(__doc__)
    sys.exit(finish(run(open_board(), a.photo, a.size, a.out)))
