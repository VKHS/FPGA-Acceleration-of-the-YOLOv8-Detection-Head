"""Random layers through the board driver and the overlay: every shape that the accelerator accepts, not only those of YOLOv8n.

    python sim/random_layers.py --cases 1000 --seed 1

A case draws kernel size, stride, width, height, channels, zero point, weights, multipliers, shifts and the 2048 entries of the
table, puts input and output as strided views into wider maps full of noise, and compares the whole output buffer: the words of
the layer, and that every word between them is untouched. The memory answers with random delays that change every 50 cases.

The first cases are not left to chance: they take the numbers of input channels at which the control of a layer changes, the
last one of each step count and the first one of the next.

After the single layers come groups of four that work as the detection head does: a class layer marks cells, and three layers
compute the marked cells only and pass them on without gaps. In the real head the layers after the marks are large. Here they
can be so small that they would overtake the marks if they did not wait for them.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from board import Board
from vectors import ROOT, np, pixels

sys.path.insert(0, str(ROOT / "pynq"))
from y8pynq import Accelerator, Span

from y8head import core
from y8head.perf import dilate
from y8head.program import CELLS, CLASS, DILATED, MAX_CAND, layer_packet
from y8head.quant import IntConv


CORNERS = [(1, c) for c in (1, 64, *(9 * i + j for i in range(1, 8) for j in (0, 1)))] + [(3, 1), (3, 2), (3, 24)]       # kernel, groups of 8 inputs


def random_layer(rng, corner=None, area=600):
    """(layer, width, height): anything within the limits of the hardware, small enough to simulate quickly."""
    k = corner[0] if corner else int(rng.choice([1, 3]))
    s2 = k == 3 and rng.random() < 0.3
    while True:
        ci, co = corner[1] if corner else int(rng.integers(1, 25 if k == 3 else 65)), int(rng.integers(1, 17))      # groups of 8 inputs, of 4 outputs
        w, h = int(rng.integers(2, 60)), int(rng.integers(2, 60))
        if w * h * ci * co <= area * 64 and (k == 1 or -(-w // 3) * ci <= 512):            # a bank of the line buffer has 512 words
            break
    return layer_of(rng, k, 8 * ci - int(rng.integers(0, 8)), 4 * co, 2 if s2 else 1), w, h


def layer_of(rng, k, c1, c2, stride=1):
    """Random weights, multipliers and table for a given shape."""
    n = k * k * c1
    top = min(127, max(1, (1 << 23) // (255 * n)))                    # no sum can leave the 25 bits of the accumulator
    weight = rng.integers(-top, top + 1, (c2, k, k, c1), np.int8)
    if rng.random() < 0.2:
        weight = np.where(weight < 0, -top, top).astype(np.int8)      # extreme values only
    bias = rng.integers(-(1 << 20), 1 << 20, c2, np.int32)
    spread = max(1.0, top * 128 * n ** 0.5)
    real = 2.0 ** rng.uniform(-1, 1.5, c2) * 700 / spread             # some channels saturate, some do not
    shift = np.clip(15 - np.floor(np.log2(real)).astype(int), 16, 31)
    mul = np.clip(np.rint(real * 2.0 ** shift), 1, 65535).astype(np.int32)
    return IntConv(weight, bias, mul, shift.astype(np.int32), int(rng.integers(0, 256)), rng.integers(0, 256, 2048, np.uint8), 11, 8, stride)


def random_view(rng, words):
    """(words per pixel, words in the map per pixel, first word)"""
    if rng.random() < 0.3:
        return words, words, 0
    gap = int(rng.integers(1, 9))
    return words, words + gap, int(rng.integers(0, gap + 1))


def case(engine, rng, corner=None):
    """Runs one layer. Returns (description, equal, words)."""
    layer, w, h = random_layer(rng, corner)
    c2, k, _, c1 = layer.weight.shape
    x = rng.integers(0, 256, (h, w, c1), np.uint8)
    y = pixels(core.conv(x, layer))
    noise = lambda n: rng.integers(0, 1 << 64, n, np.uint64)
    (a, pitch_a, at_a), (b, pitch_b, at_b) = random_view(rng, -(-c1 // 8)), random_view(rng, -(-c2 // 8))
    source, before = noise(w * h * pitch_a), noise(len(y) // b * pitch_b)
    source.reshape(-1, pitch_a)[:, at_a:at_a + a] = pixels(x).reshape(-1, a)
    want = before.copy()
    want.reshape(-1, pitch_b)[:, at_b:at_b + b] = y.reshape(-1, b)
    packet = layer_packet(layer, h, w, stride2=layer.stride == 2)
    shape = lambda n, pitch: () if n == pitch else (n, pitch - n)
    header, s, t = engine.buffer(len(packet), packet), engine.buffer(len(source), source), engine.buffer(len(before), before)
    count = engine.layer(Span(header, 0, len(packet)), Span(s, at_a, w * h * a, *shape(a, pitch_a)), Span(t, at_b, len(y), *shape(b, pitch_b)))
    t.invalidate()
    text = f"{k}x{k}{' stride 2' if layer.stride == 2 else ''}, {w} x {h}, {c1} -> {c2} channels, views {a}/{pitch_a}+{at_a} -> {b}/{pitch_b}+{at_b}"
    return text, count == len(y) and np.array_equal(t, want), len(y)


def gated_case(engine, rng):
    """A class layer, then three layers at the cells that it has marked. Returns (description, equal, words)."""
    w, h, classes = int(rng.integers(2, 81)), int(rng.integers(2, 50)), 80
    c = [8 * int(rng.integers(1, 4)), *(4 * int(rng.integers(1, 5)) for _ in range(3))]
    x = rng.integers(0, 256, (h, w, c[0]), np.uint8)
    find = layer_of(rng, 1, c[0], classes)
    find.lut, find.lut_bits = None, 0
    logits = core.conv(x, find)
    best = logits.reshape(-1, classes).max(1)
    share = rng.choice([0.01, 0.1, 0.5, 1.0])                                 # of the cells that pass: a few, or all of them
    level = int(np.sort(best)[-max(1, round(share * len(best)))]) - 1
    passed = np.flatnonzero(best > level)
    marks = np.zeros((h, w), bool)
    marks.reshape(-1)[passed[:MAX_CAND]] = True
    near = dilate(marks)
    a, b, d = layer_of(rng, 3, c[0], c[1]), layer_of(rng, 3, c[1], c[2]), layer_of(rng, 1, c[2], c[3])
    ya = core.conv(x, a)
    yb = core.conv(ya, b)
    yd = core.conv(yb, d)
    chosen = lambda y, plane: pixels(y.reshape(1, -1, y.shape[2])[:, plane.reshape(-1)])
    trailer = np.array([min(len(passed), MAX_CAND) | (len(passed) > MAX_CAND) << 16 | 0xC << 60], np.uint64)
    steps = [(layer_packet(find, h, w, sink=CLASS, thr=level), pixels(x), trailer), (layer_packet(a, h, w, gate=DILATED), pixels(x), chosen(ya, near)),
             (layer_packet(b, h, w, gate=CELLS, compact=True), None, chosen(yb, marks)), (layer_packet(d, h, w, gate=CELLS, compact=True), None, chosen(yd, marks))]
    source, words, equal = None, 0, True
    for packet, sent, want in steps:
        header, target = engine.buffer(len(packet), packet), engine.buffer(len(want) + 8)
        source = Span(engine.buffer(len(sent), sent), 0, len(sent)) if sent is not None else source
        count = engine.layer(Span(header, 0, len(packet)), source, Span(target, 0, len(target)))
        target.invalidate()
        equal, words, source = equal and count == len(want) and np.array_equal(target[:count], want), words + len(want), Span(target, 0, count)
    return f"marked cells: {len(passed)} of {w} x {h}, channels {c}", equal, words


def run(cases, seed, exe=None, show=None):
    """`cases` layers, and a fifth as many groups of marked layers. Returns (cases that differ, words compared)."""
    rng, bad, words, board = np.random.default_rng(seed), [], 0, None
    for i in range(cases + cases // 5):
        if i % 50 == 0:
            if board and (board.counters()["errors"] or board.close()):
                bad.append("the bus protocol was violated")
            board = Board(exe=exe, latency=int(rng.integers(5, 200)), duty=float(rng.uniform(0.4, 1)), poll=int(rng.integers(5, 300)), seed=i + 1,
                          whole_buffers=bool(rng.integers(2)))
            engine = Accelerator(board)
        text, equal, n = gated_case(engine, rng) if i >= cases else case(engine, rng, CORNERS[i] if i < len(CORNERS) else None)
        words += n
        if not equal:
            bad.append(f"case {i} of seed {seed}: {text}")
        if show and (i + 1) % show == 0:
            print(f"{i + 1} cases, {words:,} words, {len(bad)} differ", flush=True)
    if board.counters()["errors"] or board.close():
        bad.append("the bus protocol was violated")
    return bad, words


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    t = time.time()
    bad, words = run(a.cases, a.seed, show=100)
    print(f"{a.cases} random layers, {a.cases // 5} groups with marked cells, {words:,} words, {len(bad)} failures, {time.time() - t:.0f} s")
    print("\n".join(bad[:10]))
    (ROOT / "results" / "random_layers.json").write_text(json.dumps(dict(layers=a.cases, groups=a.cases // 5, seed=a.seed, words=words, failures=len(bad))) + "\n")
    sys.exit(len(bad) > 0)
