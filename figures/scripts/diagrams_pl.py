"""Diagrams of the accelerator: datapath, line buffer, DSP packing, arithmetic, box decoder, candidate gating."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from style import *

EX = load("example")
NPZ = np.load(ROOT / "build" / "example.npz")


def datapath():
    c = Canvas(11, 7.2)
    c.text(0.3, 6.98, "The accelerator: one 64-bit stream in, one 64-bit stream out, 288 products per clock", size=BASE + 1, ha="left")
    c.frame(1.05, 0.9, 8.95, 5.85, "", kind="pl", fill="#f7fcfa")
    # top row: control, read from right to left
    y = 5.72
    c.block(1.25, y, 3.6, 0.82, "Loader and controller", "pixel counts in and out, coupled by two\nup-down counters; one decision per clock", kind="none")
    c.block(5.5, y, 1.85, 0.82, "Marks", "plane M: candidates\nplane D: with neighbours", kind="none")
    c.block(8.0, y, 1.8, 0.82, "Candidate list", "score, class, cell;\n1,024 entries", kind="none")
    c.arrow([(8.0, y + 0.41), (7.35, y + 0.41)], label="replay", off=(0, 0.11))
    c.arrow([(5.5, y + 0.41), (4.85, y + 0.41)], label="skip", off=(0, 0.11))
    # data path
    y, h = 3.2, 1.35
    c.block(1.25, y, 1.35, h, "Line buffer", "12 banks:\n4 rows × 3 columns\n64 bit each\n12 BRAM36", kind="pl")
    c.block(2.95, y, 1.15, h, "Window", "9 positions\n× 8 channels\n576 bit", kind="pl")
    c.block(4.45, y, 1.75, h, "MAC array", "9 × 8 × 4 = 288\n144 DSP48E1,\nin 72 cascaded pairs,\n4 adder trees", kind="pl", lw=2)
    c.block(6.55, y, 1.2, h, "Accumulate", "4 × 25 bit,\nproven enough for\nthese weights", kind="pl")
    c.block(8.1, y, 1.7, h, "Requantise, SiLU", "4 lanes,\n1 DSP and one\n2 KB table each", kind="pl")
    for a, b in ((2.6, 2.95), (4.1, 4.45), (6.2, 6.55), (7.75, 8.1)):
        c.arrow([(a, y + h / 2), (b, y + h / 2)], color=PL, lw=2)
    c.arrow([(1.75, 5.72), (1.75, y + h)], label="write address", off=(0.5, 0.0), dashed=True)
    c.arrow([(3.4, 5.72), (3.4, y + h)], label="window address", off=(0.57, 0.0), dashed=True)
    # class scores go up, box logits and features go down
    c.block(8.1, 4.9, 1.7, 0.5, "Class filter", "best of 80, threshold", kind="cls", gap=0.17)
    c.arrow([(8.95, y + h), (8.95, 4.9)], color=CLS, lw=2)
    c.arrow([(8.95, 5.4), (8.95, 5.72)], color=CLS, lw=2)
    c.block(6.55, 1.95, 1.5, 0.62, "Box decoder", "softmax mean, corners", kind="box", gap=0.17)
    c.block(8.35, 1.95, 1.45, 0.62, "Features", "two groups per word", kind="none", gap=0.17)
    c.arrow([(8.45, y), (8.45, 2.88), (7.3, 2.88), (7.3, 2.57)], color=BOX, lw=2)
    c.arrow([(9.2, y), (9.2, 2.57)], color=PL, lw=2)
    c.block(6.55, 1.1, 3.25, 0.46, "Output FIFO, 64 words: the controller keeps room in it", kind="none", bold=False, size=TICK)
    c.arrow([(7.3, 1.95), (7.3, 1.56)], color=BOX, lw=2)
    c.arrow([(9.2, 1.95), (9.2, 1.56)], color=PL, lw=2)
    # weights
    c.block(4.2, 1.45, 2.0, 1.12, "Weight memory", "32 banks of 72 bit:\none 3 × 3 kernel per word;\n1,024 words, 64 BRAM36", kind="pl")
    c.arrow([(5.32, 2.57), (5.32, y)], color=PL, lw=2, label="2,304 bit", off=(0.4, 0))
    # streams
    c.arrow([(0.3, y + h / 2), (1.25, y + h / 2)], color=PL, lw=2.6)
    c.lines(0.62, y + h / 2 + 0.42, ["64 bit", "in"], color=INK)
    c.arrow([(1.15, y + h / 2), (1.15, 2.0), (4.2, 2.0)], color=PL, lw=1.6)
    c.text(2.7, 2.13, "weights, multipliers, tables", color=SOFT)
    c.arrow([(9.8, 1.33), (10.75, 1.33)], color=PL, lw=2.6)
    c.lines(10.4, 1.75, ["64 bit", "out"], color=INK)
    # time line
    c.text(0.3, 0.6, "clock", size=TICK, ha="left", color=SOFT)
    marks_ = [(1.9, "t", "address"), (3.5, "t + 5", "window, weights"), (5.32, "t + 13", "sums of products"), (7.15, "t + 14", "group complete"), (8.95, "t + 23", "result")]
    c.ax.plot([1.2, 9.9], [0.48, 0.48], color=SOFT, lw=1)
    for x, a, b in marks_:
        c.ax.plot([x], [0.48], "o", color=SOFT, ms=5)
        c.text(x, 0.66, a, size=TICK, bold=True)
        c.text(x, 0.28, b, size=TICK, color=SOFT)
    return c.save("datapath")


def linebuffer():
    c = Canvas(11, 4.9)
    c.text(0.3, 4.68, "The line buffer: every 3 × 3 window, and every 1 × 1 pixel, reads nine different banks in one clock", size=BASE + 1, ha="left")
    cols = ["#1b64be", "#519ced", "#b6d5f8"]
    g = 0.3
    x0, y0 = 0.75, 1.2
    c.text(x0 + 4.5 * g, 4.2, "a   3 × 3 layers", size=NOTE, bold=True)
    c.text(x0 + 4.5 * g, 3.94, "bank = (row mod 4, column mod 3)", color=SOFT)
    for r in range(8):
        for q in range(9):
            X, Y = x0 + q * g, y0 + (7 - r) * g
            b = (r % 4) * 3 + q % 3
            loaded = r < 5 or (r == 5 and q <= 5)
            old = r < 2
            c.rect(X, Y, g - 0.025, g - 0.025, cols[q % 3] if loaded and not old else "#ededed")
            c.text(X + g / 2 - 0.012, Y + g / 2 - 0.012, str(b), size=TICK, color=(PAPER if q % 3 < 2 else INK) if loaded and not old else FAINT)
    c.rect(x0 + 2 * g - 0.015, y0 + 3 * g - 0.015, 3 * g, 3 * g, "none", ec=ALERT, lw=2.2, zorder=6)
    c.text(x0 + 3.5 * g, y0 - 0.2, "window of the pixel in row 3, column 3", color=INK)
    c.text(x0 + 4.5 * g, y0 - 0.42, "coloured: still stored; the next pixel goes to bank 3", color=SOFT)
    for r in range(8):
        c.text(x0 - 0.14, y0 + (7 - r) * g + g / 2, str(r), size=TICK, color=FAINT)
    # banks
    bx, by = 4.35, 1.2
    c.text(bx + 1.2, 4.2, "b   Twelve banks", size=NOTE, bold=True)
    c.text(bx + 1.2, 3.94, "64 bit wide, 512 words, one BRAM36", color=SOFT)
    sel = {(r % 4) * 3 + q % 3 for r in (2, 3, 4) for q in (2, 3, 4)}
    for b in range(12):
        r, q = divmod(b, 3)
        c.block(bx + q * 0.82, by + (3 - r) * 0.62, 0.76, 0.54, f"bank {b}", kind="none", size=TICK, bold=b in sel, fill=cols[q] if b in sel else "#ededed", edge=ALERT if b in sel else "#c5c5c5",
                color=(PAPER if q < 2 else INK) if b in sel else FAINT, lw=1.6 if b in sel else 0.8)
    c.text(bx + 1.2, by - 0.2, "row 1 is free for the arriving pixels", color=SOFT)
    # 1x1
    px = 7.55
    c.text(px + 1.55, 4.2, "c   1 × 1 layers", size=NOTE, bold=True)
    c.text(px + 1.55, 3.94, "word j of a pixel goes to bank j mod 9", color=SOFT)
    c.text(px, 3.5, "one pixel of 80 channels = 10 words", ha="left")
    for j in range(10):
        c.block(px + j * 0.31, 3.02, 0.28, 0.3, str(j), kind="none", size=TICK, bold=False, fill=PL if j < 9 else TINT["pl"], edge=PL, color=PAPER if j < 9 else INK, radius=0.02)
    c.arrow([(px + 1.38, 2.98), (px + 1.38, 2.6)])
    c.block(px, 2.05, 2.76, 0.52, "step 0: words 0 to 8, 72 products per output", kind="pl", size=TICK, bold=False)
    c.arrow([(px + 2.93, 2.98), (px + 2.93, 1.9)])
    c.block(px + 1.0, 1.36, 2.08, 0.52, "step 1: word 9", kind="pl", size=TICK, bold=False)
    c.lines(px, 1.0, ["The same array works on 72 input channels", "instead of 9 positions × 8 channels."], ha="left", color=SOFT)
    return c.save("line_buffer")


def packing():
    c = Canvas(11, 5.9)
    c.text(0.3, 5.68, "Two 8-bit products in one DSP48E1, four in a cascaded pair", size=BASE + 1, ha="left")
    u = 0.2
    x0 = 0.45

    def word(y, fields, n, width=u):
        """fields: (high bit, low bit, text, colour, text colour), bit n-1 on the left."""
        for hi, lo, t, f, tc in fields:
            x = x0 + (n - 1 - hi) * width
            w = (hi - lo + 1) * width
            c.rect(x, y, w - 0.02, 0.34, f)
            c.text(x + w / 2 - 0.01, y + 0.17, t, size=TICK, color=tc)
            c.text(x + 0.03, y + 0.43, str(hi), size=TICK, color=FAINT, ha="left")
            if hi != lo and w > 0.5:
                c.text(x + w - 0.05, y + 0.43, str(lo), size=TICK, color=FAINT, ha="right")

    X = x0 + 25 * u + 0.12
    word(4.72, [(24, 17, "w1", BOX, PAPER), (16, 0, "0", "#ededed", FAINT)], 25)
    c.text(X, 4.89, "A: weight of output 1", ha="left")
    c.text(X, 4.52, "+  in the pre-adder", ha="left", color=SOFT)
    word(3.98, [(24, 8, "sign of w0", "#fbd9c6", INK), (7, 0, "w0", CLS, INK)], 25)
    c.text(X, 4.15, "D: weight of output 0", ha="left")
    word(3.16, [(17, 8, "0", "#ededed", FAINT), (7, 0, "x", PL, PAPER)], 18)
    c.text(x0 + 18 * u + 0.12, 3.33, "×  B: one activation for both outputs", ha="left")
    uu = u * 25 / 35
    word(2.24, [(34, 17, "w1·x + w1'·x'   (18 bits)", BOX, PAPER), (16, 0, "w0·x + w0'·x'   (17 bits)", CLS, INK)], 35, width=uu)
    c.text(X, 2.41, "P of the second slice", ha="left")
    c.lines(x0, 1.98, ["The low field cannot overflow: 2 · 127 · 255 = 64,770 < 2¹⁶.", "A negative low field borrows 1 from the high one, and bit 16 says so."], ha="left", color=SOFT)
    ex = dict(w1=-93, w0=-58, x=201, w1b=77, w0b=120, xb=34)
    ad1, ad2 = ex["w1"] * 2**17 + ex["w0"], ex["w1b"] * 2**17 + ex["w0b"]
    p = ad1 * ex["x"] + ad2 * ex["xb"]
    lo = ((p + 2**16) % 2**17) - 2**16
    hi = (p - lo) >> 17
    raw = p >> 17
    assert lo == ex["w0"] * ex["x"] + ex["w0b"] * ex["xb"] and hi == ex["w1"] * ex["x"] + ex["w1b"] * ex["xb"] and hi - raw == 1
    assert -(2**24) <= min(ad1, ad2, -127 * 2**17 - 127) and max(ad1, ad2, 127 * 2**17 + 127) < 2**24 and -(2**34) <= p < 2**34
    c.frame(0.45, 0.25, 10.1, 1.3, "", kind="none", fill="#fafafa")
    c.lines(0.62, 1.34, [f"Example: x = {ex['x']}, x' = {ex['xb']}, w1 = {ex['w1']}, w1' = {ex['w1b']}, w0 = {ex['w0']}, w0' = {ex['w0b']}, so P = {p:,}.".replace("-", "−"),
                         f"Low field, bits 16..0:  {lo:,} = ({ex['w0']}) · {ex['x']} + {ex['w0b']} · {ex['xb']}".replace("-", "−"),
                         f"High field, bits 34..17:  {raw:,}; plus bit 16, which is 1:  {hi:,} = ({ex['w1']}) · {ex['x']} + {ex['w1b']} · {ex['xb']}".replace("-", "−"),
                         "For every output the array adds the 36 borrow bits with one popcount, not with 36 carry chains."], ha="left", gap=0.27)
    # the pair
    bx = 8.0
    c.text(bx + 1.28, 5.28, "one cascaded pair", bold=True, size=NOTE)
    for y, t, a, d, b, tail in ((4.02, "slice 0", "w1", "w0", "x", ""), (2.42, "slice 1", "w1'", "w0'", "x'", "one clock later")):
        c.block(bx + 0.62, y, 1.35, 1.0, "DSP48E1", f"(A + D) × B\n{'+ cascade' if tail else ''}", kind="pl")
        for k, n in enumerate((a, d, b)):
            yy = y + 0.8 - k * 0.3
            c.arrow([(bx + 0.28, yy), (bx + 0.62, yy)], color=(BOX, CLS, PL)[k])
            c.text(bx + 0.13, yy, n)
        if tail:
            c.text(bx + 0.4, y - 0.14, tail, color=SOFT)
    c.arrow([(bx + 1.3, 4.02), (bx + 1.3, 3.42)], color=PL, lw=2, label="48 bit, dedicated wires", off=(0.82, 0))
    c.arrow([(bx + 1.97, 2.92), (bx + 2.5, 2.92)], color=PL, lw=2, label="P", off=(0, 0.12))
    return c.save("dsp_packing")


def arithmetic():
    """Requantiser datapath over the real table of one layer, and its error."""
    from y8head.quant import Bits, Calibration, build_branch, silu

    b = build_branch("cls", Bits(), Calibration.load(RESULTS / "calibration.json"))
    L = b.layers[0][0]
    sy, zy = Calibration.load(RESULTS / "calibration.json").activation("model.22.cv3.0.0", 8)
    reach = max(8.0, sy * (255 - zy))
    idx = np.arange(-1024, 1024)
    x = idx * reach / 1024
    fig = plt.figure(figsize=(11, 5.6))
    ax0 = fig.add_axes([0, 0.56, 1, 0.44])
    ax0.set_xlim(0, 11)
    ax0.set_ylim(0, 2.464)
    ax0.axis("off")
    c = Canvas.__new__(Canvas)
    c.fig, c.ax, c.w, c.h, c.checks, c.free = fig, ax0, 11, 2.464, [], []
    c.text(0.3, 2.25, "From the accumulator to the next layer's 8-bit activation: one multiplier and one table per lane", size=BASE + 1, ha="left")
    xs = [(0.3, 1.35, "Sum", "72 · steps products\n25 bit"), (2.0, 1.45, "+ bias", "weights' zero-point\nterm folded in"), (3.8, 1.6, "× multiplier", "16 bit per channel,\none 25 × 18 DSP"),
          (5.75, 1.45, ">> shift", "16 to 31, rounded\nin the post-adder"), (7.55, 1.35, "Saturate", "11 bit: the\ntable address"), (9.25, 1.45, "SiLU table", "2,048 × 8 bit,\none RAMB18")]
    for i, (X, w, t, s) in enumerate(xs):
        c.block(X, 0.85, w, 0.95, t, s, kind="pl")
        if i:
            px, pw = xs[i - 1][0], xs[i - 1][1]
            c.arrow([(px + pw, 1.32), (X, 1.32)], color=PL, lw=2)
    c.text(5.5, 0.5, "t = (acc · mul + 2^(shift − 1)) >> shift        y = table[ saturate(t) + 1024 ]", size=NOTE)
    a = fig.add_axes([0.07, 0.1, 0.4, 0.4])
    a.plot(x, silu(x), color="#b9b9b9", lw=5, label="SiLU", solid_capstyle="round")
    a.step(x, (L.lut.astype(int) - zy) * sy, color=PL, lw=1.4, where="mid", label="table (class branch, P3, layer 1)")
    a.axhline(0, color=GRID, lw=0.8)
    a.set_xlim(-8, 4.8)
    a.set_ylim(-0.5, 4.8)
    a.set_xlabel("value before the activation")
    a.set_ylabel("value after it")
    a.legend(loc="upper left")
    a.set_title("The table follows the curve in steps of one 8-bit output code")
    e = fig.add_axes([0.57, 0.1, 0.4, 0.4])
    grid = np.linspace(-8, sy * (255 - zy), 20001)
    for n, col, lab, ls in ((8, "#b6d5f8", "8-bit address", "-"), (9, "#519ced", "9 bit", "-"), (11, "#0f4a96", "11 bit, one RAMB18", "-")):
        s = reach / 2 ** (n - 1)
        q = np.clip(np.rint(grid / s), -(2 ** (n - 1)), 2 ** (n - 1) - 1)
        y = np.clip(np.rint(silu(q * s) / sy) + zy, 0, 255)
        err = np.abs((y - zy) * sy - silu(grid)) / sy
        k = 200
        e.plot(grid[: len(grid) // k * k].reshape(-1, k).mean(1), err[: len(err) // k * k].reshape(-1, k).max(1), color=col, label=lab, ls=ls)
    e.axhline(0.5, color=SOFT, lw=1.2, ls=(0, (5, 3)))
    e.text(-7.9, 0.56, "rounding alone: 0.5", fontsize=TICK, color=SOFT)
    e.set_xlim(-8, 4.4)
    e.set_ylim(0, 2.6)
    e.set_xlabel("value before the activation")
    e.set_ylabel("largest error, output codes")
    e.legend(loc="upper left")
    e.set_title("Addressing with 11 bits makes the table as good as rounding")
    return c.save("arithmetic")


def decoder():
    """The box decoder with the numbers of one real candidate."""
    from y8head.quant import exp_table

    rec = max((r for r in EX["records"] if r["cls"] == 62), key=lambda r: r["score"])
    k = rec["scale"] + 3
    n = NPZ[f"box{k}"].shape[0]
    z = NPZ[f"box{k}"][rec["cy"], rec["cx"]].reshape(4, 16).astype(int)
    T = exp_table(10, 4, 12)
    side = 0
    d = z[side].max() - z[side]
    e = T[d]
    N, D = int((np.arange(16) * e).sum()), int(e.sum())
    q = (N * 128 + D) // (2 * D)
    dist = [int((int((np.arange(16) * T[z[s].max() - z[s]]).sum()) * 128 + int(T[z[s].max() - z[s]].sum())) // (2 * int(T[z[s].max() - z[s]].sum()))) for s in range(4)]
    stride = 8 << rec["scale"]
    fig = plt.figure(figsize=(11, 6.4))
    ax0 = fig.add_axes([0, 0, 1, 1])
    ax0.set_xlim(0, 11)
    ax0.set_ylim(0, 6.4)
    ax0.axis("off")
    c = Canvas.__new__(Canvas)
    c.fig, c.ax, c.w, c.h, c.checks, c.free = fig, ax0, 11, 6.4, [], []
    c.text(0.3, 6.18, f"The box decoder on a real candidate: the monitor of the example frame, P{k} cell ({rec['cx']}, {rec['cy']}), its left side", size=BASE + 1, ha="left")
    xs = [(0.3, 1.55, "Record", "16 logits, 4 per clock;\nfind the maximum"), (2.1, 1.5, "Subtract", "d = max − z\nsaturate at 255"), (3.85, 1.5, "Exponential table", "4,095 · exp(−d / 16)\n256 × 12 bit"),
          (5.6, 1.75, "Two sums", "N = Σ i · e, D = Σ e\nshifts and adds only"), (7.6, 1.5, "Divide", "10 stages,\n4 + 6 result bits"), (9.35, 1.35, "Corner", "centre ± distance,\nshift by the scale")]
    for i, (X, w, t, s) in enumerate(xs):
        c.block(X, 4.75, w, 0.95, t, s, kind="box")
        if i:
            px, pw = xs[i - 1][0], xs[i - 1][1]
            c.arrow([(px + pw, 5.22), (X, 5.22)], color=BOX, lw=2)
    c.text(0.3, 4.48, "One side every 4 clocks, one box every 16: no multiplier, no DSP slice", color=SOFT, ha="left")
    a = fig.add_axes([0.06, 0.4, 0.26, 0.25])
    a.bar(range(16), z[side] / 16, color=BOX, width=0.82)
    a.axhline(0, color=SOFT, lw=0.8)
    a.set_title("logits z (10 bit, steps of 1/16)", pad=4)
    a.set_xlabel("distance bin i")
    b = fig.add_axes([0.385, 0.4, 0.26, 0.25])
    b.bar(range(16), e, color="#519ced", width=0.82)
    b.set_title("table outputs e", pad=4)
    b.set_xlabel("distance bin i")
    for x in (a, b):
        x.set_xticks([0, 5, 10, 15])
    c.lines(7.45, 3.98, [f"N = {N:,}    D = {D:,}", f"q = floor((2⁷ · N + D) / (2 · D)) = {q}", f"distance = {q} / 64 = {q / 64:.3f} cells"], ha="left", gap=0.27, size=NOTE)
    ex = float((np.exp(z[side] / 16) / np.exp(z[side] / 16).sum() * np.arange(16)).sum())
    c.lines(7.45, 3.08, [f"exact softmax mean: {ex:.4f} cells,", f"error {abs(q / 64 - ex) * stride:.2f} pixels at stride {stride}"], ha="left", gap=0.2, color=SOFT)
    im = fig.add_axes([0.06, 0.03, 0.29, 0.275])
    rgb = NPZ["rgb"]
    box = np.array([rec["x1"], rec["y1"], rec["x2"], rec["y2"]]) / 8.0
    x0, y0, x1, y1 = max(0, int(box[0]) - 50), max(0, int(box[1]) - 25), min(640, int(box[2]) + 50), min(640, int(box[3]) + 25)
    im.imshow(rgb, interpolation="bilinear")
    im.set_xlim(x0, x1)
    im.set_ylim(y1, y0)
    im.axis("off")
    cx, cy = (rec["cx"] + 0.5) * stride, (rec["cy"] + 0.5) * stride
    im.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fc="none", ec=BOX, lw=2.2))
    im.add_patch(Rectangle((cx - stride / 2, cy - stride / 2), stride, stride, fc="none", ec=CLS, lw=1.8))
    im.annotate("", (box[0], cy), (cx, cy), arrowprops=dict(arrowstyle="-|>", color=PAPER, lw=1.8, shrinkA=0, shrinkB=0))
    c.lines(4.1, 1.75, [f"distances (left, top, right, bottom) = {dist[0]}, {dist[1]}, {dist[2]}, {dist[3]}  in 1/64 cell",
                        f"centre = ({rec['cx']} + ½, {rec['cy']} + ½) cells, stride {stride}",
                        f"corners = ({box[0]:.3f}, {box[1]:.3f}) to ({box[2]:.3f}, {box[3]:.3f}) pixels"], ha="left", gap=0.27, size=NOTE)
    c.lines(4.1, 0.8, ["Record word 0: four corners, 16 bit each, unit 1/8 pixel", f"Record word 1: logit {rec['score']} (score {1 / (1 + np.exp(-rec['score'] / 16)):.2f}), class {rec['cls']} (tv), scale {rec['scale']}, column {rec['cx']}, row {rec['cy']}"], ha="left", gap=0.23, color=SOFT)
    return c.save("box_decoder")


def gating():
    """Class branch first: what is left for the box branch, on the example frame."""
    from matplotlib.colors import LinearSegmentedColormap

    fig = plt.figure(figsize=(11, 6.9))
    fig.text(0.027, 0.965, f"The class branch decides where boxes are computed: {EX['candidates']} of 8,400 cells pass a score of {EX['confidence']:.2f}", fontsize=BASE + 1, va="top")
    ramp = LinearSegmentedColormap.from_list("o", ["#ffffff", "#fbd9c6", CLS, "#8f3206"])
    h, gap = 0.235, 0.045
    heads = ["frame and decoded boxes", "best class logit per cell", "candidates and neighbours", "box branch, thousand clocks"]
    xs = [0.055, 0.282, 0.509, 0.79]
    w = h * 6.9 / 11
    for x, t in zip(xs, heads):
        fig.text(x if x < 0.7 else 0.752, 0.895, t, fontsize=NOTE, va="bottom")
    dense, gated = EX["clocks"]["dense"], EX["clocks"]["gated"]
    for i, k in enumerate((3, 4, 5)):
        y = 0.645 - i * (h + gap)
        n = (80, 40, 20)[i]
        a = fig.add_axes([xs[0], y, w, h])
        a.imshow(NPZ["rgb"], interpolation="bilinear")
        recs = [r for j, r in enumerate(EX["records"]) if r["scale"] == i]
        keep = set(NPZ["keep"].tolist())
        for j, r in enumerate(EX["records"]):
            if r["scale"] == i:
                b = np.array([r["x1"], r["y1"], r["x2"], r["y2"]]) / 8
                a.add_patch(Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fc="none", ec=BOX if j in keep else "#9dc8f7", lw=2 if j in keep else 0.7, zorder=3 if j in keep else 2))
        a.set_ylabel(f"P{k}, {n} × {n}", fontsize=NOTE)
        m = fig.add_axes([xs[1], y, w, h])
        m.imshow(NPZ[f"best{k}"] / 16, cmap=ramp, vmin=-8, vmax=2, interpolation="nearest")
        d = fig.add_axes([xs[2], y, w, h])
        M, D = NPZ[f"M{k}"], NPZ[f"D{k}"]
        d.imshow(np.where(M, 2, np.where(D, 1, 0)), cmap=LinearSegmentedColormap.from_list("b", ["#f2f2f2", "#9dc8f7", "#0f4a96"]), vmin=0, vmax=2, interpolation="nearest")
        d.set_xlabel(f"{int(M.sum())} candidates, {int(D.sum())} with neighbours", fontsize=TICK, labelpad=3)
        for q in (a, m, d):
            q.set_xticks([])
            q.set_yticks([])
            q.grid(False)
            for s in q.spines.values():
                s.set_visible(True)
                s.set_color("#c5c5c5")
        b = fig.add_axes([xs[3], y + 0.02, 0.185, h - 0.03])
        vals = [sum(v["clocks"] for q, v in src.items() if q.startswith(f"P{k}.box")) / 1e3 for src in (dense, gated)]
        b.barh([1, 0], vals, color=["#b6d5f8", BOX], height=0.5)
        b.set_yticks([1, 0], ["dense", "gated"])
        b.set_xlim(0, 2150)
        b.set_ylim(-0.6, 1.6)
        b.grid(False)
        b.tick_params(axis="y", length=0)
        b.spines["bottom"].set_visible(False)
        b.set_xticks([])
        for yy, v in zip((1, 0), vals):
            b.text(v + 30, yy, f"{v:,.0f}", va="center", fontsize=TICK)
    return save_diagram(fig, "gating")


def save_diagram(fig, name):
    fig.savefig(DIAGRAMS / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"{name}.png")
    return True


if __name__ == "__main__":
    fs = dict(datapath=datapath, linebuffer=linebuffer, packing=packing, arithmetic=arithmetic, decoder=decoder, gating=gating)
    pick = sys.argv[1:] or list(fs)
    sys.exit(not all([fs[n]() for n in pick]))
