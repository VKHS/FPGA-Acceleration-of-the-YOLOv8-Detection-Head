"""Block diagrams of the detector and of the platform: network, head, Zynq-7020."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from style import *

from y8head.graph import SCALES, conv_table, head_layers

T = conv_table()
MM = lambda *prefixes: sum(r["macs"] for r in T if any(r["name"] == p or r["name"].startswith(p + ".") for p in prefixes)) / 1e6


def network():
    c = Canvas(11, 5.75)
    c.text(0.3, 5.52, "YOLOv8n at 640 × 640: feature maps by resolution, multiply-accumulates (M = million) in every stage", size=BASE + 1, ha="left")
    ys = {2: 4.35, 4: 3.45, 8: 2.55, 16: 1.5, 32: 0.45}
    H = 0.72
    for s, y in ys.items():
        n = 640 // s
        c.rect(0.22, y - 0.1, 10.56, H + 0.2, "#f7f7f7", zorder=0)
        c.text(0.74, y + H / 2, f"stride {s}\n{n} × {n}", size=TICK, color=SOFT)
    bx = 1.35
    stages = [(2, "Conv", "16 channels", ["model.0"]), (4, "Conv + C2f", "32 channels", ["model.1", "model.2"]), (8, "Conv + C2f", "64 channels", ["model.3", "model.4"]),
              (16, "Conv + C2f", "128 channels", ["model.5", "model.6"]), (32, "Conv + C2f + SPPF", "256 channels", ["model.7", "model.8", "model.9"])]
    for s, t, ch, names in stages:
        c.block(bx, ys[s], 1.75, H, t, f"{ch}, {MM(*names):.0f} M", kind="mem")
    for a, b in ((2, 4), (4, 8), (8, 16), (16, 32)):
        c.arrow([(bx + 0.87, ys[a]), (bx + 0.87, ys[b] + H)])
    tx, ux = 3.95, 6.15
    c.block(tx, ys[16], 1.6, H, "C2f", f"128 channels, {MM('model.12'):.0f} M", kind="mem")
    c.block(tx, ys[8], 1.6, H, "C2f", f"64 channels, {MM('model.15'):.0f} M", kind="mem")
    c.block(ux, ys[16], 1.6, H, "C2f", f"128 channels, {MM('model.18'):.0f} M", kind="mem")
    c.block(ux, ys[32], 1.6, H, "C2f", f"256 channels, {MM('model.21'):.0f} M", kind="mem")
    for s in (8, 16):
        c.arrow([(bx + 1.75, ys[s] + H / 2), (tx, ys[s] + H / 2)])
    c.arrow([(bx + 1.75, ys[32] + H / 2 + 0.12), (tx + 0.8, ys[32] + H / 2 + 0.12), (tx + 0.8, ys[16])], label="upsample", at=0.78, off=(-0.42, 0))
    c.arrow([(tx + 0.8, ys[16] + H), (tx + 0.8, ys[8])], label="upsample", off=(-0.42, 0.02))
    c.arrow([(bx + 1.75, ys[32] + H / 2 - 0.12), (ux, ys[32] + H / 2 - 0.12)])
    c.arrow([(tx + 1.6, ys[16] + H / 2), (ux, ys[16] + H / 2)])
    c.arrow([(tx + 1.3, ys[8]), (tx + 1.3, ys[8] - 0.19), (ux + 0.8, ys[8] - 0.19), (ux + 0.8, ys[16] + H)], label=f"Conv, {MM('model.16'):.0f} M", at=0.42, off=(0.1, 0.11))
    c.arrow([(ux + 0.8, ys[16]), (ux + 0.8, ys[32] + H)], label=f"Conv, {MM('model.19'):.0f} M", off=(0.48, 0.02))
    hx = 8.55
    for s, name, sx in ((8, "P3", tx), (16, "P4", ux), (32, "P5", ux)):
        y = ys[s]
        i = SCALES.index(name)
        c.arrow([(sx + 1.6, y + H / 2), (hx, y + H / 2)])
        c.text(hx - 0.27, y + H / 2 + 0.13, name, size=NOTE, bold=True)
        c.block(hx, y + H / 2 + 0.03, 2.1, H / 2 - 0.03, "", "", kind="box")
        c.text(hx + 1.05, y + H * 0.77, f"box branch, {MM(f'model.22.cv2.{i}'):.0f} M", size=TICK)
        c.block(hx, y, 2.1, H / 2 - 0.03, "", "", kind="cls")
        c.text(hx + 1.05, y + H * 0.23, f"class branch, {MM(f'model.22.cv3.{i}'):.0f} M", size=TICK)
    c.text(bx + 0.87, 5.29, "backbone", size=NOTE, bold=True)
    c.text((tx + ux + 1.6) / 2, 5.29, "neck", size=NOTE, bold=True)
    c.text(hx + 1.05, 5.29, "detection head", size=NOTE, bold=True)
    # shares
    tot = sum(r["macs"] for r in T) / 1e6
    part = {p: sum(r["macs"] for r in T if r["part"] == p) / 1e6 for p in ("backbone", "neck", "head")}
    b = sum(r["macs"] for r in head_layers() if r["branch"] == "box") / 1e6
    x, y, w = 3.95, 4.42, 6.7
    c.text(x, y + 0.52, f"{tot:,.0f} M multiply-accumulates per frame", size=TICK, ha="left", color=SOFT)
    for lab, v, fc, tc in (("backbone", part["backbone"], "#cfcfcf", INK), ("neck", part["neck"], "#e3e3e3", INK), ("box", b, BOX, PAPER), ("class", part["head"] - b, CLS, INK)):
        ww = w * v / tot
        c.rect(x, y, ww - 0.03, 0.34, fc)
        c.text(x + ww / 2, y + 0.17, f"{lab} {100 * v / tot:.0f} %", size=TICK, color=tc)
        x += ww
    c.arrow([(x - w * part["head"] / tot, y - 0.07), (x - 0.03, y - 0.07)], both=True, lw=1)
    c.text(x - w * part["head"] / tot / 2, y - 0.2, f"the head: {100 * part['head'] / tot:.1f} % of the work", size=TICK)
    return c.save("network")


def head():
    c = Canvas(11, 6.3)
    c.text(0.3, 6.08, "The detection head: 18 convolutions, two branches, three scales (M = million multiply-accumulates, bars to scale)", size=BASE + 1, ha="left")
    rows = head_layers()
    top = max(r["macs"] for r in rows)
    cols = [1.75, 3.5, 5.25]
    w, h = 1.5, 0.52
    for i, p in enumerate(SCALES):
        y0 = 4.1 - i * 1.78
        n = (80, 40, 20)[i]
        ch = (64, 128, 256)[i]
        c.rect(0.22, y0 - 0.1, 6.78, 1.68, "#f7f7f7", zorder=0)
        c.block(0.35, y0 + 0.35, 0.95, 0.78, p, f"{n} × {n}\n{ch} ch", kind="mem")
        for j, br in enumerate(("box", "cls")):
            y = y0 + (0.92 if j == 0 else 0.1)
            col = BOX if br == "box" else CLS
            rr = [r for r in rows if r["scale"] == i and r["branch"] == br]
            for k, r in enumerate(rr):
                c.block(cols[k], y, w, h, f"{r['k']} × {r['k']}   {r['c1']} to {r['c2']}", f"{r['macs'] / 1e6:.0f} M", kind=br, size=TICK)
                c.rect(cols[k], y - 0.07, w * r["macs"] / top, 0.045, col)
                if k:
                    c.arrow([(cols[k - 1] + w, y + h / 2), (cols[k], y + h / 2)])
            c.arrow([(1.3, y0 + 0.74), (1.52, y0 + 0.74), (1.52, y + h / 2), (cols[0], y + h / 2)])
    c.text(cols[0] + w / 2, 5.77, "layer 1, SiLU", size=TICK, color=SOFT)
    c.text(cols[1] + w / 2, 5.77, "layer 2, SiLU", size=TICK, color=SOFT)
    c.text(cols[2] + w / 2, 5.77, "layer 3, linear", size=TICK, color=SOFT)
    # right side: how one cell becomes one box
    c.frame(7.3, 0.28, 3.5, 5.6, "One cell, one box", dy=0.14)
    c.text(7.45, 5.4, "Box branch: 64 logits = 4 sides × 16 bins", size=TICK, ha="left")
    rng = np.array([0.2, 0.3, 0.4, 0.8, 2.2, 4.4, 5.3, 3.6, 1.4, 0.5, 0.2, 0, -.2, -.3, -.3, -.4])
    e = np.exp(rng)
    e /= e.sum()
    x0, yb, bw = 7.65, 4.1, 0.175
    for k, v in enumerate(e):
        c.rect(x0 + k * bw, yb, bw - 0.03, 0.02 + v * 1.75, BOX)
    ev = (e * np.arange(16)).sum()
    c.ax.plot([x0 + (ev + 0.43) * bw] * 2, [yb - 0.05, yb + 1.1], color=INK, lw=1.2, ls=(0, (4, 3)), zorder=5)
    c.text(x0 + (ev + 0.43) * bw + 0.1, yb + 0.98, f"mean {ev:.2f} cells", size=TICK, ha="left")
    c.text(x0 + bw / 2, yb - 0.14, "0", size=TICK, color=SOFT)
    c.text(x0 + 15.4 * bw, yb - 0.14, "15", size=TICK, color=SOFT)
    c.text(x0 + 8 * bw, yb - 0.14, "distance bin", size=TICK, color=SOFT)
    c.text(9.05, 3.66, "softmax, then the mean: one distance per side", size=TICK)
    gx, gy, g = 7.75, 1.55, 0.23
    for k in range(9):
        c.ax.plot([gx, gx + 11 * g], [gy + k * g * 0.95] * 2, color=GRID, lw=0.7, zorder=2)
    for k in range(12):
        c.ax.plot([gx + k * g] * 2, [gy, gy + 8 * g * 0.95], color=GRID, lw=0.7, zorder=2)
    px, py = gx + 5.5 * g, gy + 3.5 * g * 0.95
    c.rect(px - g / 2, py - g * 0.475, g, g * 0.95, TINT["cls"], ec=CLS, zorder=3)
    L, TT, R, B = 3.6 * g, 3.3 * g, 4.1 * g, 2.3 * g
    c.rect(px - L, py - B, L + R, TT + B, "none", ec=BOX, lw=2, zorder=4)
    for dx, dy, t, ox, oy in ((-L, 0, "left", 0, 0.1), (R, 0, "right", 0, 0.1), (0, TT, "top", 0.2, 0.1), (0, -B, "bottom", 0.28, 0.02)):
        c.arrow([(px, py), (px + dx, py + dy)], color=BOX, lw=1.3, zorder=5)
        c.text(px + dx * 0.55 + ox, py + dy * 0.55 + oy, t, size=TICK)
    c.text(9.05, 1.3, "corner = (cell centre ± distance) × stride", size=TICK)
    c.text(7.45, 0.94, "Class branch: 80 logits", size=TICK, ha="left")
    c.text(7.45, 0.62, "score = sigmoid(logit), so a threshold on the score\nis a threshold on the logit: no sigmoid in hardware", size=TICK, ha="left", color=SOFT)
    return c.save("head")


def zynq():
    c = Canvas(11, 6.2)
    c.text(0.3, 5.98, "PYNQ-Z2 (Zynq XC7Z020-1): what the detector has to work with", size=BASE + 1, ha="left")
    c.frame(0.25, 1.35, 5.35, 4.35, "Processing system (PS)", kind="ps", fill="#f7f5fe")
    for i, x in enumerate((0.45, 2.2)):
        c.block(x, 4.0, 1.6, 1.2, f"Cortex-A9 core {i}", "650 MHz\nNEON: 16 × 128 bit\n32 KB data cache", kind="ps")
        c.arrow([(x + 0.8, 4.0), (x + 0.8, 3.62)], both=True)
    c.block(0.45, 3.0, 3.35, 0.62, "Snoop control, level-2 cache 512 KB", "8 ways, 32-byte lines", kind="ps")
    c.block(3.98, 4.0, 1.45, 1.2, "Peripherals", "SD, Ethernet,\nUSB, interrupts", kind="ps", bold=False)
    c.block(0.45, 1.55, 4.98, 0.62, "DDR controller, central interconnect", "4 ports, shared by the cores and the programmable logic", kind="ps")
    c.arrow([(2.1, 3.0), (2.1, 2.17)], both=True, label="cache misses", off=(0.55, 0))
    c.arrow([(4.7, 4.0), (4.7, 2.17)], both=True)
    c.block(0.45, 0.3, 4.98, 0.62, "512 MB DDR3, 16 bit at 1050 Mb/s per pin", "2.1 GB/s peak; frames, feature maps, weights live here", kind="mem")
    c.arrow([(2.9, 1.55), (2.9, 0.92)], both=True, lw=2.4)
    c.frame(6.75, 0.3, 4.0, 5.4, "Programmable logic (PL)", kind="pl", fill="#f4fbf9")
    res = [("LUT, 6 inputs", "53,200"), ("flip-flops", "106,400"), ("DSP48E1, 25 × 18 bit", "220"), ("block RAM, 36 Kb", "140 (630 KB)")]
    for i, (a, b) in enumerate(res):
        y = 5.12 - i * 0.27
        c.text(6.95, y, a, size=TICK, ha="left")
        c.text(10.55, y, b, size=TICK, ha="right", bold=True)
    c.block(6.95, 2.62, 1.45, 0.95, "AXI DMA", "memory to stream,\nstream to memory", kind="pl")
    c.block(9.0, 1.5, 1.55, 2.07, "Accelerator", "9 × 8 × 4 MAC array\nline buffer, weights,\nclass filter,\nbox decoder", kind="pl", lw=1.8)
    c.arrow([(8.4, 3.3), (9.0, 3.3)], color=PL, lw=2, label="64 b", off=(0, 0.11))
    c.arrow([(9.0, 2.87), (8.4, 2.87)], color=PL, lw=2, label="64 b", off=(0, -0.11))
    c.arrow([(6.95, 3.1), (6.2, 3.1), (6.2, 1.86), (5.43, 1.86)], both=True, color=PL, lw=2.4)
    c.lines(6.17, 3.82, ["HP port", "64 bit", "1 GB/s each way", "at 125 MHz"])
    c.block(6.95, 0.5, 1.75, 0.62, "DMA registers", "AXI-Lite, GP port", kind="pl", bold=False)
    c.arrow([(5.43, 1.66), (6.45, 1.66), (6.45, 0.78), (6.95, 0.78)], both=True, dashed=True)
    c.arrow([(7.67, 1.12), (7.67, 2.62)], both=True, dashed=True)
    c.lines(9.78, 0.98, ["its configuration arrives", "in the data stream"], color=SOFT)
    return c.save("zynq")


if __name__ == "__main__":
    ok = [f() for f in (network, head, zynq)]
    sys.exit(not all(ok))
