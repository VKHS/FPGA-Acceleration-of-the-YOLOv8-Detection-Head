"""Diagrams of the system around the accelerator: splits, block design, stream format, frame timeline, word widths, checks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *

sys.path.insert(0, str(ROOT))


def partitions():
    """Who computes what in the four arrangements, with the latency of a frame."""
    rows = load("system")["sizes"]["640"]["rows"]
    c = Canvas(11, 6.35)
    c.text(0.3, 6.13, "Four ways to split the detector between processor and logic", size=BASE + 1, ha="left")
    stages = [("Backbone", 1.0), ("Neck", 0.75), ("Class\nbranch", 0.72), ("Box\nbranch", 0.72), ("Threshold,\ndecode", 0.95), ("NMS", 0.6)]
    plans = [("a", "Processor only", "PPPPPP", "", rows[0]),
             ("b", "Head in logic, all logits returned", "PPLLPP", "1.21 MB of logits", rows[1]),
             ("c", "Gated head in logic, candidates returned", "PPLGLP", "16 bytes per candidate", rows[2]),
             ("d", "All convolutions in logic, gated head", "LLLGLP", "maps stay in DRAM; pooling, upsampling\nand additions on the processor", rows[4])]
    top = max(r["latency"][0] for r in rows)
    X0, W = 7.1, 2.75
    c.text(0.3, 5.72, "who computes what", color=SOFT, ha="left")
    c.text(X0, 5.72, "latency of one frame, milliseconds", color=SOFT, ha="left")
    for k, (a, name, plan, note, r) in enumerate(plans):
        y = 4.62 - k * 1.27
        c.text(0.3, y + 0.82, a, bold=True, size=BASE, ha="left")
        c.text(0.55, y + 0.82, name, size=NOTE, ha="left", bold=True)
        x = 0.55
        for i, (t, w) in enumerate(stages):
            kind = "ps" if plan[i] == "P" else "pl"
            c.block(x, y, w, 0.56, t.replace("\\\n", "\n"), kind=kind, size=TICK, bold=False, gap=0.15, dashed=plan[i] == "G")
            if i:
                c.arrow([(x - 0.17, y + 0.28), (x, y + 0.28)], color=PL if plan[i] != "P" and plan[i - 1] != "P" else SOFT)
            x += w + 0.17
        if note:
            c.lines(0.55, y - 0.16, note.splitlines(), ha="left", color=SOFT, gap=0.155)
        lo = r["ps"][0] * 1e3, r["pl"][0] * 1e3
        s = W / (top * 1e3)
        c.rect(X0, y + 0.1, lo[0] * s, 0.36, PS)
        c.rect(X0 + lo[0] * s + 0.015, y + 0.1, max(lo[1] * s - 0.015, 0) if lo[1] else 0, 0.36, PL)
        end = X0 + sum(lo) * s + 0.1
        c.text(end, y + 0.28, f"{r['latency'][0]*1e3:,.0f} to {r['latency'][1]*1e3:,.0f}", ha="left", size=NOTE, bold=True)
    c.rect(X0, 0.12, 0.2, 0.15, PS)
    c.text(X0 + 0.28, 0.195, "processor (model, two cores)", ha="left")
    c.rect(X0 + 2.12, 0.12, 0.2, 0.15, PL)
    c.text(X0 + 2.4, 0.195, "logic, 125 MHz", ha="left")
    return c.save("partitions")


def block_design():
    c = Canvas(11, 6.2)
    c.text(0.3, 5.98, "The system on the Zynq-7020: one DMA engine on one high-performance port", size=BASE + 1, ha="left")
    c.frame(0.25, 0.35, 3.5, 5.3, "Processing system", kind="ps", fill="#f7f5fe")
    c.frame(4.5, 0.35, 6.25, 5.3, "Programmable logic, one clock (FCLK0, 125 MHz)", kind="pl", fill="#f7fcfa")
    c.block(0.5, 4.1, 3.05, 1.05, "Cortex-A9 × 2", "backbone and neck with NEON;\nbuilds packets once, starts the DMA;\nNMS on the candidates", kind="ps")
    c.block(0.5, 2.95, 3.05, 0.62, "DDR3 controller", "512 MB, 16 bit, 1,050 Mb/s per pin", kind="mem")
    c.lines(0.5, 2.62, ["contiguous buffers (CMA)"], ha="left", color=SOFT)
    b = [("18 layer headers", "weights, tables: 1.0 MB, fixed"), ("P3, P4, P5", "from the neck: 0.72 MB"), ("two working maps", "0.51 MB each, reused"), ("records", "16 bytes per candidate")]
    for i, (t, s) in enumerate(b):
        c.block(0.5, 2.02 - i * 0.5, 3.05, 0.44, "", kind="mem", radius=0.03)
        c.text(0.6, 2.24 - i * 0.5, t, ha="left", bold=True, size=TICK)
        c.text(3.45, 2.24 - i * 0.5, s, ha="right", color=SOFT)
    c.arrow([(1.2, 4.1), (1.2, 3.57)], both=True, color=PS)
    # PL side
    c.block(4.7, 3.95, 1.3, 1.15, "AXI\nSmartConnect", "32-bit control\nfrom port GP0", kind="none", size=NOTE)
    c.block(6.4, 1.55, 1.5, 3.0, "AXI DMA", "64 bit, bursts of\n16 words;\n\nMM2S: header,\nthen pixels\n\nS2MM: results,\nends at TLAST", kind="none")
    c.block(8.65, 1.55, 1.9, 3.0, "Accelerator", "18 layers per frame\non one engine;\n\nno registers to set:\nthe header of a\nlayer carries its\nconfiguration", kind="pl", lw=2)
    c.block(4.7, 1.8, 1.3, 1.0, "AXI\nSmartConnect", "64-bit data\nto port HP0", kind="none", size=NOTE)
    c.arrow([(3.55, 4.65), (4.7, 4.65)], color=PS)
    c.text(4.12, 4.78, "GP0", color=SOFT)
    c.arrow([(6.0, 4.3), (6.4, 4.3)], color=SOFT)
    c.arrow([(3.55, 3.15), (4.02, 3.15), (4.02, 2.3), (4.7, 2.3)], both=True, color=PL, lw=2)
    c.text(4.24, 2.75, "HP0", color=SOFT)
    c.arrow([(6.0, 2.5), (6.4, 2.5)], color=PL, lw=2)
    c.arrow([(6.4, 2.1), (6.0, 2.1)], color=PL, lw=2)
    c.arrow([(7.9, 3.6), (8.65, 3.6)], color=PL, lw=2.6, label="64 bit", off=(0, 0.13))
    c.arrow([(8.65, 2.4), (7.9, 2.4)], color=PL, lw=2.6, label="64 bit", off=(0, 0.13))
    c.lines(4.7, 1.15, ["For every layer the driver starts the receiver, sends the header, sends the pixels from where they",
                        "already lie, and waits for TLAST. The class filter returns the number of candidates, so the driver",
                        "skips the three box layers of a scale without any."], ha="left", color=SOFT, gap=0.2)
    return c.save("block_design")


def packet():
    from y8head.graph import head_layers
    from y8head.perf import load_clocks

    c = Canvas(11, 5.6)
    c.text(0.3, 5.38, "One layer is one packet of 64-bit words: no registers, no addresses, no state between layers", size=BASE + 1, ha="left")
    # packet
    y = 4.35
    parts = [("configuration", "2", 1.2, "none"), ("bias, multiplier, shift", "1 per output channel", 1.75, "none"), ("SiLU table", "256, hidden layers", 1.45, "none"),
             ("weights", "36 per address", 2.6, "pl"), ("pixels", "C1 / 8 per pixel, row by row", 2.95, "mem")]
    x = 0.45
    for t, s, w, k in parts:
        c.block(x, y, w - 0.04, 0.6, t, s, kind=k, gap=0.16, radius=0.02, size=NOTE)
        x += w
    c.text(0.45, 4.18, "header: built once, kept in DRAM", ha="left", color=SOFT)
    c.text(7.45, 4.18, "sent from the map's own buffer", ha="left", color=SOFT)

    def bits(y, title, fields, note):
        u = 9.95 / 64
        c.text(0.45, y + 0.62, title, ha="left", bold=True, size=NOTE)
        c.text(10.4, y + 0.62, note, ha="right", color=SOFT)
        for hi, lo, t, f in fields:
            xx, w = 0.45 + (63 - hi) * u, (hi - lo + 1) * u
            c.rect(xx, y, w - 0.015, 0.34, f)
            if t:
                c.text(xx + w / 2, y + 0.17, t, size=TICK, color=PAPER if f in (BOX, PL) else INK)
            c.text(xx + w - 0.03, y - 0.1, str(lo), ha="right", color=FAINT, size=TICK) if w > 0.16 else None

    g1, g2 = "#d7efe8", "#efefef"
    bits(3.0, "configuration word 0", [(63, 52, "", g2), (51, 50, "sc", g1), (49, 42, "zero pt", g1), (41, 41, "", BOX), (40, 40, "", BOX), (39, 38, "gt", g1), (37, 36, "sk", g1), (35, 35, "", BOX),
                                      (34, 34, "", BOX), (33, 27, "groups out", g1), (26, 20, "words in", g1), (19, 10, "height", g1), (9, 0, "width", g1)],
         "sc scale, gt gate, sk sink; single bits from the left: table, compact, stride 2, 1 × 1")
    bits(2.02, "record word 0", [(63, 48, "y2", BOX), (47, 32, "x2", BOX), (31, 16, "y1", BOX), (15, 0, "x1", BOX)], "box corners, signed, 1/8 pixel")
    bits(1.04, "record word 1", [(63, 48, "", g2), (47, 40, "row", g1), (39, 32, "column", g1), (31, 26, "", g2), (25, 24, "sc", g1), (23, 16, "class", CLS), (15, 0, "class logit", CLS)],
         "logit signed, 1/16; the sigmoid is left to the processor")
    tot = sum(load_clocks(r["c1"], r["c2"], r["k"], r["pos"] < 3) for r in head_layers(640))
    c.text(0.45, 0.5, f"The headers of the 18 layers hold {tot * 8 / 1e6:.2f} MB; loading them takes {tot / 6580712 * 100:.1f} % of the clocks of a dense head.", ha="left", color=SOFT)
    return c.save("packet")


def timeline():
    e = load("example")["clocks"]
    mhz = 125
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.0), sharex=True, gridspec_kw=dict(left=0.085, right=0.985, top=0.79, bottom=0.185, hspace=0.6))
    col = {"cls": (CLS, "#f9b999"), "box": (BOX, "#9dc8f7")}
    for ax, mode in zip(axes, ("dense", "gated")):
        t = 0.0
        for i, (n, v) in enumerate(e[mode].items()):
            s, b = n.split(".")
            d, load_ = v["clocks"] / mhz / 1e3, v["load"] / mhz / 1e3
            k = b[:3]
            ax.add_patch(Rectangle((t, 0), load_, 1, fc="#4a4a4a", ec="none"))
            ax.add_patch(Rectangle((t + load_, 0), max(d - load_ - 0.04, 0.01), 1, fc=col[k][0] if int(b[3]) % 2 else col[k][1], ec="none"))
            if d > 1.55:
                ax.text(t + d / 2, 0.5, b[3], ha="center", va="center", fontsize=TICK, color=PAPER if k == "box" and int(b[3]) % 2 else INK)
            t += d
        edges, t = [], 0.0
        for s in ("P3", "P4", "P5"):
            d = sum(v["clocks"] for n, v in e[mode].items() if n.startswith(s)) / mhz / 1e3
            edges.append((t, t + d, s))
            t += d
        for a, b, s in edges:
            ax.plot([a, b - 0.15], [1.22, 1.22], color=SOFT, lw=1.2, clip_on=False)
            ax.text((a + b) / 2, 1.3, s, ha="center", va="bottom", fontsize=TICK, color=SOFT)
        ax.text(t + 0.5, 0.5, f"{t:.1f} ms", va="center", fontsize=NOTE, fontweight="bold")
        ax.set_xlim(0, 58)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0.5], [f"{mode} head"])
        ax.tick_params(axis="y", length=0)
        ax.grid(False)
        ax.spines["left"].set_visible(False)
    axes[1].set_xlabel("milliseconds at 125 MHz, clock counts of the RTL simulation")
    h = [Rectangle((0, 0), 1, 1, fc=c_) for c_ in (CLS, "#f9b999", BOX, "#9dc8f7", "#4a4a4a")]
    fig.legend(h, ["class layers 1, 3", "class layer 2", "box layers 1, 3", "box layer 2", "loading weights and tables"], loc="lower center", ncol=5, bbox_to_anchor=(0.53, -0.015), handlelength=1.2, columnspacing=1.8)
    fig.suptitle("One frame on the accelerator: three scales, class branch before box branch", x=0.027, ha="left", fontsize=BASE + 1, y=0.985)
    fig.savefig(DIAGRAMS / "timeline.png", dpi=200)
    plt.close(fig)
    print("timeline.png")
    return True


def widths():
    """Word widths through the two branches."""
    rows = [("activation", 8, "unsigned, zero point", "pl"), ("weight", 8, "signed, −127 to 127", "pl"), ("product", 16, "two per DSP slice", "pl"), ("pair of products", 17, "cascade; 18 bits for the upper field", "pl"),
            ("sum of 72", 23, "72 · 127 · 255 < 2²²", "pl"), ("accumulator", 25, "these weights need 24 for any input", "pl"), ("accumulator × multiplier", 41, "16-bit multiplier", "pl"), ("table address", 11, "after the shift", "pl"),
            ("class logit", 8, "steps of 1/16", "cls"), ("box logit", 10, "steps of 1/16", "box"), ("max − logit", 8, "saturates at 255", "box"), ("exponential", 12, "4,095 for the maximum", "box"),
            ("sum of e", 16, "16 · 4,095", "box"), ("sum of i · e", 19, "120 · 4,095", "box"), ("distance", 10, "4 integer and 6 fraction bits", "box"), ("corner", 16, "steps of 1/8 pixel", "box")]
    fig, ax = plt.subplots(figsize=(11, 4.9), gridspec_kw=dict(left=0.175, right=0.985, top=0.91, bottom=0.11))
    col = dict(pl=PL, cls=CLS, box=BOX)
    n = len(rows)
    for i, (t, b, s, k) in enumerate(rows):
        y = n - 1 - i
        for q in range(b):
            ax.add_patch(Rectangle((q + 0.05, y - 0.36), 0.9, 0.72, fc=col[k], ec="none"))
        ax.text(b + 0.5, y, f"{b} bit", va="center", fontsize=TICK, fontweight="bold")
        ax.text(b + 3.3, y, s, va="center", fontsize=TICK, color=SOFT)
    ax.set_yticks(range(n)[::-1], [r[0] for r in rows])
    ax.set_xlim(0, 58)
    ax.set_ylim(-0.6, n - 0.4)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xticks([0, 8, 16, 24, 32, 40, 48])
    ax.set_xlabel("bits")
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    fig.suptitle("Word widths from the feature map to the box", x=0.027, ha="left", fontsize=BASE + 1, y=0.985)
    h = [Rectangle((0, 0), 1, 1, fc=c_) for c_ in (PL, CLS, BOX)]
    ax.legend(h, ["convolution engine, both branches", "class branch", "box branch and decoder"], loc="lower right", handlelength=1.2)
    fig.savefig(DIAGRAMS / "widths.png", dpi=200)
    plt.close(fig)
    print("widths.png")
    return True


def verification():
    """Who is compared with whom, and on how many words."""
    sys.path.insert(0, str(ROOT / "scripts"))
    h, r, n, a, s, o = (load(k) for k in ("hls_csim", "rtl_sim", "rtl_network", "ps_engine", "system_sim", "check_official"))
    m = lambda v: f"{v / 1e6:.1f} million"
    arm = [x for x in a if x["build"].endswith("arm")]
    assert all(x["ok"] for x in h) and all(x["ok"] for x in r) and not sum(x["errors"] for x in n["layers"]) and not sum(x["int8_differences"] for x in arm)
    assert all(x["features_equal"] and x["records_equal"] and x["detections_equal"] for x in s)
    c = Canvas(11, 5.55)
    c.text(0.3, 5.33, "The chain of comparisons: one change of accuracy, then equal words", size=BASE + 1, ha="left")
    y = 4.0
    c.block(0.3, y, 2.3, 0.85, "Published network", "yolov8n.pt in PyTorch", kind="none")
    c.block(4.35, y, 2.3, 0.85, "Floating-point reference", "ONNX graphs, saved maps", kind="none")
    c.block(8.4, y, 2.3, 0.85, "Integer reference", "y8head/quant.py and\na C++ core", kind="none", lw=2, edge=INK)
    d = o["largest_difference"]
    c.arrow([(2.6, y + 0.42), (4.35, y + 0.42)])
    c.lines(3.47, y + 0.84, ["equal to rounding:", f"boxes within {d['box_px']:.4f} px"], color=SOFT)
    c.arrow([(6.65, y + 0.42), (8.4, y + 0.42)], color=ALERT)
    c.lines(7.52, y + 0.84, ["accuracy changes", "here, and only here"], color=INK)
    c.text(0.3, 3.45, "every word equal:", ha="left", bold=True, size=NOTE)
    cols = [(0.3, "HLS C++", "pl", "C simulation, widths checked", f"{m(sum(x['words'] for x in h))} words,", f"{len(h)} runs"),
            (3.0, "Verilog, head", "pl", "Verilator, two memories", f"{m(sum(x['words'] for x in r))} words,", f"{len(r)} runs"),
            (5.7, "Verilog, 63 layers", "pl", "Verilator", f"{m(sum(x['words'] for x in n['layers']))} words,", "one frame"),
            (8.4, "ARM engine", "ps", "Cortex-A9 code in QEMU", f"{m(sum(x['words'] for x in arm))} logits,", f"{len(arm)} frames")]
    bus = 3.17
    c.arrow([(9.55, y), (9.55, bus)], head=False)
    c.arrow([(1.45, bus), (9.55, bus)], head=False)
    for x, t, k, sub, n1, n2 in cols:
        c.arrow([(x + 1.15, bus), (x + 1.15, 2.93)])
        c.block(x, 1.95, 2.3, 0.98, t, f"{sub}\n{n1} {n2}", kind=k)
    c.block(3.0, 0.35, 5.0, 1.0, "The whole system", f"ARM code, board driver and Verilog in one loop:\nfeature maps, records and detections of {len(s)} frames equal", kind="none", lw=1.6)
    for x0, x1 in ((4.15, 4.15), (9.55, 7.2)):
        c.arrow([(x0, 1.95), (x0, 1.62), (x1, 1.62), (x1, 1.35)] if x0 != x1 else [(x0, 1.95), (x1, 1.35)])
    c.block(0.3, 0.35, 2.3, 1.0, "Clock model", "equal to the simulation\nin every layer", kind="none")
    c.arrow([(3.5, 1.95), (3.5, 1.62), (1.45, 1.62), (1.45, 1.35)])
    c.block(8.4, 0.35, 2.3, 1.0, "Place and route", "XC7Z020-1, 125 MHz\nmet with three seeds", kind="none")
    return c.save("verification")


if __name__ == "__main__":
    fs = dict(partitions=partitions, block_design=block_design, packet=packet, timeline=timeline, widths=widths, verification=verification)
    pick = sys.argv[1:] or list(fs)
    sys.exit(not all([fs[n]() for n in pick]))
