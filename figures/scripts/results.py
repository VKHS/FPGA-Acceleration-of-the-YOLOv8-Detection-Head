"""Every result plot, drawn from the files in results/. Usage: python figures/scripts/results.py [name ...]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *

sys.path.insert(0, str(ROOT))
BLUES, ORANGES = ["#9dc8f7", "#418fe6", "#0f4a96"], ["#f9b999", "#f47230", "#8f3206"]
NAMES = {"coco8": "COCO8", "coco128": "COCO128", "voc07test": "VOC2007 test", "coco2017val": "COCO val2017"}
ORDER = ("coco8", "coco128", "voc07test", "coco2017val")
MET = ("AP50", "AP75", "AP90")


def biggest(prefix, names=("coco2017val", "coco128", "coco8")):
    for n in names:
        if (RESULTS / f"{prefix}_{n}.json").exists():
            return n, load(f"{prefix}_{n}")
    raise FileNotFoundError(prefix)


def pair_table(d):
    t = {(p["box"], p["cls"]): p for p in d["pairs"]}
    ref = t["float", "float"]
    return t, lambda b, c, m: 100 * (t[b, c][m] - ref[m])


def fig_title(fig, text, y=0.975):
    fig.suptitle(text, x=0.027, y=y, ha="left", va="top", fontsize=BASE + 1)


def dataset_note(d):
    return f"{NAMES[d['dataset']]}, {d['images']:,} images"


def sweep(ax, xs, curves, colors, labels, side="right", dx=0.12, zero=True):
    """Lines with ringed markers, named at their left end where the loss is largest."""
    for y, c in zip(curves, colors):
        ax.plot(xs, y, color=c, lw=2)
        ring(ax, xs, y, c)
    if zero:
        ax.axhline(0, color=SOFT, lw=1, ls=(0, (5, 3)), zorder=1)


def precision_bits():
    """Accuracy lost by weight and activation precision, branch by branch."""
    name, d = biggest("precision")
    _, loss = pair_table(d)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharey="row", gridspec_kw=dict(left=0.085, right=0.985, top=0.855, bottom=0.085, hspace=0.42, wspace=0.07))
    for row, (kind, bits, what) in enumerate((("weight", (3, 4, 5, 6, 7, 8), "weight"), ("act", (4, 5, 6, 7, 8, 10), "activation"))):
        for col, (branch, ramp) in enumerate((("box", BLUES), ("cls", ORANGES))):
            ax = axes[row, col]
            get = (lambda b, m: loss(f"{kind}{b}", "float", m)) if branch == "box" else (lambda b, m: loss("float", f"{kind}{b}", m))
            sweep(ax, bits, [[get(b, m) for b in bits] for m in MET], ramp, MET)
            ax.set_xticks(bits)
            ax.set_xlabel(f"{what} bits")
            title(ax, f"{'Box' if branch == 'box' else 'Class'} branch: {what}s")
            if col == 0:
                ax.set_ylabel("AP change, points")
            h = [plt.Line2D([], [], color=c, marker="o", lw=2, mec=PAPER, mew=1.2) for c in ramp]
            ax.legend(h, ["AP at IoU 0.50", "AP at IoU 0.75", "AP at IoU 0.90"], loc="lower right")
        ys = np.concatenate([l.get_ydata() for ax in axes[row] for l in ax.lines if len(l.get_ydata()) > 2])
        axes[row, 0].set_ylim(ys.min() * 1.1, max(ys.max(), 0) + 0.08 * abs(ys.min()))
    fig_title(fig, f"Fewer bits hurt the box branch at strict IoU, the class branch at loose IoU ({dataset_note(d)})")
    return save_plot(fig, "precision_bits")


def iou_profile():
    """Share of the AP that is lost at each IoU limit, for 4-bit and 3-bit weights in one branch."""
    name, d = biggest("precision")
    t, _ = pair_table(d)
    iou = np.arange(0.5, 1.0, 0.05)
    base = np.array(t["float", "float"]["per_iou"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw=dict(left=0.075, right=0.985, top=0.8, bottom=0.14, wspace=0.16))
    for ax, w in zip(axes, (4, 3)):
        b = 100 * (np.array(t[f"weight{w}", "float"]["per_iou"]) / base - 1)
        c = 100 * (np.array(t["float", f"weight{w}"]["per_iou"]) / base - 1)
        for y, col, lab in ((b, BOX, "box branch"), (c, CLS, "class branch")):
            ax.plot(iou, y, color=col)
            ring(ax, iou, y, col)
        ax.axhline(0, color=SOFT, lw=1, ls=(0, (5, 3)), zorder=1)
        ax.set_ylim(min(b.min(), c.min()) * 1.15, max(0.25, abs(min(b.min(), c.min())) * 0.12))
        ax.set_xticks(iou[::1], [f"{v:.2f}" for v in iou])
        ax.set_xlabel("IoU that counts as a hit")
        title(ax, f"{w}-bit weights in one branch")
        h = [plt.Line2D([], [], color=c_, marker="o", lw=2, mec=PAPER, mew=1.2) for c_ in (BOX, CLS)]
        ax.legend(h, ["in the box branch", "in the class branch"], loc="lower left")
    axes[0].set_ylabel("AP change, % of the floating-point AP")
    fig_title(fig, f"Class errors cost a similar share of the AP at every IoU; box errors cost more the stricter the IoU ({dataset_note(d)})")
    return save_plot(fig, "iou_profile")


def coordinates():
    """Precision of the box decoder: logits, exponential table, fraction of the distance."""
    name, d = biggest("precision")
    _, loss = pair_table(d)
    err = d["box_error"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.9), sharey="row", gridspec_kw=dict(left=0.08, right=0.985, top=0.85, bottom=0.095, hspace=0.18, wspace=0.08, height_ratios=[1.35, 1]))
    sets = (("logit", (5, 6, 7, 8, 10, 12), "bits of a box logit", "Box logits"), ("exp", (4, 6, 8, 10, 12), "bits of a table entry", "Exponential table"),
            ("frac", (1, 2, 3, 4, 5, 6), "fraction bits of a distance", "Distance, in fractions of a cell"))
    for (kind, bits, xl, tt), top, bot in zip(sets, axes[0], axes[1]):
        sweep(top, bits, [[loss(f"{kind}{b}", "float", m) for b in bits] for m in MET], BLUES, MET)
        y = [100 * (1 - err[f"{kind}{b}"]["mean_iou"]) for b in bits]
        bot.plot(bits, y, color=BOX)
        ring(bot, bits, y, BOX)
        for ax in (top, bot):
            ax.set_xticks(bits)
        top.set_xticklabels([])
        bot.set_xlabel(xl)
        title(top, tt)
    axes[0, 0].set_ylabel("AP change, points")
    axes[1, 0].set_ylabel("1 − mean IoU, %")
    ys = np.concatenate([l.get_ydata() for ax in axes[0] for l in ax.lines if len(l.get_ydata()) > 2])
    axes[0, 0].set_ylim(ys.min() * 1.1, max(ys.max(), 0) + 0.06 * abs(ys.min()))
    axes[1, 0].set_ylim(0, None)
    h = [plt.Line2D([], [], color=c, marker="o", lw=2, mec=PAPER, mew=1.2) for c in BLUES]
    axes[0, 1].legend(h, ["AP at IoU 0.50", "AP at IoU 0.75", "AP at IoU 0.90"], loc="lower right")
    fig_title(fig, f"What the box decoder needs: logits of 8 to 10 bits, a table of 8, distances to 1/16 cell ({dataset_note(d)})")
    return save_plot(fig, "coordinates")


def branch_grid():
    """AP for every combination of weight precision in the two branches, 8-bit activations."""
    from matplotlib.colors import LinearSegmentedColormap

    name, d = biggest("precision")
    t, loss = pair_table(d)
    ws = [f"W{w}A8" for w in (3, 4, 5, 6, 7, 8)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.25), gridspec_kw=dict(left=0.075, right=0.985, top=0.78, bottom=0.13, wspace=0.12))
    ramp = LinearSegmentedColormap.from_list("l", ["#8f3206", CLS, "#fbd9c6", "#ffffff"])
    for ax, m, tt in zip(axes, ("AP50", "AP75", "AP90"), ("AP at IoU 0.50", "AP at IoU 0.75", "AP at IoU 0.90")):
        a = np.array([[loss(b, c, m) for c in ws] for b in ws])
        ax.imshow(a, cmap=ramp, vmin=min(-8, a.min()), vmax=0, origin="lower", aspect="auto")
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{a[i, j]:.1f}".replace("-", "−"), ha="center", va="center", fontsize=TICK, color=PAPER if a[i, j] < -4.5 else INK)
        ax.set_xticks(range(6), [w[1] for w in ws])
        ax.set_yticks(range(6), [w[1] for w in ws] if ax is axes[0] else [])
        ax.set_xlabel("weight bits, class branch")
        ax.grid(False)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        title(ax, tt)
    axes[0].set_ylabel("weight bits, box branch")
    fig_title(fig, f"Loss in points for every pair of weight precisions, 8-bit activations ({dataset_note(d)})")
    return save_plot(fig, "branch_grid")


def box_error():
    """Distribution summary of the box error against the floating-point boxes."""
    name, d = biggest("precision")
    e = d["box_error"]
    rows = [("every word 8 bit", "U8"), ("hardware (8-bit weights, 10-bit logits)", "W8A8"), ("6-bit weights", "W6A8"), ("5-bit weights", "W5A8"), ("4-bit weights", "W4A8"), ("3-bit weights", "W3A8")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True, gridspec_kw=dict(left=0.26, right=0.985, top=0.79, bottom=0.15, wspace=0.06))
    y = np.arange(len(rows))[::-1]
    for ax, key, tt, xl in ((axes[0], "mean_px", "Mean corner error", "pixels of the 640 × 640 input"), (axes[1], "iou", "Mean IoU with the floating-point box", "IoU")):
        for s, (lab, mk) in enumerate(zip(("P3, stride 8", "P4, stride 16", "P5, stride 32"), "osD")):
            v = [e[k]["per_scale"][s]["mean_px" if key == "mean_px" else "mean_iou"] for _, k in rows]
            ring(ax, v, y + (1 - s) * 0.0, BLUES[s], marker=mk, size=8, label=lab)
        ax.set_xlabel(xl)
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        for yy in y:
            ax.axhline(yy, color=GRID, lw=0.7, zorder=0)
        title(ax, tt)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(y, [r for r, _ in rows])
    axes[0].tick_params(axis="y", length=0, labelcolor=INK)
    axes[0].set_xlim(0, None)
    axes[1].set_xlim(None, 1.0)
    axes[1].legend(loc="upper left")
    axes[0].set_ylim(-0.6, len(rows) - 0.4)
    fig_title(fig, f"How far quantisation moves the boxes ({dataset_note(d)}, {e['W8A8']['n']:,} detections)")
    return save_plot(fig, "box_error")


def thresholds():
    """Confidence threshold and candidate limit: accuracy, recall, candidates and NMS work."""
    name, d = biggest("candidates")
    single = [r for r in d["runs"] if r["mode"] == "single" and r["limit"] is None]
    conf = [r["conf"] for r in single]
    lim = [r for r in d["runs"] if r["limit"] is not None and r["conf"] == 0.001]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex="col", gridspec_kw=dict(left=0.08, right=0.985, top=0.855, bottom=0.085, hspace=0.16, wspace=0.17))
    a, b, c, e = axes.ravel()
    for ax, xs, rows in ((a, conf, single), (b, [r["limit"] for r in lim], lim)):
        for key, col, lab in (("AR", "#418fe6", "recall (AR, 100 detections)"), ("AP", INK, "AP")):
            v = [100 * r[key] for r in rows]
            ax.plot(xs, v, color=col)
            ring(ax, xs, v, col, label=lab)
        ax.set_xscale("log")
        ax.set_ylim(0, None)
        ax.legend(loc="lower left" if ax is a else "lower right")
    for ax, xs, rows in ((c, conf, single), (e, [r["limit"] for r in lim], lim)):
        for key, col, lab in (("candidates", CLS, "candidates"), ("nms_pairs", PS, "pairs compared in NMS")):
            v = np.array([r["kept" if key == "candidates" else key] for r in rows])
            ax.plot(xs, v, color=col)
            ring(ax, xs, v, col, label=lab)
        ax.set_yscale("log")
        ax.legend(loc="upper right" if ax is c else "lower right")
    c.set_xticks([0.001, 0.01, 0.1, 0.5], ["0.001", "0.01", "0.1", "0.5"])
    e.set_xticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1,000"])
    for ax in (c, e):
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    title(a, "Confidence threshold in the class filter")
    title(b, "Candidates kept per frame, best first, threshold 0.001")
    a.set_ylabel("%")
    c.set_ylabel("per frame")
    c.set_xlabel("confidence threshold")
    e.set_xlabel("candidate limit")
    fig_title(fig, f"What the threshold and the candidate limit cost and save ({dataset_note(d)})")
    return save_plot(fig, "thresholds")


def gating_clocks():
    """Distribution of the frame time of the gated head."""
    name, d = biggest("candidates")
    edges = np.linspace(3.8, 6.6, 41)
    pick = [g for g in d["gating"] if g["conf"] in (0.25, 0.05, 0.01, 0.001)]
    pick.sort(key=lambda g: -g["conf"])
    fig, axes = plt.subplots(len(pick), 1, figsize=(11, 4.6), sharex=True, gridspec_kw=dict(left=0.12, right=0.985, top=0.86, bottom=0.115, hspace=0.25))
    for ax, g in zip(axes, pick):
        h = np.array(g["histogram"]) / d["images"] * 100
        ax.bar((edges[:-1] + edges[1:]) / 2, h, width=(edges[1] - edges[0]) * 0.86, color=BOX)
        ax.axvline(d["dense_clocks"] / 1e6, color=INK, lw=1.4)
        ax.axvline(g["clocks_mean"] / 1e6, color=ALERT, lw=1.6)
        ax.set_yticks([])
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.set_ylabel(f"score\n≥ {g['conf']}", rotation=0, ha="right", va="center", labelpad=10)
        last = edges[1:][h > 0.06 * h.max()].max()
        ax.text(max(last, g["clocks_mean"] / 1e6) + 0.05, h.max() * 0.62, f"mean {g['clocks_mean']/1e6:.2f} M clocks = {g['clocks_mean']/125e3:.1f} ms", fontsize=TICK)
    axes[0].text(d["dense_clocks"] / 1e6 - 0.03, axes[0].get_ylim()[1] * 0.8, f"dense head {d['dense_clocks']/1e6:.2f} M", fontsize=TICK, ha="right")
    axes[-1].set_xlabel("clocks of one frame, millions (milliseconds at 125 MHz: × 8)")
    fig_title(fig, f"Frame time of the gated head, share of frames ({dataset_note(d)})")
    return save_plot(fig, "gating_clocks")


def ladder():
    """What each technique is worth."""
    d = load("strategies")
    rows = d["ladder"]
    fig, ax = plt.subplots(figsize=(11, 3.9), gridspec_kw=dict(left=0.285, right=0.975, top=0.86, bottom=0.135))
    n = len(rows)
    for i, r in enumerate(rows):
        y = n - 1 - i
        if i:
            ax.annotate("", (r["ms"] * 1.09, y + 0.0), (rows[i - 1]["ms"], y), arrowprops=dict(arrowstyle="-|>", color="#9edfcf", lw=3, shrinkA=0, shrinkB=0))
            ax.plot([rows[i - 1]["ms"]] * 2, [y, y + 1], color="#9edfcf", lw=3, solid_capstyle="round", zorder=1)
            f = rows[i - 1]["ms"] / r["ms"]
            ax.text(np.sqrt(rows[i - 1]["ms"] * r["ms"]) if f > 3 else rows[i - 1]["ms"] * 1.12, y + (0.2 if f > 3 else 0), f"× {f:.1f}", ha="center" if f > 3 else "left", va="center", fontsize=TICK, color=SOFT)
        ring(ax, [r["ms"]], [y], PL, size=11, zorder=5)
        ms = f"{r['ms']:,.0f} ms" if r["ms"] >= 100 else f"{r['ms']:.1f} ms"
        ax.text(r["ms"] / 1.14, y, ms, ha="right", va="center", fontsize=NOTE, fontweight="bold")
    two = load("ps_profile")["runs"]["int8_640"]["seconds"]["head"]
    ps = (two["compute"] + two["stall_low"]) / 1.92 * 1e3
    ax.axvline(ps, color=PS, lw=1.6, ls=(0, (5, 3)), zorder=0)
    ax.text(ps * 1.06, n - 0.62, f"the same head on the two\nCortex-A9 cores: {ps:.0f} ms", fontsize=TICK, color=SOFT, va="center")
    ax.set_xscale("log")
    ax.set_xlim(11, 22000)
    ax.set_ylim(-0.5, n - 0.35)
    ax.set_yticks(range(n)[::-1], [f"{r['name']}\n{r['mac']} product{'s' if r['mac'] > 1 else ''} per clock, {r['dsp']} DSP" for r in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xticks([30, 100, 300, 1000, 3000, 10000], ["30", "100", "300", "1,000", "3,000", "10,000"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("time of the whole head at 125 MHz, milliseconds")
    fig_title(fig, "Six steps from a plain loop nest to the accelerator")
    return save_plot(fig, "ladder")


def resources():
    """Utilisation of the device, block by block, from synthesis."""
    s = load("synthesis")
    dev, core, blk = s["device"], s["core"]["no4"], s["blocks"]
    parts = [("multiply-accumulate array", "y8_mac_array", 1, "#00b894"), ("line buffer and window", "y8_linebuf", 1, "#7ad9c5"), ("weight memory", "y8_weights", 1, "#00725c"),
             ("requantisers and tables", "y8_requant", 4, "#b5b5b5"), ("marks and class filter", ("y8_marks", "y8_class_filter"), 1, CLS), ("box decoder", "y8_box_decoder", 1, BOX)]
    keys = (("LUT", "LUT"), ("FF", "flip-flops"), ("BRAM36", "block RAM (36 Kb)"), ("DSP", "DSP slices"))
    fig, ax = plt.subplots(figsize=(11, 3.5), gridspec_kw=dict(left=0.13, right=0.985, top=0.83, bottom=0.27))
    for i, (k, _) in enumerate(keys):
        y, x = 3 - i, 0.0
        for lab, n, m, c in parts:
            v = sum(blk[q][k] for q in ((n,) if isinstance(n, str) else n)) * m / dev[k] * 100
            if v:
                ax.barh(y, v, left=x, height=0.6, color=c, edgecolor=PAPER, linewidth=1.2, label=lab if i == 0 else None)
            x += v
        tot = core[k] / dev[k] * 100
        if tot > x + 0.05:
            ax.barh(y, tot - x, left=x, height=0.6, color="#4a4a4a", edgecolor=PAPER, linewidth=1.2, label="control, FIFO, rest" if i == 0 else None)
            x = tot
        ax.text(max(x, tot) + 0.8, y, f"{core[k]:,.0f} of {dev[k]:,} = {tot:.0f} %", va="center", fontsize=NOTE, fontweight="bold")
    ax.set_yticks([3, 2, 1, 0], [t for _, t in keys])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of the XC7Z020")
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.spines["left"].set_visible(False)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.01), handlelength=1.2, columnspacing=1.8, fontsize=TICK)
    fig_title(fig, "The accelerator on the Zynq-7020, after synthesis with Yosys")
    return save_plot(fig, "resources")


def multiplier_cost():
    """Multipliers in LUTs against DSP slices, over weight precision, with the accuracy that each precision keeps."""
    s = load("synthesis")
    name, d = biggest("precision")
    _, loss = pair_table(d)
    ws = (3, 4, 5, 6, 8)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), gridspec_kw=dict(left=0.08, right=0.985, top=0.8, bottom=0.15, wspace=0.2))
    a, b = axes
    v = [s["lut_mac"][str(w)]["lut_per_mac"] for w in ws]
    a.bar([str(w) for w in ws], v, color=PL, width=0.6)
    for i, x in enumerate(v):
        a.text(i, x + 3, f"{x:.0f}", ha="center", fontsize=NOTE, fontweight="bold")
    a.set_ylabel("LUTs per product, adders included")
    a.set_xlabel("weight bits (activation: 8 bits)")
    a.set_ylim(0, 172)
    title(a, "A multiplier built from logic")
    free = s["device"]["LUT"] * 0.7 - s["core"]["no4"]["LUT"]
    more = [free / x for x in v]
    for (br, col, lab) in (("box", BOX, "box branch"), ("cls", CLS, "class branch")):
        y = [loss(f"W{w}A8", "float", "AP") if br == "box" else loss("float", f"W{w}A8", "AP") for w in ws]
        b.plot(more, y, color=col)
        ring(b, more, y, col, label=lab)
    for x, w in zip(more, ws):
        b.axvline(x, color=GRID, lw=0.7, zorder=0)
        b.text(x + {4: 5, 5: -5}.get(w, 0), 0.22, f"{w} bit", ha={4: "left", 5: "right"}.get(w, "center"), fontsize=TICK, color=SOFT)
    b.axhline(0, color=SOFT, lw=1, ls=(0, (5, 3)), zorder=1)
    b.set_ylim(min(l.get_ydata().min() for l in b.lines if len(l.get_ydata()) > 2) * 1.12, 0.55)
    b.set_xlim(0, 660)
    b.grid(False)
    b.set_xlabel("products per clock that fit into the free LUTs, beside the 288 of the DSP slices")
    b.set_ylabel("AP change, points")
    b.legend(loc="lower left")
    title(b, f"What low precision would buy, and cost ({NAMES[name]})")
    fig_title(fig, "Low-precision weights pay on this device only if the logic multiplies")
    return save_plot(fig, "multiplier_cost")


def volume():
    """Bytes per frame between DRAM and logic."""
    s = load("system")
    e = load("example")
    v = s["volume"]
    n = e["candidates"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), gridspec_kw=dict(left=0.155, right=0.97, top=0.78, bottom=0.17, wspace=0.62))
    a, b = axes
    rows = [("all logits\n(8,400 cells × 144)", s["logits_bytes"]), ("all boxes decoded\n(8,400 × 16 bytes)", 8400 * 16), (f"candidates only\n({n} × 16 bytes)", n * 16)]
    for i, (t, x) in enumerate(rows):
        ring(a, [x], [2 - i], PL, size=11)
        a.plot([100, x], [2 - i, 2 - i], color="#9edfcf", lw=3, zorder=1)
        a.text(x * 1.35, 2 - i, f"{x/1e6:.2f} MB" if x > 1e6 else f"{x/1e3:.0f} KB" if x > 1e4 else f"{x:,} bytes", va="center", fontsize=NOTE, fontweight="bold")
    a.set_xscale("log")
    a.set_xlim(100, 2.2e7)
    a.set_ylim(-0.6, 2.6)
    a.set_yticks([2, 1, 0], [t for t, _ in rows])
    a.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6, 1e7], ["100", "1 K", "10 K", "100 K", "1 M", "10 M"])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlabel("bytes returned for post-processing")
    title(a, "What the processor has to read")
    kinds = (("in", "to the logic", PL), ("out", "back to DRAM", "#9edfcf"))
    for i, m in enumerate(("dense", "gated")):
        x = 0
        for k, lab, c in kinds:
            w = v[m][k] / 1e6
            b.barh(1 - i, w, left=x, height=0.5, color=c, edgecolor=PAPER, linewidth=1.5, label=lab if i == 0 else None)
            b.text(x + w / 2, 1 - i, f"{w:.2f}", ha="center", va="center", fontsize=NOTE, color=PAPER if k == "in" else INK)
            x += w
        b.text(x + 0.12, 1 - i, f"{x:.2f} MB", va="center", fontsize=NOTE, fontweight="bold")
    b.set_yticks([1, 0], ["dense head", "gated head"])
    b.set_xlim(0, 10.2)
    b.set_ylim(-0.75, 1.5)
    b.set_xlabel("megabytes per frame, weights included")
    b.legend(loc="lower right", ncol=2, bbox_to_anchor=(1.02, -0.02), handlelength=1.2, fontsize=TICK)
    title(b, "All traffic of the head")
    for ax in axes:
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.spines["left"].set_visible(False)
    fig_title(fig, "Transfer volume, example frame at a threshold of 0.25")
    return save_plot(fig, "volume")


def ps_time():
    """Processor-only: where the time goes, by precision and input size."""
    d = load("ps_profile")
    rows = [("float32, 640", "float32_640"), ("int8, 640", "int8_640"), ("int8, 480", "int8_480"), ("int8, 320", "int8_320")]
    cols = {"backbone": "#4a30b8", "neck": "#8f7aea", "head": "#c9befa"}
    fig, ax = plt.subplots(figsize=(11, 3.4), gridspec_kw=dict(left=0.115, right=0.985, top=0.83, bottom=0.24))
    two = d["two_core_speedup"]
    for i, (t, k) in enumerate(rows):
        s, x = d["runs"][k]["seconds"], 0
        for p, c in cols.items():
            w = s[p]["compute"] / two
            ax.barh(3 - i, w, left=x, height=0.56, color=c, edgecolor=PAPER, linewidth=1.2, label=p if i == 0 else None)
            if w > 0.16:
                ax.text(x + w / 2, 3 - i, f"{w:.2f}", ha="center", va="center", fontsize=TICK, color=PAPER if p == "backbone" else INK)
            x += w
        lo, hi = d["runs"][k]["two_cores"]
        ax.plot([x, hi], [3 - i] * 2, color=SOFT, lw=1.2)
        ax.plot([lo, lo], [3 - i - 0.1, 3 - i + 0.1], color=SOFT, lw=1.2)
        ax.plot([hi, hi], [3 - i - 0.1, 3 - i + 0.1], color=SOFT, lw=1.2)
        ax.text(hi + 0.06, 3 - i, f"{lo:.2f} to {hi:.2f} s", va="center", fontsize=NOTE, fontweight="bold")
    ax.set_yticks([3, 2, 1, 0], [t for t, _ in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xlim(0, 7)
    ax.set_xlabel("seconds per frame on two cores")
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.spines["left"].set_visible(False)
    h, l = ax.get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=SOFT, lw=1.2))
    fig.legend(h, [*l, "waiting for memory, low and high estimate"], loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.01), handlelength=1.4)
    fig_title(fig, "YOLOv8n on the two Cortex-A9 cores at 650 MHz (pipeline and cache model)")
    return save_plot(fig, "ps_time")


def size_tradeoff():
    """Accuracy against latency over input size and arrangement."""
    s = load("system")["sizes"]
    sizes = (640, 480, 320)
    name = next(d for d in ("coco2017val", "coco128") if all((RESULTS / f"full_{d}_{n}.json").exists() for n in sizes))
    ap = {n: 100 * load(f"full_{name}_{n}")["modes"]["complete"]["single"]["AP"] for n in sizes}
    arr = [("processor only", "processor only", PS, "o"), ("head in logic", "gated head in logic, candidates returned", "#418fe6", "s"), ("all convolutions in logic", "all convolutions in logic, gated head", PL, "D")]
    fig, ax = plt.subplots(figsize=(11, 4.1), gridspec_kw=dict(left=0.075, right=0.985, top=0.87, bottom=0.125))
    for lab, key, c, mk in arr:
        below = key == "processor only"
        r = {n: next(q for q in s[str(n)]["rows"] if q["name"] == key) for n in sizes}
        x = [r[n]["latency"][0] * 1e3 for n in sizes]
        y = [ap[n] for n in sizes]
        for xi, n in zip(x, sizes):
            ax.plot([xi, r[n]["latency"][1] * 1e3], [ap[n]] * 2, color=c, lw=5, alpha=0.25, solid_capstyle="butt", zorder=1)
        ax.plot(x, y, color=c, lw=2)
        ring(ax, x, y, c, marker=mk, size=9, label=lab)
        for xi, yi, n in zip(x, y, sizes):
            ax.annotate(f"{n}", (xi, yi), xytext=(6, -9) if below else (-5, 8), textcoords="offset points", ha="left" if below else "right", va="top" if below else "baseline", fontsize=TICK, color=SOFT)
    ax.set_xscale("log")
    ax.set_xticks([30, 50, 100, 200, 500, 1000], ["30", "50", "100", "200", "500", "1,000"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(28, 1700)
    ax.set_xlabel("latency of one frame, milliseconds (logic at 100 MHz; bands: low to high memory latency of the processor)")
    ax.set_ylabel(f"AP on {NAMES[name]}, %")
    ax.set_ylim(min(ap.values()) - 3, max(ap.values()) + 2.5)
    ax.legend(loc="lower right", title="numbers at the marks: input size", title_fontsize=TICK)
    fig_title(fig, "Accuracy against latency: integer arithmetic from pixels to boxes")
    return save_plot(fig, "size_tradeoff")


def datasets():
    """AP on the four datasets: floating point, integer head, complete integer pipeline."""
    f = load("float_reference")
    rows = []
    for n in ORDER:
        r = dict(name=n, float=100 * f[n]["single"]["AP"], f75=100 * f[n]["single"]["AP75"], f50=100 * f[n]["single"]["AP50"])
        p = RESULTS / f"full_{n}_640.json"
        if p.exists():                                       # only datasets on which all three versions have run
            m = json.loads(p.read_text())["modes"]
            r.update(head=100 * m["head"]["single"]["AP"], complete=100 * m["complete"]["single"]["AP"])
            rows.append(r)
    fig, ax = plt.subplots(figsize=(11, 3.9), gridspec_kw=dict(left=0.07, right=0.985, top=0.85, bottom=0.2))
    w = 0.25
    for j, (k, c, lab) in enumerate((("float", "#b9b9b9", "floating point"), ("head", PL, "integer head and decoder (bit-exact with the RTL)"), ("complete", PS, "integer from pixels to boxes"))):
        xs = [i + (j - 1) * (w + 0.02) for i, r in enumerate(rows) if k in r]
        ys = [r[k] for r in rows if k in r]
        ax.bar(xs, ys, width=w, color=c, label=lab)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.9, f"{y:.1f}", ha="center", fontsize=TICK)
    ax.set_xticks(range(len(rows)), [f"{NAMES[r['name']]}\n{f[r['name']]['images']:,} images" for r in rows])
    ax.tick_params(axis="x", length=0, labelcolor=INK)
    ax.set_ylabel("AP, %")
    ax.set_ylim(0, 85)
    ax.legend(loc="upper right")
    fig_title(fig, "Accuracy on simple and medium datasets, best class of a cell")
    return save_plot(fig, "datasets")


def qualitative():
    """Detections of the integer pipeline beside the floating-point ones, on photographs without people."""
    from y8head import core, data, evaluate as ev
    from y8head.onnx_model import FloatReference
    from y8head.quant import Bits, Calibration, Decode, build_branch, decode_int

    pics = ("000000301421", "000000029596", "000000333772", "000000495054", "000000514376")
    ds = data.load("coco2017val", ROOT / "data")
    ref = FloatReference(ROOT / "data" / "yolov8n.pt")
    cal = Calibration.load(RESULTS / "calibration.json")
    box, cls = build_branch("box", Bits(out=10), cal), build_branch("cls", Bits(), cal)
    shots = []
    for n in pics:
        im, r, left, top, hw = data.read_image(next(p for p in ds.images if p.stem == n))
        f = ref.features(data.to_input(im))
        b, c = ref.head(f)
        fl = ev.detect(ev.dist_to_box(core.dfl_float(np.concatenate(b))), np.concatenate(c), conf=0.25, multi=False)
        q = ev.detect(ev.dist_to_box(decode_int(box.run(f), box, Decode(12, 6))), cls.to_float(cls.run(f)), conf=0.25, multi=False)
        nh, nw = round(hw[0] * r), round(hw[1] * r)
        shots.append((im[top:top + nh, left:left + nw], [np.array(v[0]) - [left, top, left, top] for v in (fl, q)], (fl, q)))
    aspect = [s[0].shape[1] / s[0].shape[0] for s in shots]
    W, left, gap = 11, 0.3, 0.13
    h = (W - 2 * left - 2 * gap) / sum(aspect[:3])            # the first row fills the width
    H = 0.62 + 2 * h + gap + 0.15
    fig = plt.figure(figsize=(W, H))
    for k, row in enumerate(((0, 1, 2), (3, 4))):
        x = left
        for i in row:
            w = aspect[i] * h
            ax = fig.add_axes([x / W, (H - 0.62 - h - k * (h + gap)) / H, w / W, h / H])
            x += w + gap
            im, (bf, bq), (fl, q) = shots[i]
            ih, iw = im.shape[:2]
            ax.imshow(im, interpolation="bilinear")
            ax.axis("off")
            for b in bf:
                ax.add_patch(Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fc="none", ec=PAPER, lw=2.6))
                ax.add_patch(Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fc="none", ec=INK, lw=0.8, ls=(0, (4, 3))))
            used = []
            px = iw / (w * 72)                                 # image pixels per point
            for b, s, c in zip(bq, q[1], q[2]):
                ax.add_patch(Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fc="none", ec=BOX, lw=1.7))
                t = f"{ref.names[int(c)]} {s:.2f}"
                tw, th = (len(t) * 3.35 + 4) * px, 10.5 * px
                spots = [(b[0], b[1] - th), (b[0], b[3]), (b[2] - tw, b[1] - th), (b[2] - tw, b[3]), (b[0], b[1]), (b[0], b[3] - th), (b[2], (b[1] + b[3]) / 2)]
                ok = [(u, v) for u, v in spots if u >= -2 and v >= -2 and u + tw <= iw + 2 and v + th <= ih + 2 and not any(u < p + r and p < u + tw and v < o + n and o < v + th for p, o, r, n in used)]
                u, v = ok[0] if ok else (min(max(b[0], 0), iw - tw), min(max(b[1], 0), ih - th))
                used.append((u, v, tw, th))
                ax.add_patch(Rectangle((u, v), tw, th, fc=BOX, ec="none", zorder=5))
                ax.text(u + tw / 2, v + th / 2, t, fontsize=6.5, color=PAPER, va="center", ha="center", zorder=6)
            ax.set_xlim(0, iw)
            ax.set_ylim(ih, 0)
    fx, fy = (x + 0.25) / W, (0.15 + h) / H
    fig.legend([plt.Line2D([], [], color=BOX, lw=2), plt.Line2D([], [], color=INK, lw=1, ls=(0, (4, 3)))], ["integer head and decoder,\nas in the logic", "floating point"], loc="upper left", bbox_to_anchor=(fx - 0.012, fy + 0.02))
    n = [sum(len(v[k][1]) for *_, v in shots) for k in (0, 1)]
    lost = []
    for *_, (fl, q) in shots:                                  # floating-point detections without a partner of the same class
        free = list(range(len(q[1])))
        for b, s, c in zip(*fl):
            m = [k for k in free if q[2][k] == c and np.abs(q[0][k] - b).max() < 24]
            if m:
                free.remove(m[0])
            else:
                lost.append(float(s))
    fig.text(fx, fy - 0.68 / H, f"{n[0]} detections in floating point,\n{n[1]} in integer arithmetic.\n\nThe {len(lost)} it drops had scores of\n{' and '.join(f'{v:.3f}' for v in sorted(lost))}.\n\nPhotographs: COCO, Flickr, CC BY 2.0;\ncredits in docs/references.md", fontsize=TICK, color=SOFT, va="top", linespacing=1.35)
    fig_title(fig, "Detections at a threshold of 0.25 on COCO val2017 photographs", y=1 - 0.17 / H)
    return save_plot(fig, "qualitative")


def operations():
    """Share of operations and parameters, and the split of the head."""
    from y8head.graph import conv_table, head_layers

    t = conv_table(640)
    parts = ("backbone", "neck", "head")
    mac = {p: sum(r["macs"] for r in t if r["part"] == p) / 1e6 for p in parts}
    par = {p: sum(r["weights"] for r in t if r["part"] == p) / 1e6 for p in parts}
    h = head_layers(640)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), gridspec_kw=dict(left=0.03, right=0.985, top=0.79, bottom=0.17, wspace=0.27, width_ratios=[1, 1.25]))
    a, b = axes
    col = {"backbone": "#b5b5b5", "neck": "#dcdcdc", "head": PL}
    for y, (d, unit) in enumerate(((par, "million weights"), (mac, "million multiply-accumulates"))):
        x, tot = 0, sum(d.values())
        for p in parts:
            w = d[p] / tot * 100
            a.barh(y, w, left=x, height=0.55, color=col[p], edgecolor=PAPER, linewidth=1.5, label=p if y == 0 else None)
            a.text(x + w / 2, y, f"{p}\n{w:.0f} %", ha="center", va="center", fontsize=NOTE, color=INK, fontweight="bold" if p == "head" else "normal")
            x += w
        a.text(0, y + 0.36, f"{tot:,.1f} {unit}" if tot < 100 else f"{tot:,.0f} {unit}", fontsize=TICK, color=SOFT)
    a.set_yticks([])
    a.set_ylim(-0.45, 1.65)
    a.set_xlim(0, 100)
    a.set_xlabel("% of the network")
    a.spines["left"].set_visible(False)
    a.grid(False)
    title(a, "The network")
    for s in range(3):
        x = 0
        for br, ramp in (("cls", ORANGES), ("box", BLUES)):
            for p in (1, 2, 3):
                m = next(r["macs"] for r in h if r["scale"] == s and r["branch"] == br and r["pos"] == p) / 1e6
                b.barh(2 - s, m, left=x, height=0.55, color=ramp[1] if p % 2 else ramp[0], edgecolor=PAPER, linewidth=1.5)
                x += m
        b.text(x + 14, 2 - s, f"{x:,.0f} M", va="center", fontsize=NOTE, fontweight="bold")
    b.set_yticks([2, 1, 0], ["P3, 80 × 80", "P4, 40 × 40", "P5, 20 × 20"])
    b.tick_params(axis="y", length=0, labelcolor=INK)
    b.set_xlim(0, 1420)
    b.set_xlabel("million multiply-accumulates, layers 1 to 3 of each branch from left to right")
    b.grid(True, axis="x")
    b.grid(False, axis="y")
    b.spines["left"].set_visible(False)
    b.legend([Rectangle((0, 0), 1, 1, fc=c) for c in (CLS, BOX)], ["class branch", "box branch"], loc="lower right", handlelength=1.2)
    title(b, "The head: three scales, two branches")
    share = sum(r["macs"] for r in h if r["scale"] == 0) / sum(r["macs"] for r in h)
    fig_title(fig, f"Where the operations are: the head is {mac['head'] / sum(mac.values()) * 100:.0f} % of YOLOv8n, its largest map {share * 100:.0f} % of the head")
    return save_plot(fig, "operations")


ALL = dict(operations=operations, qualitative=qualitative, ps_time=ps_time, precision_bits=precision_bits, iou_profile=iou_profile, coordinates=coordinates, branch_grid=branch_grid, box_error=box_error,
           thresholds=thresholds, gating_clocks=gating_clocks, ladder=ladder, resources=resources, multiplier_cost=multiplier_cost, volume=volume, size_tradeoff=size_tradeoff, datasets=datasets)

if __name__ == "__main__":
    pick = sys.argv[1:] or list(ALL)
    sys.exit(not all([ALL[n]() is not False for n in pick]))
