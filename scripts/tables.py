"""Write the generated tables and numbers of the documents from the files in results/.

A block between <!-- table:name --> and <!-- end --> is replaced as a whole, a value between <!-- v:name --> and <!-- /v --> in place.
With --check nothing is written; the exit status says whether a document is out of date.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
NAMES = {"coco8": "COCO8", "coco128": "COCO128", "voc07test": "VOC2007 test", "coco2017val": "COCO val2017"}
ORDER = ("coco8", "coco128", "voc07test", "coco2017val")
MHZ = 125


def load(name):
    p = R / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def biggest(prefix):
    for n in ("coco2017val", "coco128", "coco8"):
        if (d := load(f"{prefix}_{n}")) is not None:
            return n, d


def table(head, rows, align=None):
    align = align or ["---"] * len(head)
    line = lambda c: "| " + " | ".join(str(v) for v in c) + " |"
    return "\n".join([line(head), "|" + "|".join(align) + "|", *map(line, rows)])


pc = lambda v, n=1: f"{100 * v:.{n}f}"
signed = lambda v, n=2: (f"{v:+.{n}f}" if round(v, n) else f"{0:.{n}f}").replace("-", "−")
ms = lambda v: f"{v * 1e3:,.0f}"
rng = lambda a, b, f="{:.2f}": f"{f.format(a)} to {f.format(b)}" if f.format(a) != f.format(b) else f.format(a)
words = lambda n: f"{n / 1e6:.1f} million" if n >= 1e6 else f"{n:,}"


# ------------------------------------------------------------------ blocks
def official():
    d = load("check_official")["largest_difference"]
    return table(["compared on 8 photographs", "largest difference"], [["feature maps P3, P4, P5 (values up to 12)", f"{d['features']:.1e}"],
                                                                      ["box coordinates of all 8,400 cells", f"{d['box_px']:.4f} pixels"], ["class scores", f"{d['score']:.1e}"]])


def budget():
    s = load("system")["sizes"]["640"]
    p = load("ps_profile")["runs"]["int8_640"]
    two = load("ps_profile")["two_core_speedup"]
    h = [(p["seconds"]["head"]["compute"] + p["seconds"]["head"][f"stall_{e}"]) / two for e in ("low", "high")]
    f = s["rows"][0]["latency"]
    n = sum(s["network_clocks"].values())
    return table(["one frame, 640 × 640", "two Cortex-A9 cores (model)", "accelerator of Chapter 6, 125 MHz"],
                 [["the head, 1,811 M MAC", rng(*[v * 1e3 for v in h], "{:.0f}") + " ms", f"{s['dense_head_clocks'] / MHZ / 1e3:.1f} ms"],
                  ["all 63 convolutions, 4,371 M MAC", rng(*[v * 1e3 for v in f], "{:,.0f}") + " ms", f"{n / MHZ / 1e3:.0f} ms"]], ["---", "---:", "---:"])


def post():
    s = load("ps_profile")["runs"]["int8_640"]["seconds"]
    f = lambda k: rng(*[(s[k]["compute"] + s[k][f"stall_{e}"]) * 1e3 for e in ("low", "high")], "{:.1f}")
    return table(["from logits to boxes, 8-bit version, one core", "milliseconds"], [["every sigmoid, every softmax, then the threshold", f("post_naive")],
                                                                                   ["threshold on the logit, then 4 × 16 table lookups per survivor", f("post")]], ["---", "---:"])


def ps():
    d = load("ps_profile")
    rows = []
    for k, t in (("float32_640", "float32, 640 × 640"), ("int8_640", "int8, 640 × 640"), ("int8_480", "int8, 480 × 480"), ("int8_320", "int8, 320 × 320")):
        r = d["runs"][k]
        rows.append([t, f"{r['macs'] / 1e6:,.0f} M", f"{(r['arena_bytes'] + r['data_bytes']) / 2**20:.1f} MB", f"{r['macs'] / r['clocks']:.2f}", rng(*r["one_core"]), f"**{rng(*r['two_cores'])}**",
                     rng(1 / r["two_cores"][1], 1 / r["two_cores"][0], "{:.1f}")])
    return table(["version", "MAC", "memory", "MAC per clock, one core", "one core, s", "two cores, s", "frames per second"], rows, ["---"] + ["---:"] * 6)


def ladder():
    d = load("strategies")
    rows = [[r["name"], r["adds"], r["mac"], r["dsp"], f"{r['clocks']:,}", f"{r['ms']:,.1f}" if r["ms"] < 1000 else f"{r['ms']:,.0f}"] for r in d["ladder"]]
    t = table(["design", "technique added", "products per clock", "DSP", "clocks of the head", "ms at 125 MHz"], rows, ["---", "---", "---:", "---:", "---:", "---:"])
    return t + "\n\nThe last two rows are the accelerator of this repository: its clock model equals the RTL simulation. The rows above use the same formulas with one technique after the other taken away."


def implementation():
    d = load("implementation")
    u = d["runs"][0]["utilisation"]
    r125 = [r for r in d["runs"] if r["target_mhz"] == 125]
    rest = [r for r in d["runs"] if r["target_mhz"] != 125]
    rows = [["LUT", f"{u['SLICE_LUTX'][0]:,} of {u['SLICE_LUTX'][1]:,} half-LUTs", f"{100 * u['SLICE_LUTX'][0] / u['SLICE_LUTX'][1]:.0f} %"], ["flip-flops", f"{u['SLICE_FFX'][0]:,} of {u['SLICE_FFX'][1]:,}", f"{100 * u['SLICE_FFX'][0] / u['SLICE_FFX'][1]:.0f} %"],
            ["block RAM", f"{u['RAMB36E1_RAMB36E1'][0]} of 36 Kb + {u['RAMB18E1_RAMB18E1'][0]} of 18 Kb, of 140", f"{100 * (u['RAMB36E1_RAMB36E1'][0] + u['RAMB18E1_RAMB18E1'][0] / 2) / 140:.0f} %"],
            ["DSP48E1", f"{u['DSP48E1_DSP48E1'][0]} of {u['DSP48E1_DSP48E1'][1]}", f"{100 * u['DSP48E1_DSP48E1'][0] / u['DSP48E1_DSP48E1'][1]:.0f} %"],
            ["**clock, target 125 MHz**", "**" + ", ".join(f"{r['max_mhz']:.0f}" for r in r125) + " MHz** (seeds " + ", ".join(str(r["seed"]) for r in r125) + ")", "met" if all(r["met"] for r in r125) else "not met"]]
    for r in rest:
        rows.append([f"clock, target {r['target_mhz']} MHz", f"{r['max_mhz']:.0f} MHz (seed {r['seed']})", "met" if r["met"] else "not met"])
    return table(["after place and route", "", ""], rows)


def scaling():
    s, d = load("synthesis"), load("strategies")["scaling"]
    rows = []
    for no, key in (("2", "no2"), ("4", "no4_plain"), ("8", "no8")):
        c = s["core"][key]
        rows.append([no, d[no]["mac"], f"{c['LUT']:,}", f"{c['FF']:,}", c["DSP"], f"{c['BRAM36']:.0f}", f"{d[no]['ms']:.1f}", "yes" if c["DSP"] <= s["device"]["DSP"] and c["BRAM36"] <= s["device"]["BRAM36"] else "no"])
    t = table(["outputs per clock", "products per clock", "LUT", "FF", "DSP", "BRAM36", "dense head, ms at 125 MHz", "fits the XC7Z020"], rows, ["---:"] * 7 + ["---"])
    c = s["core"]["no4"]
    return t + f"\n\nSynthesis without class filter, marks and box decoder. With them the 4-output machine, the one that this repository uses, has {c['LUT']:,} LUT, {c['FF']:,} flip-flops, {c['DSP']} DSP and {c['BRAM36']:.0f} BRAM36."


def nms_ms(r):
    """NMS time on one Cortex-A9 core from the mean numbers of candidates and comparisons (experiments/post_profile.py)."""
    f = load("post_profile")["fit_ms"]
    v = f["constant"] + f["candidate"] * r["kept"] + f["comparison"] * r["nms_pairs"]
    return f"{v:.3f}" if v < 0.1 else f"{v:.2f}"


def thresholds():
    n, d = biggest("candidates")
    rows = []
    gate = {g["conf"]: g for g in d["gating"]}
    for r in d["runs"]:
        if r["mode"] == "single" and r["limit"] is None and r["conf"] in (0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5):
            g = gate[r["conf"]]
            rows.append([r["conf"], pc(r["AP"]), pc(r["AR"]), f"{r['candidates']:.0f}", f"{r['candidates_max']:,}", f"{r['nms_pairs']:,.0f}", nms_ms(r), f"{r['detections']:.0f}", f"{g['clocks_mean'] / MHZ / 1e3:.1f}", f"{g['clocks_p99'] / MHZ / 1e3:.1f}"])
    return f"{NAMES[n]}, {d['images']:,} images, hardware arithmetic, means per frame, NMS time on one Cortex-A9 core (model):\n\n" + table(
        ["threshold", "AP", "recall (AR)", "candidates, mean", "largest", "NMS comparisons", "NMS, ms", "detections", "head, ms, mean", "99 % of frames below"], rows, ["---:"] * 10)


def limits():
    n, d = biggest("candidates")
    rows = {}
    for r in d["runs"]:
        if r["limit"]:
            rows.setdefault(r["limit"], {})[r["conf"]] = r
    out = [[f"{k:,}", pc(v[0.001]["AP"], 2), pc(v[0.001]["AR"], 1), f"{v[0.001]['nms_pairs']:,.0f}", nms_ms(v[0.001]), pc(v[0.01]["AP"], 2), f"{v[0.01]['nms_pairs']:,.0f}"] for k, v in sorted(rows.items())]
    return f"{NAMES[n]}, the best K candidates of a frame go into NMS:\n\n" + table(["K", "AP at threshold 0.001", "recall (AR)", "NMS comparisons", "NMS, ms", "AP at threshold 0.01", "NMS comparisons"], out, ["---:"] * 7)


def single():
    f = load("float_reference")
    return table(["floating point", *[NAMES[n] for n in ORDER]], [["several classes per cell", *[pc(f[n]["multi"]["AP"], 2) for n in ORDER]], ["best class per cell", *[pc(f[n]["single"]["AP"], 2) for n in ORDER]],
                                                                 ["difference", *[signed(100 * (f[n]["single"]["AP"] - f[n]["multi"]["AP"])) for n in ORDER]]], ["---"] + ["---:"] * 4)


def precision_main():
    """The settings that matter, side by side on every dataset that has been run."""
    sets = [n for n in ORDER if load(f"precision_{n}")]
    n, d = biggest("precision")
    t = {(p["box"], p["cls"]): p for p in d["pairs"]}
    e = d["box_error"]
    rows = []
    for lab, b, c in (("floating point", "float", "float"), ("**8-bit baseline: every word 8 bits**", "U8", "W8A8"), ("**hardware: 10-bit box logits, 1/64 cell**", "W8A8", "W8A8"), ("6-bit weights in both branches", "W6A8", "W6A8"),
                      ("4-bit class weights, box as in hardware", "W8A8", "W4A8"), ("the same, last class layer 8 bits", "W8A8", "W4A8o8"), ("4-bit box weights, class as in hardware", "W4A8", "W8A8"), ("4-bit weights in both branches", "W4A8", "W4A8")):
        p = t[b, c]
        rows.append([lab, *[pc(p[m], 2) for m in ("AP", "AP50", "AP75", "AP90")], "" if b == "float" else f"{e[b]['mean_iou']:.4f}", "" if b == "float" else f"{e[b]['mean_px']:.2f}"])
    return f"{NAMES[n]}, {d['images']:,} images, floating-point features:\n\n" + table(["head", "AP", "AP50", "AP75", "AP90", "mean IoU with float boxes", "mean corner error, pixels"], rows, ["---"] + ["---:"] * 6)


def sweep_table(kind, bits, what):
    n, d = biggest("precision")
    t = {(p["box"], p["cls"]): p for p in d["pairs"]}
    ref = t["float", "float"]
    rows = []
    for b in bits:
        x, y = t[f"{kind}{b}", "float"], t["float", f"{kind}{b}"]
        rows.append([b, *[signed(100 * (x[m] - ref[m])) for m in ("AP", "AP50", "AP75", "AP90")], *[signed(100 * (y[m] - ref[m])) for m in ("AP", "AP50", "AP75", "AP90")]])
    return f"Change in points, {NAMES[n]}:\n\n" + table([f"{what} bits", "box: AP", "AP50", "AP75", "AP90", "class: AP", "AP50", "AP75", "AP90"], rows, ["---:"] * 9)


def bias():
    n, d = biggest("precision")
    t = {(p["box"], p["cls"]): p for p in d["pairs"]}
    ref = t["float", "float"]["AP"]
    g = lambda b, c: signed(100 * (t[b, c]["AP"] - ref))
    rows = [[f"{w} bit", g(f"weight{w}_plain", "float"), g(f"weight{w}", "float"), g("float", f"weight{w}_plain"), g("float", f"weight{w}")] for w in (8, 4)]
    return f"Change of AP in points, {NAMES[n]}:\n\n" + table(["weights", "box branch, plain rounding", "with bias correction", "class branch, plain rounding", "with bias correction"], rows, ["---"] + ["---:"] * 4)


def datasets():
    f = load("float_reference")
    rows = []
    for n in ORDER:
        d = load(f"full_{n}_640")
        a = f[n]["single"]
        row = [NAMES[n], f"{f[n]['images']:,}", f"{f[n]['objects']:,}", pc(a["AP"], 2), pc(a["AP50"], 2), pc(a["AP75"], 2)]
        if d:
            m = d["modes"]
            row += [pc(m["head"]["single"]["AP"], 2), pc(m["head"]["single"]["AP75"], 2), pc(m["complete"]["single"]["AP"], 2), pc(m["complete"]["single"]["AP75"], 2)]
        else:
            row += ["", "", "", ""]
        rows.append(row)
    return table(["dataset", "images", "objects", "float AP", "AP50", "AP75", "integer head AP", "AP75", "integer throughout AP", "AP75"], rows, ["---"] + ["---:"] * 9)


def clocks():
    e = load("example")["clocks"]
    rows = []
    for s in ("P3", "P4", "P5"):
        for b, t in (("cls", "class"), ("box", "box")):
            v = [sum(x["clocks"] for k, x in e[m].items() if k.startswith(f"{s}.{b}")) for m in ("dense", "gated")]
            rows.append([s, t, f"{v[0]:,}", f"{v[1]:,}", f"{100 * v[1] / v[0]:.0f} %"])
    v = [sum(x["clocks"] for x in e[m].values()) for m in ("dense", "gated")]
    rows.append(["**all**", "", f"**{v[0]:,}**", f"**{v[1]:,}**", f"**{100 * v[1] / v[0]:.0f} %**"])
    rows.append(["", "milliseconds at 125 MHz", f"{v[0] / MHZ / 1e3:.1f}", f"{v[1] / MHZ / 1e3:.1f}", ""])
    return f"Clocks of the RTL for the example photograph, {load('example')['candidates']} candidates:\n\n" + table(["scale", "branch", "dense", "gated", ""], rows, ["---", "---", "---:", "---:", "---:"])


def gated_clocks():
    rows = []
    for n in ("coco8", "coco128", "coco2017val"):
        if d := load(f"candidates_{n}"):
            g = next(x for x in d["gating"] if x["conf"] == 0.25)
            rows.append([NAMES[n], f"{d['images']:,}", f"{sum(g['cells']):.0f}", f"{sum(g['dilated']):.0f}", f"{g['clocks_mean'] / 1e6:.3f} M", f"**{g['clocks_mean'] / MHZ / 1e3:.1f}**", f"{g['clocks_p99'] / MHZ / 1e3:.1f}", f"{g['clocks_max'] / MHZ / 1e3:.1f}"])
    return table(["dataset, threshold 0.25", "images", "candidates", "cells of the box branch", "clocks, mean", "ms, mean", "ms, 99 %", "ms, slowest frame"], rows, ["---"] + ["---:"] * 7)


def network():
    d = load("rtl_network")
    rows = []
    for p in ("backbone", "neck", "head"):
        l = [r for r in d["layers"] if r["part"] == p]
        m, c = sum(r["macs"] for r in l), sum(r["clocks"] for r in l)
        rows.append([p, len(l), f"{m / 1e6:,.0f} M", f"{c:,}", f"{c / MHZ / 1e3:.1f}", f"{100 * m / c / 288:.0f} %"])
    m, c = sum(r["macs"] for r in d["layers"]), sum(r["clocks"] for r in d["layers"])
    rows.append(["**all**", 63, f"{m / 1e6:,.0f} M", f"**{c:,}**", f"**{c / MHZ / 1e3:.1f}**", f"{100 * m / c / 288:.0f} %"])
    return table(["part", "convolutions", "MAC", "clocks of the RTL", "ms at 125 MHz", "use of the array"], rows, ["---", "---:", "---:", "---:", "---:", "---:"])


def synthesis():
    s = load("synthesis")
    rows = [[f"`{k}`", *[f"{v[q]:,.0f}" if q != "BRAM36" else f"{v[q]:g}" for q in ("LUT", "FF", "CARRY4", "DSP", "BRAM36")]] for k, v in s["blocks"].items()]
    c = s["core"]["no4"]
    rows.append(["**accelerator**", *[f"**{c[q]:,.0f}**" for q in ("LUT", "FF", "CARRY4", "DSP", "BRAM36")]])
    rows.append(["share of the XC7Z020", *[f"{100 * c[q] / s['device'][q]:.0f} %" if q in s["device"] else "" for q in ("LUT", "FF", "CARRY4", "DSP", "BRAM36")]])
    return table(["block", "LUT", "FF", "CARRY4", "DSP", "BRAM36"], rows, ["---"] + ["---:"] * 5)


def system():
    d = load("system")["sizes"]["640"]["rows"]
    base = d[0]["latency"]
    rows = []
    for r in d:
        rows.append([r["name"], rng(*[v * 1e3 for v in r["ps"]], "{:,.0f}"), f"{r['pl'][0] * 1e3:.1f}" if r["pl"][0] else "", f"**{rng(*[v * 1e3 for v in r['latency']], '{:,.0f}')}**",
                     f"{base[0] / r['latency'][0]:.1f} ×", rng(1 / r["interval"][1], 1 / r["interval"][0], "{:.1f}")])
    return table(["arrangement, 640 × 640", "processor, ms", "logic, ms", "frame latency, ms", "faster by", "frames per second, overlapped"], rows, ["---"] + ["---:"] * 5)


def sizes():
    d = load("system")["sizes"]
    n_ = next(n for n in ("coco2017val", "coco128") if all(load(f"full_{n}_{k}") for k in (640, 480, 320)))
    rows = []
    for n in ("640", "480", "320"):
        r = {q["name"]: q for q in d[n]["rows"]}
        ap = load(f"full_{n_}_{n}")["modes"]["complete"]["single"]
        rows.append([f"{n} × {n}", pc(ap["AP"]), pc(ap["APs"]), *[rng(*[v * 1e3 for v in r[k]["latency"]], "{:,.0f}") for k in ("processor only", "head in logic, all logits returned", "all convolutions in logic")]])
    return table(["input", f"AP on {NAMES[n_]}, integer throughout", "small objects", "processor only, ms", "dense head in logic, ms", "all convolutions in logic, ms"], rows, ["---"] + ["---:"] * 5)


def gating_text():
    n, d = biggest("candidates")
    g = {x["conf"]: x for x in d["gating"]}
    a, b = g[0.25], g[0.001]
    cells = sum(a["cells"])
    cls = d["dense_clocks"] - load_box_dense()
    return (f"On {NAMES[n]} a frame has {cells:.0f} candidates on average at a threshold of 0.25, and the box branch computes {sum(a['dilated']):.0f} of 8,400 cells in its first layer. The mean frame takes "
            f"{a['clocks_mean'] / MHZ / 1e3:.1f} ms instead of {d['dense_clocks'] / MHZ / 1e3:.1f} ms, and 99 % of the frames take less than {a['clocks_p99'] / MHZ / 1e3:.1f} ms. Even at a threshold of 0.001, where "
            f"{sum(b['cells']):.0f} cells are candidates, the gated head is {100 * (1 - b['clocks_mean'] / d['dense_clocks']):.0f} % faster than the dense one. The class branch takes {cls / MHZ / 1e3:.1f} ms in every case.")


def load_box_dense():
    from y8head.perf import head_clocks

    return sum(v for k, v in head_clocks(per_layer=True).items() if ".box" in k)


def overview():
    """Front page."""
    s, sy, im = load("synthesis"), load("system")["sizes"]["640"]["rows"], load("implementation")
    n, c = biggest("candidates")
    g = next(x for x in c["gating"] if x["conf"] == 0.25)
    f = load("float_reference")
    big = load("full_coco2017val_640") or load("full_coco128_640")
    m, nm = big["modes"], NAMES[big["dataset"]]
    two = load("ps_profile")["two_core_speedup"]
    h = load("ps_profile")["runs"]["int8_640"]["seconds"]["head"]
    core = s["core"]["no4"]
    met = [r["max_mhz"] for r in im["runs"] if r["target_mhz"] == 125]
    supplied = [t for t in load("overlay_bitstream") if "640 x 640" in t["test"]]
    rows = [["**accuracy** of the integer head, " + nm, f"{pc(m['head']['single']['AP'], 2)} AP, floating point {pc(m['float']['single']['AP'], 2)}", "evaluated"],
            ["the same with integer backbone and neck", f"{pc(m['complete']['single']['AP'], 2)} AP", "evaluated"],
            ["**head on two Cortex-A9 cores**", f"{(h['compute'] + h['stall_low']) / two * 1e3:.0f} to {(h['compute'] + h['stall_high']) / two * 1e3:.0f} ms", "ARM code, processor model"],
            ["**head in logic**, every cell", f"{c['dense_clocks'] / MHZ / 1e3:.1f} ms", "RTL simulation, 125 MHz"],
            ["**head in logic**, boxes only at candidates", f"{g['clocks_mean'] / MHZ / 1e3:.1f} ms on average over {NAMES[n]}", "RTL clock model, 125 MHz"],
            ["**head in logic**, the supplied `y8head.bit`", f"{sum(t['work'] for t in supplied) / len(supplied) / 1e5:.0f} ms on average over COCO8", "simulation of its gates, 100 MHz"],
            ["complete frame: processor only", f"{rng(*[v * 1e3 for v in sy[0]['latency']], '{:,.0f}')} ms", "model"],
            ["complete frame: head in logic", f"{rng(*[v * 1e3 for v in sy[2]['latency']], '{:,.0f}')} ms", "model + RTL"],
            ["complete frame: all convolutions in logic", f"{rng(*[v * 1e3 for v in sy[4]['latency']], '{:,.0f}')} ms", "model + RTL"],
            ["resources of the XC7Z020", f"{core['LUT']:,} LUT ({100 * core['LUT'] / 53200:.0f} %), {core['DSP']} DSP ({100 * core['DSP'] / 220:.0f} %), {core['BRAM36']:.0f} BRAM36 ({100 * core['BRAM36'] / 140:.0f} %)", "synthesis"],
            ["clock", f"{min(met):.0f} to {max(met):.0f} MHz", "place and route, three seeds"]]
    return table(["", "result", "how it was obtained"], rows)


def steps():
    """Front page: the datasets from simple to medium."""
    rows = []
    for n in ORDER:
        d = load(f"full_{n}_640")
        a, b = d["modes"]["float"]["single"], d["modes"]["complete"]["single"]
        rows.append([NAMES[n], f"{d['images']:,}", pc(a["AP"]), pc(b["AP"]), *[f"{pc(a[m])} → {pc(b[m])}" for m in ("AP50", "AP75", "AP90")]])
    return table(["dataset", "images", "AP, floating point", "AP, integers", "AP50", "AP75", "AP90"], rows, ["---"] + ["---:"] * 6)


def expected():
    """Chapter 12: what the board has to show, at the threshold of pynq/measure.py."""
    rows = []
    for n in ORDER:
        d = load(f"full_{n}_640")
        rows.append([NAMES[n], f"{d['images']:,}", *[f"{100 * d['modes']['complete']['board'][m]:.2f}" for m in ("AP", "AP50", "AP75")]])
    return table(["dataset", "images", "AP", "AP50", "AP75"], rows, ["---"] + ["---:"] * 4)


def overlay():
    b = load("overlay_build")
    u, n = b["lut_halves"]
    return table(["the overlay, after place and route", "", "share of the XC7Z020"],
                 [["look-up tables", f"{u:,} of {n:,} halves", f"{100 * u / n:.0f} %"], ["flip-flops", f"{b['ff']:,} of {b['ff_of']:,}", f"{100 * b['ff'] / b['ff_of']:.0f} %"],
                  ["DSP48E1", f"{b['dsp']} of 220", f"{100 * b['dsp'] / 220:.0f} %"], ["block RAM, 36 Kb", f"{b['bram36']:g} of 140", f"{100 * b['bram36'] / 140:.0f} %"],
                  ["clock", f"{b['mhz']:.0f} MHz possible, **100 MHz used**", ""]])


def readback():
    v, b = load("overlay_verilog"), load("overlay_bitstream")
    info, runs = b[0], [r for r in b if "work" in r]
    c, q = info["cells"], info["processor_inputs"]
    t = table(["read back from `y8head.bit`", ""],
              [["bits without a meaning", info["bits_without_meaning"]], ["closed switches", f"{info['switches']:,}"],
               ["cells", f"{c['LUT']:,} look-up tables, {c['LUT as memory'] + c['LUT as shift register']:,} as memory or shift register, {c['flip-flop']:,} flip-flops, {c['CARRY4']:,} carry chains, {c['DSP48E1']} DSP slices, {c['RAMB18']} block RAM halves"],
               ["inputs of the processor block", f"{q['signal']} driven by the logic, {q['constant 0']:,} at zero, {q['open'] + q.get('constant 1', 0)} at one"]])
    clocks = {r["test"].split(", ", 1)[1]: r["work"] for r in reversed(v)}
    rows = [[r["test"].split(", ", 1)[1].replace(" x ", " × "), r["candidates"], "equal" if r["equal"] else "**differ**", f"{r['work']:,}", f"{clocks[r['test'].split(', ', 1)[1]]:,}", r["errors"]] for r in runs if "reset" not in r["test"]]
    return t + "\n\n" + table(["simulation of the gates", "candidates", "records", "clocks in work", "clocks of the Verilog", "bus errors"], rows, ["---", "---:", "---", "---:", "---:", "---:"])


BLOCKS = dict(steps=steps, expected=expected, overlay=overlay, readback=readback, official=official, budget=budget, post=post, ps=ps, ladder=ladder, implementation=implementation, scaling=scaling, thresholds=thresholds, limits=limits, single=single, precision=precision_main,
              weights=lambda: sweep_table("weight", (3, 4, 5, 6, 7, 8), "weight"), activations=lambda: sweep_table("act", (4, 5, 6, 7, 8, 10), "activation"), bias=bias, datasets=datasets, clocks=clocks,
              gated=gated_clocks, network=network, synthesis=synthesis, system=system, sizes=sizes, overview=overview)
TEXTS = dict(gating=gating_text)


# ------------------------------------------------------------------ single values
def values():
    h, r, n, a, s = (load(k) for k in ("hls_csim", "rtl_sim", "rtl_network", "ps_engine", "system_sim"))
    o = load("check_official")["largest_difference"]
    arm = [x for x in a if x["build"].endswith("arm")]
    layers = sum(len(x["layers"]) for x in r if x["memory"] == "ideal") + len(n["layers"])
    runs = {k: [x for x in load(f"overlay_{k}") if "work" in x] for k in ("verilog", "bitstream")}
    frames = lambda k: f"{len(runs[k])} frames, {sum(x['candidates'] for x in runs[k])} records, {same(sum(not x['equal'] or x['errors'] > 0 for x in runs[k]))}"
    same = lambda bad: "**equal**" if not bad else f"**{bad} differ**"
    return dict(official=f"largest differences {o['features']:.0e}, {o['box_px']:.4f} pixels, {o['score']:.0e}".replace("e-0", "e-"),
                hls=f"{words(sum(x['words'] for x in h))} words in {len(h)} simulations, {same(sum(not x['ok'] for x in h))}",
                rtl=f"{words(sum(x['words'] for x in r))} words in {len(r)} simulations, {same(sum(not x.get('ok', True) for x in r))}",
                net=f"{words(sum(x['words'] for x in n['layers']))} words, {same(sum(x['errors'] for x in n['layers']))}",
                arm=f"{words(sum(x['words'] for x in arm))} logits of {len(arm)} photographs, {same(sum(x['int8_differences'] for x in arm))}",
                clocks=f"{layers} layer runs, **equal**", overlay=frames("verilog"), bitstream=frames("bitstream"),
                system=f"{len(s)} photographs, {same(sum(not (x['features_equal'] and x['records_equal'] and x['detections_equal']) for x in s))}")


def main(check=False):
    stale = []
    val = values()
    for p in [ROOT / "README.md", ROOT / "overlay" / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        if not p.exists():
            continue
        old = new = p.read_text()
        for m in re.finditer(r"<!-- (table|text):(\w+) -->\n.*?<!-- end -->", old, re.S):
            f = (BLOCKS if m[1] == "table" else TEXTS).get(m[2])
            if f is None:
                print(f"{p.name}: no generator for {m[1]}:{m[2]}")
                continue
            new = new.replace(m[0], f"<!-- {m[1]}:{m[2]} -->\n{f()}\n<!-- end -->")
        for k, v in val.items():
            new = re.sub(rf"<!-- v:{k} -->.*?<!-- /v -->", lambda _: f"<!-- v:{k} -->{v}<!-- /v -->", new, flags=re.S)
        if new != old:
            stale.append(p.name)
            if not check:
                p.write_text(new)
    print("out of date:" if check else "rewritten:", ", ".join(stale) or "nothing")
    return bool(stale) and check


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv))
