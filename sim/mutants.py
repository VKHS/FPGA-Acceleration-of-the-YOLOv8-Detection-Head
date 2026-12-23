"""Do the tests notice a mistake? One deliberate fault at a time is put into the Verilog, and the tests have to find it.

    python sim/mutants.py                 # all faults, half an hour; writes results/mutants.json
    python sim/mutants.py --only marks    # faults whose file or description contains a word

Every fault is one small edit of the kind that people make: a sign, a comparison, a step too early or too late, a forgotten
case. The sources are copied, changed and compiled, then three tests run in the order of their cost:

    smoke     the nine steps of pynq/smoke.py --hardware: seconds, no weights
    random    100 random layers in random views, a random head, resets at random moments, a full candidate list, and the
              arithmetic units alone: half a minute, no download
    network   all 63 convolutions of YOLOv8n on a photograph, 320 x 320

The first test that fails has found the fault. A fault that survives all three is a hole in the tests. The unchanged Verilog
goes first, along the same way, and has to pass everything; otherwise no fault would mean anything.
"""
import argparse
import contextlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from board import Board, compile_overlay
from random_head import RandomHead
from vectors import ROOT, data, np

sys.path.insert(0, str(ROOT / "pynq"))
import random_layers
import smoke
import test_units
from test_overlay import resets

# file, what is wrong, the text of the Verilog, what stands there instead
FAULTS = [
    ("y8_dsp_pair", "activations above 127 count as negative", "b1_a <= {10'b0, xa};", "b1_a <= {{10{xa[7]}}, xa};"),
    ("y8_dsp_pair", "the second slice takes its operand a clock early", "m_b  <= ad_b * b2_b;", "m_b  <= ad_b * b1_b;"),
    ("y8_mac_array", "the borrow between packed products is forgotten", "assign borrow[k*4+i]        = p[16];", "assign borrow[k*4+i]        = 1'b0;"),
    ("y8_mac_array", "a sign is not extended in the adder tree", "add1 = {x[W-1], x} + {y[W-1], y};", "add1 = {1'b0, x} + {y[W-1], y};"),
    ("y8_requant", "rounding by a quarter instead of a half", "one << (5'd15 + s1)", "one << (5'd14 + s1)"),
    ("y8_requant", "no saturation in front of the table", "{v2[31], {10{~v2[31]}}}", "v2[10:0]"),
    ("y8_requant", "10-bit logits saturate one step too low", "{{2{v2[31]}}, {9{~v2[31]}}}", "{{2{v2[31]}}, {8{~v2[31]}}, v2[31]}"),
    ("y8_requant", "table read one entry too far for odd indices", "2'd1: y <= {2'b0, q[15:8]};", "2'd1: y <= {2'b0, q[23:16]};"),
    ("y8_linebuf", "the border is zero instead of the zero point", "x[k*64 +: 64] <= {8{zx}};", "x[k*64 +: 64] <= 64'b0;"),
    ("y8_linebuf", "the window is one row too low", "cr2 + r[1:0] - 2'd1", "cr2 + r[1:0]"),
    ("y8_linebuf", "1 x 1 layers read their input as a window", "rs[r] <= k12 ? r[1:0] : cr2", "rs[r] <= cr2"),
    ("y8_weights", "odd channels get their weights a clock early", "b % 2 ? r3 : r2", "r2"),
    ("y8_weights", "the last beat of a weight address is dropped", "en[j] <= beat && beat_no == j;", "en[j] <= beat && beat_no == j && j != 9 * NO - 1;"),
    ("y8_head_core", "accumulators are not cleared between pixels", "v_first[12] ? s_in : acc + s_in", "acc + s_in"),
    ("y8_head_core", "a window starts before its last pixel has come", "-$signed({5'b0, W}) - 15'sd2", "-$signed({5'b0, W}) - 15'sd1"),
    ("y8_head_core", "a new pixel overwrites one that is still needed", "{4'b0, W, 1'b0} + W - 1'b1", "{4'b0, W, 1'b0} + W + W"),
    ("y8_head_core", "stride 2 skips columns but no rows", "(cx[0] | cy[0])", "cx[0]"),
    ("y8_head_core", "the right border is not recognised", "{3{p_eol, 1'b0, x0}}", "{3{1'b0, 1'b0, x0}}"),
    ("y8_head_core", "no room is kept for results that are on their way", "credit <= level < 36", "credit <= level < 62"),
    ("y8_head_core", "wide 1 x 1 layers stop a step too early", "CI <= 45 ? 4 :", "CI <= 46 ? 4 :"),
    ("y8_head_core", "half a word is lost if the output groups are odd in number", "(fill == 8 / NO - 1 || y_last)", "(fill == 8 / NO - 1)"),
    ("y8_head_core", "a compact map is unpacked with the wrong marks", ".q_plane(!k1)", ".q_plane(k1)"),
    ("y8_head_core", "the marks are read one row late", "cy[6:0] + 7'd1", "cy[6:0]"),
    ("y8_head_core", "the next layer does not wait for the marks", "MARK: if (!mark_go && !marks_busy)", "MARK: if (!mark_go)"),
    ("y8_head_core", "the pause at the end of a layer is too short", "if (&wait_cnt) st <= TAIL;", "if (&wait_cnt[3:0]) st <= TAIL;"),
    ("y8_class_filter", "a score equal to the threshold passes", "best > thr", "best >= thr"),
    ("y8_class_filter", "of two equal classes the later one wins", "m01 <= v1 > v0 ? v1 : v0;  a01 <= v1 > v0;", "m01 <= v1 > v0 ? v1 : v0;  a01 <= v1 >= v0;"),
    ("y8_class_filter", "a full candidate list is not reported", "if (count[10]) overflow <= 1;", "if (count[10]) overflow <= 0;"),
    ("y8_class_filter", "a full candidate list is written over from the start", "if (pass && !count[10]) mem", "if (pass) mem"),
    ("y8_marks", "the marks of the scale before stay", "mm[a] <= st == CLEAR ? 80'b0 : mma | bitc;", "mm[a] <= st == CLEAR ? mma : mma | bitc;"),
    ("y8_marks", "the row above a candidate is not marked", "row  <= fy - 7'd1;", "row  <= fy;"),
    ("y8_marks", "the left neighbour of a candidate is not marked", "| ((80'b1 << fx) >> 1)", ""),
    ("y8_marks", "the row below a candidate is not marked", "row <= cy + 7'd1; st <= SET2;", "row <= cy; st <= SET2;"),
    ("y8_box_decoder", "far logits wrap around in the exponential table", "|q[10:8] ? 8'd255 : q[7:0]", "q[7:0]"),
    ("y8_box_decoder", "the quotient is cut off instead of rounded", "{N, 7'b0} + D;", "{N, 7'b0};"),
    ("y8_box_decoder", "distances start at the edge of a cell, not at its centre", "{3'b0, cx, 1'b1, 5'b0}", "{3'b0, cx, 1'b0, 5'b0}"),
    ("y8_box_decoder", "the lower edge ignores the scale", "{bp <<< scale, x2, y1, x1}", "{bp, x2, y1, x1}"),
    ("y8_dma", "reads ignore the gaps", "left0 == n0 ? skip_0 : 12'd0", "left0 == n0 ? 12'd0 : 12'd0"),
    ("y8_dma", "writes ignore the gaps", "left1 == n1 ? skip_1 : 12'd0", "left1 == n1 ? 12'd0 : 12'd0"),
    ("y8_dma", "a run is one word too long after the first", "left0 <= turn0 ? run_0 : left0 - n0;", "left0 <= turn0 ? run_0 + 1'b1 : left0 - n0;"),
    ("y8_dma", "bursts run across the pages of the memory", "n0 <= least(lim0, to_edge0);", "n0 <= lim0;"),
    ("y8_dma", "requests without room for the answer", "else if (room >= 16) begin", "else if (room >= 1) begin"),
    ("y8_dma", "a result that is too long is not reported", "if (!much && free[3:0] < n1) err1[0] <= 1;", "if (1'b0) err1[0] <= 1;"),
    ("y8_dma", "the end of a packet is taken one word early", "if (push1 && s_tlast) ended <= 1;", "if (s_tvalid && s_tlast) ended <= 1;"),
    ("y8_dma", "WLAST comes one word early", "wlast  <= left == 1;", "wlast  <= left == 2;"),
    ("y8_dma", "a reset does not wait for words that are under way", " || flying != 0", ""),
    ("y8_dma", "a reset lasts a single clock", "clear <= quiet[5] && quiet[4:3] != 2'b11;", "clear <= quiet == 6'd33;"),
    ("y8_regs", "read data are taken a clock too early", "1: step <= 2;", "1: step <= 3;"),
    ("y8_pl", "a reset leaves words in the register slices", "d_rst <= rst || core_rst;", "d_rst <= rst;"),
    ("y8_pl", "a register slice loses a word when it is stopped", "if (!full) spare <= d;", "spare <= d;"),
]


def faulty_sources(change, folder):
    """Copies both source folders and changes one file: (its name, the old text, the new text). None changes nothing."""
    rtl, overlay = Path(folder) / "rtl", Path(folder) / "overlay"
    shutil.copytree(ROOT / "rtl", rtl, ignore=shutil.ignore_patterns("alt"))
    shutil.copytree(ROOT / "overlay" / "rtl", overlay)
    if change:
        name, before, after = change
        path = next(p for p in (rtl / f"{name}.v", overlay / f"{name}.v") if p.exists())
        text = path.read_text()
        assert text.count(before) == 1, f"{name}: '{before}' occurs {text.count(before)} times"
        path.write_text(text.replace(before, after))
    return [*sorted(rtl.glob("*.v")), *sorted(overlay.glob("*.v"))], rtl


def smoke_test(exe):
    r = smoke.run(smoke.Session(Board(exe=exe), hardware=True), show=lambda line: None)
    return None if all(ok for _, ok, _, _ in r) else f"{r[-1][0]}: {r[-1][2]}"


def random_test(exe, rtl, folder, head):
    bad, _ = random_layers.run(100, seed=5, exe=exe)
    if bad:
        return f"{len(bad)} of 100 random layers, first {bad[0]}"
    board = Board(exe=exe, latency=60, duty=0.8, poll=17, seed=5)
    accelerator, equal = head.check(board)
    if not equal or board.counters()["errors"]:
        return "random head"
    try:
        resets(board, accelerator, 10, 3)
    except (AssertionError, RuntimeError, TimeoutError) as problem:
        return f"resets at random moments: {problem}"
    if not head.check_full_list(board) or board.counters()["errors"]:
        return "a full candidate list"
    for unit in test_units.UNITS:
        if not test_units.run(unit, rtl=rtl, folder=folder)[0]:
            return f"{test_units.UNITS[unit][1]} alone"
    return None


def network_test(exe, frame, records):
    from y8pynq import Detector

    det = Detector(Board(exe=exe), logic="all", size=320)
    det.head.load(frame)
    return None if np.array_equal(det.head.run(), records) else "photograph"


@contextlib.contextmanager
def quiet():
    """The simulator prints every breach of the bus protocol. With a fault in the bus these are many."""
    keep, nothing = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(nothing, 2)
    try:
        yield
    finally:
        os.dup2(keep, 2)
        os.close(keep), os.close(nothing)


def examine(change, head, photograph):
    """Compile one version of the Verilog and let the tests at it. Returns the first test that fails, and what it says."""
    with tempfile.TemporaryDirectory() as folder:
        sources, rtl = faulty_sources(change, folder)
        exe = compile_overlay(sources, "mutant", force=True)
        tests = dict(smoke=lambda: smoke_test(exe), random=lambda: random_test(exe, rtl, folder, head))
        if photograph:
            tests["network"] = lambda: network_test(exe, *photograph)
        for level, test in tests.items():
            try:
                with quiet():
                    how = test()
            except Exception as problem:                             # a hang or a refused transfer is a finding, too
                how = f"{type(problem).__name__}: {problem}"
            if how:
                return level, str(how)
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--no-network", action="store_true", help="without the third test, which needs the weights")
    a = ap.parse_args()
    chosen = [f for f in FAULTS if not a.only or a.only in " ".join(f[:2])]
    rows = []
    with tempfile.TemporaryDirectory() as shared:
        head, photograph = RandomHead(Path(shared) / "program.npz"), None
        if not a.no_network:
            from y8pynq import Detector

            frame = data.read_image(data.load("coco8", ROOT / "data").images[0], 320)[0]
            good = Detector(Board(), logic="all", size=320)
            good.head.load(frame)
            photograph = frame, good.head.run().copy()
        found, how = examine(None, head, photograph)
        if found:
            sys.exit(f"The Verilog without a fault does not pass the {found} test: {how}")
        print("no fault: every test passes", flush=True)
        for name, what, before, after in chosen:
            t = time.time()
            found, how = examine((name, before, after), head, photograph)
            rows.append(dict(file=name, fault=what, found=found, how=how and how[:200], seconds=round(time.time() - t, 1)))
            print(f"{name:16s} {what:55s} {found or 'NOT FOUND':10s} {(how or '')[:90]}", flush=True)
    if not a.only:
        (ROOT / "results" / "mutants.json").write_text(json.dumps(rows, indent=1) + "\n")
    count = {k: sum(r["found"] == k for r in rows) for k in ("smoke", "random", "network", None)}
    print(f"{len(rows)} fault{'s' * (len(rows) != 1)}: {count['smoke']} found by the smoke test, {count['random']} by the random tests, {count['network']} by the network, {count[None]} not found")
    return count[None]


if __name__ == "__main__":
    sys.exit(main())
