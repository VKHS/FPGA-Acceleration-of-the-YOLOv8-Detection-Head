"""What is left for the processor behind the accelerator: the time of NMS on the candidate records, on the Cortex-A9.

A sample of COCO val2017 goes through the integer detector. For every confidence threshold and every candidate limit its
records are written in the accelerator's format, the ARM program reads them in QEMU, and the model of ps_profile.py gives
the time of one call (five calls minus one, divided by four, so that start-up, reading and printing cancel).
A fit, time = a + b * candidates + c * comparisons, then carries the result to the means of all 5,000 images.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for d in (".", "sim", "experiments", "ps/profile"):
    sys.path.insert(0, str(ROOT / d))

import numpy as np
from a9model import analyse, read_disassembly
from ps_profile import B, seconds
from test_ps import ARM
from vectors import BOX_BITS, CLS_BITS, DECODE, branches

from y8head import core, data
from y8head.fullnet import IntNetwork, load_stats
from y8head.program import golden_head, parse_records, record_words

THRESHOLDS = (0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5)
LIMITS = (10, 25, 50, 100, 200, 300, 500, 1000)


def main(n=40):
    exe, rec, out, dis = (B / f for f in ("y8ps_post", "records.bin", "post.txt", "post_dis.txt"))
    subprocess.run([*ARM, "-std=c++17", "-pthread", str(ROOT / "ps" / "engine.cpp"), str(ROOT / "ps" / "main.cpp"), "-o", str(exe)], check=True)
    dis.write_text(subprocess.run(["arm-linux-gnueabihf-objdump", "-d", "--no-show-raw-insn", str(exe)], check=True, capture_output=True, text=True).stdout)
    code, blocks = read_disassembly(dis), {}

    def once(repeat):
        subprocess.run([os.environ["QEMU_ARM"], "-cpu", "cortex-a9", "-plugin", f"{B}/libtbcount.so,out={out},cache=1", str(exe), "--records", str(rec), "--repeat", str(repeat)],
                       check=True, capture_output=True)
        return seconds(analyse(out, *code, cache=blocks))

    def milliseconds(records):
        rec.write_bytes(record_words(records).tobytes())
        t = 1e3 * (once(5) - once(1)) / 4
        return t[0] + t[1], t[0] + t[2]

    net = IntNetwork(*load_stats(ROOT / "results" / "calibration_full.npz"), ROOT / "data" / "yolov8n.pt")
    box, cls = branches(BOX_BITS, CLS_BITS)
    ds = data.load("coco2017val", ROOT / "data")
    rows = {}
    for p in ds.images[::len(ds.images) // n][:n]:
        r = golden_head(net.run(data.read_image(p)[0]), box, cls, DECODE, min(THRESHOLDS))[1]
        order = np.argsort(-r[:, 4], kind="stable")
        score = 1 / (1 + np.exp(-r[:, 4] * 2.0**-cls.frac))
        known = {}
        for key, q in [(("conf", c), r[score > c]) for c in THRESHOLDS] + [(("limit", k), r[np.sort(order[:k])]) for k in LIMITS]:
            if len(q) not in known:
                pairs = core.nms(*parse_records(record_words(q), DECODE.frac, cls.frac), 0.7, 300)[1] if len(q) else 0
                known[len(q)] = (len(q), pairs, *(milliseconds(q) if len(q) else (0.0, 0.0)))
            rows.setdefault(key, []).append(known[len(q)])
        print(f"{p.name}  {len(r):4d} records  {known[len(r)][2]:.2f} to {known[len(r)][3]:.2f} ms", flush=True)
    point = np.array(sorted({(q[0], q[1], (q[2] + q[3]) / 2) for t in rows.values() for q in t if q[0]}))
    a = np.column_stack([np.ones(len(point)), point[:, :2]])
    weight = 1 / (point[:, 2] + 0.005)                      # relative error, 5 microseconds count as nothing
    fit = np.linalg.lstsq(a * weight[:, None], point[:, 2] * weight, rcond=None)[0]
    err = a @ fit - point[:, 2]
    print("ms =", fit, "relative error, median and 95 %:", np.percentile(abs(err) / (point[:, 2] + 0.005), [50, 95]).round(3), "largest", abs(err).max().round(3), "ms")
    res = dict(dataset="coco2017val", images=n, fit_ms=dict(zip(("constant", "candidate", "comparison"), map(float, fit))), points=[[int(q[0]), int(q[1]), round(float(q[2]), 5)] for q in point],
               runs=[dict({k: v}, candidates=float(np.mean([q[0] for q in t])), pairs=float(np.mean([q[1] for q in t])), ms=[float(np.mean([q[i] for q in t])) for i in (2, 3)],
                          ms_max=[float(max(q[i] for q in t)) for i in (2, 3)]) for (k, v), t in rows.items()])
    for r in res["runs"]:
        print(r)
    (ROOT / "results" / "post_profile.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
