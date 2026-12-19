"""The whole PYNQ-Z2 system without the board: the ARM binary in QEMU, the board driver, and the overlay in Verilator.

    pixels -> backbone and neck: ARM code, instruction by instruction in QEMU
           -> pynq/y8pynq.py drives the 18 layers: registers, DMA, bus and accelerator of the overlay (sim/board.py)
           -> candidate records -> NMS: ARM code in QEMU

Each stage is compared with the integer reference network: feature maps, records and detections must be equal.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from board import Board
from test_ps import BUILD as PS, build
from vectors import BOX_BITS, CLS_BITS, DECODE, ROOT, branches, data, golden_head, np, record_words

sys.path.insert(0, str(ROOT / "pynq"))
from export_program import export
from y8pynq import HeadAccelerator

from y8head import core
from y8head.fullnet import IntNetwork, load_stats
from y8head.program import parse_records


def arm(*args):
    qemu = os.environ.get("QEMU_ARM") or shutil.which("qemu-arm") or "qemu-arm"
    return subprocess.run([qemu, "-cpu", "cortex-a9", str(PS / "y8ps_arm"), *map(str, args)], check=True, capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="coco8")
    ap.add_argument("--images", type=int, default=8)
    a = ap.parse_args()
    build()
    program = ROOT / "build" / "head_program_test.npz"
    export(program)
    board = Board()
    head = HeadAccelerator(board, program)
    net = IntNetwork(*load_stats(ROOT / "results" / "calibration_full.npz"), ROOT / "data" / "yolov8n.pt")
    box, cls = branches(BOX_BITS, CLS_BITS)
    ds = data.load(a.dataset, ROOT / "data", a.images)
    raw, feat, recs = (ROOT / "build" / n for n in ("system.rgb", "system.features", "system.records"))
    rows, bad = [], 0
    for p in ds.images:
        im = data.read_image(p)[0]
        raw.write_bytes(np.ascontiguousarray(im).tobytes())
        arm(PS / "yolov8n_int8.bin", raw, "--last-part", 1, "--features", feat, "--skip-post")
        f = np.fromfile(feat, np.uint8)
        want = net.run(im)
        same_f = np.array_equal(f, np.concatenate([w.reshape(-1) for w in want]))
        at = 0
        for b in head.features:
            b[:] = np.frombuffer(f[at:at + b.nbytes].tobytes(), np.uint64)
            at += b.nbytes
        t = board.counters()["clocks"]
        words = head.run()
        t = board.counters()["clocks"] - t
        _, rec = golden_head(want, box, cls, DECODE, 0.25)
        same_r = np.array_equal(words.reshape(-1), record_words(rec))
        words.tofile(recs)
        out = [[float(v) for v in l.split()] for l in arm("--records", recs).splitlines()[1:]]
        b, s, c = parse_records(record_words(rec), DECODE.frac, cls.frac)
        keep, _ = core.nms(b, s, c, 0.7, 300)
        ref = np.column_stack([c[keep], 1 / (1 + np.exp(-s[keep])), b[keep]]) if len(keep) else np.zeros((0, 6))
        out = np.array(out).reshape(-1, 6)
        same_d = len(out) == len(ref) and (len(ref) == 0 or np.abs(out - ref).max() < 0.006)
        ok = same_f and same_r and same_d
        bad += not ok
        rows.append(dict(image=p.name, features_equal=bool(same_f), records_equal=bool(same_r), detections_equal=bool(same_d), feature_bytes=len(f),
                         candidates=len(rec), detections=len(ref), clocks=t, clocks_in_work=head.clocks, layers=len(head.trace), transfers=3 * len(head.trace)))
        print(f"{p.name:20s} features {'equal' if same_f else 'DIFFER'}  {len(rec):3d} records {'equal' if same_r else 'DIFFER'}  {len(ref):2d} detections {'equal' if same_d else 'DIFFER'}  {t} clocks", flush=True)
    bad += board.close() != 0                                # violations of the bus protocol
    (ROOT / "results" / "system_sim.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"{len(rows)} frames, {bad} failures")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
