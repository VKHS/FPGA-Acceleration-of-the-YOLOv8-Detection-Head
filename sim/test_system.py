"""The whole PYNQ-Z2 system without the board: the ARM binary in QEMU, the board driver, and the RTL behind its DMA calls.

    pixels -> backbone and neck: ARM code, instruction by instruction in QEMU
           -> pynq/y8pynq.py drives the 18 layers: every DMA transfer goes into the Verilator model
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
from test_ps import BUILD as PS, build
from test_rtl import compile_core
from vectors import BOX_BITS, CLS_BITS, DECODE, ROOT, branches, data, golden_head, np, record_words

sys.path.insert(0, str(ROOT / "pynq"))
from export_program import export
from y8pynq import HeadAccelerator

from y8head import core
from y8head.fullnet import IntNetwork, load_stats
from y8head.program import parse_records


class Memory:
    """Physically contiguous buffers as pynq.allocate gives them, at made-up addresses."""

    class Buffer(np.ndarray):
        def flush(self): pass

        def invalidate(self): pass

    def __init__(self):
        self.next, self.bufs = 0x10000000, []

    def allocate(self, shape, dtype):
        b = np.zeros(shape, dtype).view(self.Buffer)
        b.physical_address = self.next
        self.bufs.append(b)
        self.next += (b.nbytes + 4095) // 4096 * 4096
        return b

    def words(self, address, nbytes):
        for b in self.bufs:
            at = address - b.physical_address
            if 0 <= at and at + nbytes <= b.nbytes:
                return b[at // 8:(at + nbytes) // 8]
        raise ValueError(f"no buffer holds {nbytes} bytes at {address:#x}")


class SimulatedDMA:
    """The registers of the AXI DMA that the driver uses, with the RTL simulation on the stream side."""

    def __init__(self, exe, memory):
        self.p = subprocess.Popen([str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT / "rtl")
        self.memory, self.reg, self.armed = memory, {}, None

    def _send(self, *words):
        self.p.stdin.write(np.array(words, np.uint64).tobytes())

    def _read(self, n):
        self.p.stdin.flush()
        return np.frombuffer(self.p.stdout.read(8 * n), np.uint64)

    def write(self, offset, value):
        self.reg[offset] = value
        if offset == 0x28:                                  # MM2S length: memory to stream
            assert self.reg.get(0x00) == 1
            w = self.memory.words(self.reg[0x18], value)
            self._send(1, len(w))
            self.p.stdin.write(np.ascontiguousarray(w).tobytes())
            self.reg[0x04] = 2
        elif offset == 0x58:                                # S2MM length: receiver armed
            assert self.reg.get(0x30) == 1
            self.armed = self.memory.words(self.reg[0x48], value)
            self.reg[0x34] = 0

    def read(self, offset):
        if offset == 0x34 and self.armed is not None:       # status of the receiver: run until TLAST
            self._send(2)
            n = int(self._read(1)[0])
            self.armed[:n] = self._read(n)
            self.armed, self.reg[0x58], self.reg[0x34] = None, 8 * n, 2
        return self.reg.get(offset, 0)

    def clocks(self):
        self._send(3)
        return int(self._read(1)[0])


def arm(*args):
    qemu = os.environ.get("QEMU_ARM") or shutil.which("qemu-arm") or "qemu-arm"
    return subprocess.run([qemu, "-cpu", "cortex-a9", str(PS / "y8ps_arm"), *map(str, args)], check=True, capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="coco8")
    ap.add_argument("--images", type=int, default=8)
    a = ap.parse_args()
    build()
    exe = compile_core(bench="tb_dma")
    program = ROOT / "build" / "head_program_test.npz"
    export(program)
    memory = Memory()
    dma = SimulatedDMA(exe, memory)
    head = HeadAccelerator(program, dma, memory.allocate)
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
        t = dma.clocks()
        words = head.run()
        t = dma.clocks() - t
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
                         candidates=len(rec), detections=len(ref), clocks=t, layers=len(head.trace), transfers=3 * len(head.trace)))
        print(f"{p.name:20s} features {'equal' if same_f else 'DIFFER'}  {len(rec):3d} records {'equal' if same_r else 'DIFFER'}  {len(ref):2d} detections {'equal' if same_d else 'DIFFER'}  {t} clocks", flush=True)
    dma.p.stdin.close()
    (ROOT / "results" / "system_sim.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"{len(rows)} frames, {bad} failures")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
