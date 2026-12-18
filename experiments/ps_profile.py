"""Where the time goes when YOLOv8n runs on the Cortex-A9 alone.

The ARM program runs in QEMU with the plugin of ps/profile, which counts every executed block and simulates the two data
caches of the Zynq-7000. ps/profile/a9model.py turns the counts into clocks; misses are charged with latencies measured
on Zynq-7000 boards (low: linear reads, AMD "System Performance Analysis" guide; high: LMBench on the ZC702).
Needs a qemu-arm built with --enable-plugins (QEMU_ARM) and the compiled plugin (see ps/README.md).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ps" / "profile"))

import numpy as np
from a9model import analyse, read_disassembly

from y8head import data, export_ps
from y8head.graph import conv_table

CLK = 650e6
L2_NS = (11.82, 50.8)        # level-1 miss that hits in level 2: linear reads of 64 KiB; LMBench at 48 KiB, stride 128
DDR_NS = (33.88, 136.6)      # level-2 miss: linear reads of 1 MiB; LMBench at 512 KiB, stride 128
THREADS2 = 1.92              # speed-up of 8-bit convolutions on two cores, mean of four networks (PYNQ-Z1, arXiv 2110.00478)
B = ROOT / "build" / "ps"


def profile(kind, size, part, *args):
    out = B / "profile.txt"
    qemu = os.environ["QEMU_ARM"]
    cmd = [qemu, "-cpu", "cortex-a9", "-plugin", f"{B}/libtbcount.so,out={out},cache=1", str(B / "y8ps_arm"),
           str(B / f"yolov8n_{kind}_{size}.bin"), str(B / f"image_{size}.rgb"), "--last-part", str(part), *args]
    subprocess.run(cmd, check=True, capture_output=True)
    return analyse(out, *CODE)


def seconds(a):
    """(compute, stall low, stall high) in seconds on one core."""
    m = a["cache"]
    l2hit, ddr = m["l1_misses"] - m["l2_misses"], m["l2_misses"]
    return np.array([a["clocks"] / CLK, (l2hit * L2_NS[0] + ddr * DDR_NS[0]) * 1e-9, (l2hit * L2_NS[1] + ddr * DDR_NS[1]) * 1e-9])


if __name__ == "__main__":
    ds = data.load("coco8", ROOT / "data")
    dis = B / "dis.txt"
    dis.write_text(subprocess.run(["arm-linux-gnueabihf-objdump", "-d", "--no-show-raw-insn", str(B / "y8ps_arm")], check=True, capture_output=True, text=True).stdout)
    CODE = read_disassembly(dis)
    res = dict(clock_hz=CLK, l2_ns=L2_NS, ddr_ns=DDR_NS, two_core_speedup=THREADS2, image=ds.images[0].name, runs={})
    for kind, size in (("int8", 640), ("float32", 640), ("int8", 480), ("int8", 320)):
        meta, arena, blob = export_ps.export(B / f"yolov8n_{kind}_{size}.bin", kind, size=size)
        rgb = data.read_image(ds.images[0], size)[0]
        (B / f"image_{size}.rgb").write_bytes(np.ascontiguousarray(rgb).tobytes())
        runs = [profile(kind, size, p, "--skip-post") for p in (0, 1, 2)]
        fast, slow = profile(kind, size, 2), profile(kind, size, 2, "--naive")
        # start-up (model and image read from files) is no part of a frame; turning the pixels into 8-bit inputs is
        start, frame = (seconds(profile(kind, size, -1, "--skip-post", "--repeat", str(r))) for r in (1, 2))
        start -= frame - start
        t = [seconds(r) - start for r in runs]
        parts = {"backbone": t[0], "neck": t[1] - t[0], "head": t[2] - t[1], "post": seconds(fast) - start - t[2], "post_naive": seconds(slow) - start - t[2]}
        if kind == "int8":                                   # the three maps copied into the accelerator's buffers
            parts["handoff"] = seconds(profile(kind, size, 1, "--skip-post", "--features", str(B / "features.bin"))) - start - t[1]
        macs = sum(r["macs"] for r in conv_table(size))
        tot = t[2] + parts["post"]
        rec = dict(arena_bytes=arena, data_bytes=blob, macs=macs, clocks=runs[2]["clocks"], instructions=runs[2]["instructions"],
                   neon_share=runs[2]["neon"] / runs[2]["instructions"], cache=runs[2]["cache"],
                   seconds={k: dict(compute=v[0], stall_low=v[1], stall_high=v[2]) for k, v in parts.items()},
                   one_core=[tot[0] + tot[1], tot[0] + tot[2]], two_cores=[(tot[0] + tot[1]) / THREADS2, (tot[0] + tot[2]) / THREADS2],
                   functions=runs[2]["functions"])
        res["runs"][f"{kind}_{size}"] = rec
        print(f"{kind:8s} {size}: one core {rec['one_core'][0]:.2f} to {rec['one_core'][1]:.2f} s, two cores {rec['two_cores'][0]:.2f} to {rec['two_cores'][1]:.2f} s",
              {k: round(float(v[0]), 3) for k, v in parts.items()}, flush=True)
    clean = lambda o: {k: clean(v) for k, v in o.items()} if isinstance(o, dict) else [clean(v) for v in o] if isinstance(o, (list, tuple)) else float(f"{o:.6g}") if isinstance(o, (float, np.floating)) else o
    (ROOT / "results" / "ps_profile.json").write_text(json.dumps(clean(res), indent=1) + "\n")
