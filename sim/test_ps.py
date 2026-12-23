"""The processor's C++: compiled for the Cortex-A9, executed instruction by instruction in QEMU, compared with the integer
reference network (equal words) and with the floating-point reference (equal within rounding). That is the complete engine, and
the six operations that are left for the processor when all convolutions run in the logic."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glue_case import glue_case
from vectors import ROOT, Bits, Calibration, FloatReference, build_branch, data, np

from y8head import export_ps
from y8head.fullnet import IntNetwork, load_stats

BUILD = ROOT / "build" / "ps"
ARM = ["arm-linux-gnueabihf-g++", "-O3", "-mcpu=cortex-a9", "-mfpu=neon", "-mfloat-abi=hard", "-marm", "-static"]


def build():
    BUILD.mkdir(parents=True, exist_ok=True)
    src = [str(ROOT / "ps" / f) for f in ("engine.cpp", "glue.cpp", "main.cpp")]
    flags = ["-std=c++17", "-Wall", "-pthread"]
    subprocess.run([*ARM, *flags, *src, "-o", str(BUILD / "y8ps_arm")], check=True)
    subprocess.run(["g++", "-O3", "-march=native", *flags, *src, "-o", str(BUILD / "y8ps_native")], check=True)
    for k in ("int8", "float32"):
        export_ps.export(BUILD / f"yolov8n_{k}.bin", k)


def run(exe, kind, rgb, *args):
    raw, out = BUILD / "image.rgb", BUILD / "logits.bin"
    raw.write_bytes(np.ascontiguousarray(rgb).tobytes())
    r = subprocess.run([*emulated(exe), str(BUILD / f"yolov8n_{kind}.bin"), str(raw), "--logits", str(out), *map(str, args)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout[-400:] + r.stderr[-400:])
    z = np.fromfile(out, np.int16 if kind == "int8" else np.float32)
    maps, at = [], 0
    for c in (64, 80):
        for n in (80, 40, 20):
            maps.append(z[at:at + n * n * c].reshape(-1, c))
            at += n * n * c
    return np.concatenate(maps[:3]), np.concatenate(maps[3:]), r.stdout


def emulated(exe):
    """The command that runs a program of this folder: ARM code in QEMU, native code as it is."""
    return [os.environ.get("QEMU_ARM") or shutil.which("qemu-arm") or "qemu-arm", "-cpu", "cortex-a9", str(BUILD / exe)] if exe.endswith("arm") else [str(BUILD / exe)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="coco8")
    ap.add_argument("--images", type=int, default=8)
    ap.add_argument("--native", action="store_true", help="host build only")
    a = ap.parse_args()
    build()
    stats, grid = load_stats(ROOT / "results" / "calibration_full.npz")
    net = IntNetwork(stats, grid, ROOT / "data" / "yolov8n.pt")
    cal = Calibration.load(ROOT / "results" / "calibration.json")
    box, cls = build_branch("box", Bits(out=10), cal), build_branch("cls", Bits(out=8), cal)
    ref = FloatReference(ROOT / "data" / "yolov8n.pt")
    ds = data.load(a.dataset, ROOT / "data", a.images)
    rows, bad = [], 0
    for p in ds.images:
        im = data.read_image(p)[0]
        q = net.run(im)
        want = box.run(q, quantised=True), cls.run(q, quantised=True)
        fb, fc = (np.concatenate(t) for t in ref.head(ref.features(data.to_input(im))))
        for exe in ("y8ps_native",) if a.native else ("y8ps_native", "y8ps_arm"):
            b, c, text = run(exe, "int8", im)
            diff = int((b != want[0]).sum() + (c != want[1]).sum())
            fbb, fcc, _ = run(exe, "float32", im)
            err = float(max(np.abs(fbb - fb).max(), np.abs(fcc - fc).max()))
            bad += diff != 0 or err > 5e-3
            rows.append(dict(image=p.name, build=exe, int8_differences=diff, words=int(b.size + c.size), float_max_error=err))
            print(f"{p.name:20s} {exe:12s} int8: {diff} of {b.size + c.size} logits differ   float32: largest error {err:.1e}", flush=True)
        glue_case(net, im, BUILD / "glue.bin")
        for exe in ("y8ps_native",) if a.native else ("y8ps_native", "y8ps_arm"):
            r = subprocess.run([*emulated(exe), "--glue", str(BUILD / "glue.bin")], capture_output=True, text=True)
            count, size, differ = (int(v) for v in re.findall(r"\d+", r.stdout)[:3])
            bad += r.returncode != 0 or differ != 0 or count != 6
            rows.append(dict(image=p.name, build=exe, operations=count, bytes=size, differences=differ))
            print(f"{p.name:20s} {exe:12s} between the layers: {count} operations, {differ} of {size} bytes differ", flush=True)
    (ROOT / "results" / "ps_engine.json").write_text(json.dumps(rows, indent=1) + "\n")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
