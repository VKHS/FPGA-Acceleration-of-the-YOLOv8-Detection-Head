"""Cycle-accurate RTL simulation on real images: every returned word against the reference model, every clock counted.

Each image runs dense (all layers return feature maps) and gated (candidates at confidence 0.25), first with an ideal
memory, then with a stuttering one: transfers that start late, missing input beats, a receiver that is often not ready.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vectors import ROOT, Bits, FloatReference, branches, data, frame_layers, write_file

BUILD = ROOT / "build"
RTL = sorted(str(p) for p in (ROOT / "rtl").glob("*.v"))


def compile_core(no=4, decode=1, waw=10, bench="tb_core"):
    out = BUILD / "rtl" / f"{bench}_no{no}"
    exe = out / bench
    newest = max(Path(p).stat().st_mtime for p in [*RTL, ROOT / f"tb/{bench}.cpp"])
    if not exe.exists() or exe.stat().st_mtime < newest:
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run(["verilator", "--cc", "--exe", "--build", "-j", "2", "-O3", "-CFLAGS", "-O3 -march=native -std=c++17",
                        "--x-assign", "fast", "--x-initial", "fast", "--noassert", "-Wno-fatal", "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC",
                        "-Wno-BLKSEQ", "-Wno-DECLFILENAME", "-Wno-SELRANGE", f"-GNO={no}", f"-GDECODE={decode}", f"-GWAW={waw}", "--Mdir", str(out),
                        "--top-module", "y8_head_core", *RTL, str(ROOT / f"tb/{bench}.cpp"), "-o", bench], check=True, capture_output=True)
    return exe


def simulate(exe, layers, *args, vec=None):
    vec = vec or BUILD / "frame_rtl.bin"
    write_file(vec, layers)
    r = subprocess.run([str(exe), str(vec), *map(str, args)], capture_output=True, text=True, cwd=ROOT / "rtl")
    try:
        per_layer = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        raise RuntimeError(r.stdout[-500:] + r.stderr[-500:])
    for l, t in zip(layers, per_layer):
        t["name"] = l["name"]
    return r.returncode == 0, per_layer, r.stderr.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="coco8")
    ap.add_argument("--images", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="gated frames only")
    a = ap.parse_args()
    exe = compile_core()
    ds = data.load(a.dataset, ROOT / "data", a.images)
    ref = FloatReference(ROOT / "data" / "yolov8n.pt")
    gated, dense = branches(), branches(Bits(out=8))
    memory = {"ideal": (), "stutter": ("--start", 150, "--duty", 0.7, "--stall", 0.3)}
    rows, bad = [], 0
    for i, p in enumerate(ds.images):
        feats = ref.features(data.to_input(data.read_image(p)[0]))
        for mode in ("gated",) if a.quick else ("gated", "dense"):
            box, cls = dense if mode == "dense" else gated
            layers, _, rec = frame_layers(feats, box, cls, gated=mode == "gated")
            for m, args in memory.items():
                ok, per, msg = simulate(exe, layers, *args, "--seed", i + 1)
                bad += not ok
                rows.append(dict(image=p.name, mode=mode, memory=m, candidates=len(rec), ok=ok, clocks=sum(t["clocks"] for t in per),
                                 words=int(sum(len(l["expect"]) for l in layers)), layers=per))
                print(f"{p.name:22s} {mode:6s} {m:8s} {len(rec):4d} candidates  {msg}", flush=True)
    (ROOT / "results" / "rtl_sim.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"{len(rows)} simulations, {sum(r['words'] for r in rows)} words, {bad} failures")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
