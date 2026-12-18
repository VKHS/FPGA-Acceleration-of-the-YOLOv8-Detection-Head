"""C simulation of the HLS accelerator on real images: every returned word against the integer reference model.

Two builds run on every frame: native integers, and integers that check their declared width on every assignment.
Three modes per image: candidates at confidence 0.25, candidates at 0.01, and all layers dense (no candidate gating).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vectors import ROOT, Bits, FloatReference, branches, data, frame_layers, write_file

BUILD = ROOT / "build"
MODES = {"gated, confidence 0.25": dict(conf=0.25), "gated, confidence 0.01": dict(conf=0.01), "dense": dict(gated=False)}


def compile_tb(name, *flags):
    BUILD.mkdir(exist_ok=True)
    exe = BUILD / name
    cmd = ["g++", "-O2", "-march=native", "-std=c++14", "-Wall", "-Wno-unknown-pragmas", "-Wno-unused-label", *flags,
           f"-I{ROOT}/hls/include", f"-I{ROOT}/hls/csim", str(ROOT / "hls/src/head.cpp"), str(ROOT / "hls/tb/tb_head.cpp"), "-o", str(exe)]
    subprocess.run(cmd, check=True)
    return exe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="coco8")
    ap.add_argument("--images", type=int, default=8)
    a = ap.parse_args()
    exes = {"native": compile_tb("tb_head"), "width-checked": compile_tb("tb_head_checked", "-DY8_CHECK_WIDTHS")}
    ds = data.load(a.dataset, ROOT / "data", a.images)
    ref = FloatReference(ROOT / "data" / "yolov8n.pt")
    gated, dense = branches(), branches(Bits(out=8))
    rows, bad = [], 0
    vec = BUILD / "frame.bin"
    for i, p in enumerate(ds.images):
        feats = ref.features(data.to_input(data.read_image(p)[0]))
        for mode, kw in MODES.items():
            box, cls = dense if mode == "dense" else gated
            layers, _, rec = frame_layers(feats, box, cls, **kw)
            write_file(vec, layers)
            for build, exe in exes.items():
                r = subprocess.run([str(exe), str(vec)], capture_output=True, text=True)
                line = (r.stdout.strip().splitlines() or ["no output"])[-1]
                bad += r.returncode != 0
                rows.append(dict(image=p.name, mode=mode, build=build, layers=len(layers), candidates=len(rec),
                                 words=int(sum(len(l["expect"]) for l in layers)), ok=r.returncode == 0))
                print(f"{p.name:22s} {mode:24s} {build:14s} {len(layers):2d} layers {len(rec):4d} candidates  {line} {r.stderr.strip()}", flush=True)
    (ROOT / "results" / "hls_csim.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"{len(rows)} simulations, {sum(r['words'] for r in rows)} words, {bad} failures")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
