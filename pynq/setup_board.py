"""Prepare the board once (or a PC for the simulated board). Everything lands in pynq/files/ and data/.

    python3 pynq/setup_board.py [--sizes 640 320]

1. compiles the C++ of the processor (ps/) into liby8ps.so,
2. downloads the pretrained weights (6.5 MB) and checks their SHA-256,
3. writes the layer headers of the accelerator and the model files of the processor engine, one per size of the frame,
4. downloads COCO8, the first dataset (0.4 MB).
"""
import argparse
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "pynq")]


def compile_engine(folder):
    """The C++ of the processor as a shared library: NEON code on the Cortex-A9, portable code elsewhere."""
    lib = folder / "liby8ps.so"
    sources = [ROOT / "ps" / n for n in ("engine.cpp", "capi.cpp", "glue.cpp")]
    if lib.exists() and lib.stat().st_mtime > max(p.stat().st_mtime for p in (ROOT / "ps").glob("*.*")):
        return lib
    cpu = ["-mcpu=cortex-a9", "-mfpu=neon", "-mfloat-abi=hard"] if platform.machine().startswith("armv7") else ["-march=native"]
    subprocess.run(["g++", "-O3", *cpu, "-std=c++17", "-shared", "-fPIC", "-pthread", *map(str, sources), "-o", str(lib)], check=True)
    return lib


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=[640, 320], help="frames for which the processor-only version gets a model file")
    a = ap.parse_args()
    folder = ROOT / "pynq" / "files"
    folder.mkdir(exist_ok=True)

    def step(text, work):
        t = time.time()
        print(f"{text} ...", end=" ", flush=True)
        work()
        print(f"{time.time() - t:.0f} s")

    step("processor engine", lambda: compile_engine(folder))
    from y8head.weights import ensure_weights

    step("weights of YOLOv8n", lambda: ensure_weights(ROOT / "data" / "yolov8n.pt"))

    def program():
        from export_program import write_files

        write_files(folder, sizes=a.sizes)

    step("layer headers and model files", program)
    from y8head import data

    step("COCO8", lambda: data.fetch("coco8", ROOT / "data"))
    for f in sorted(folder.iterdir()):
        print(f"  {f.relative_to(ROOT)}  {f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
