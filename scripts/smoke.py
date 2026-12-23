"""Smoke test of the repository on a PC: does every part do one small thing right? About a minute, 15 seconds once compiled.

    python scripts/smoke.py                      # no weights, no datasets, no network
    python scripts/smoke.py --only overlay       # one part (names as in the output)

The parts do not depend on each other, so a failure does not stop the test. The long tests are in tests/ (pytest) and sim/; the
smoke test of the board, whose hardware steps this one runs against the Verilog, is pynq/smoke.py.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("sim", "pynq", "overlay", ".")]
STEPS = []


def step(name, hint):
    def add(function):
        STEPS.append((name, hint, function))
        return function
    return add


@step("packages", "pip install -r requirements.txt")
def packages():
    names = dict(numpy="numpy", cv2="opencv-python-headless", scipy="scipy", matplotlib="matplotlib", onnx="onnx", onnxruntime="onnxruntime", pytest="pytest")
    missing = [package for module, package in names.items() if importlib.util.find_spec(module) is None]
    assert not missing, f"not installed: {', '.join(missing)}"
    return f"Python {sys.version.split()[0]} and the {len(names)} packages"


@step("tools", "sudo apt install g++ verilator; the others are named in sim/README.md")
def tools():
    assert shutil.which("g++"), "g++ is missing"
    assert shutil.which("verilator"), "verilator is missing"
    version = subprocess.run(["verilator", "--version"], capture_output=True, text=True).stdout.split()[1]
    assert int(version.split(".")[0]) >= 5, f"Verilator {version}, 5 or newer is needed"
    more = {"yosys": "synthesis", "arm-linux-gnueabihf-g++": "ARM code", "qemu-arm": "ARM code"}
    absent = [f"{t} ({use})" for t, use in more.items() if not shutil.which(t)]
    return f"g++, Verilator {version}" + (f"; not here: {', '.join(absent)}" if absent else ", Yosys, the ARM compiler and QEMU")


@step("bitstream", "overlay/ holds another file than the one that was tested, or the Verilog has changed since: overlay/README.md")
def bitstream():
    for line in (ROOT / "overlay" / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((ROOT / "overlay" / name).read_bytes()).hexdigest() == digest, f"{name} is not the file of SHA256SUMS"
    raw = (ROOT / "overlay" / "y8head.bit").read_bytes()
    part = re.search(rb"b\x00.(7z\w+)\x00", raw[:200], re.S)
    assert part and part[1] == b"7z020clg400", f"made for {part and part[1]}, the PYNQ-Z2 has a 7z020clg400"
    assert raw.find(b"\xaa\x99\x55\x66", 0, 400) > 0, "no sync word: not a bitstream"
    from summary import sources

    made, now = json.loads((ROOT / "results" / "overlay_build.json").read_text())["sources"], sources()
    assert made == now, f"y8head.bit was made from other Verilog than the one in rtl/ and overlay/rtl/ ({made}, now {now})"
    return f"{len(raw) / 1e6:.1f} MB for the 7z020clg400, from the Verilog in this folder"


@step("description", "overlay/y8head.hwh does not fit the driver: python overlay/hwh.py overlay/y8head.hwh")
def description():
    from xml.etree import ElementTree

    root = ElementTree.parse(ROOT / "overlay" / "y8head.hwh").getroot()
    ranges = {m.get("INSTANCE"): m.get("BASEVALUE") for m in root.iter("MEMRANGE")}
    assert ranges.get("dma") == "0x40400000", f"registers at {ranges.get('dma')}, the Verilog answers at 0x40400000"
    offsets = {r.get("NAME"): int(next(p.get("VALUE") for p in r.iter("PROPERTY") if p.get("NAME") == "ADDRESS_OFFSET")) for r in root.iter("REGISTER")}
    from y8pynq import Channel

    for base, prefix, address in ((0x00, "MM2S", "SA"), (0x30, "S2MM", "DA")):
        want = {f"{prefix}_DMACR": base + Channel.CONTROL, f"{prefix}_DMASR": base + Channel.STATUS, f"{prefix}_{address}": base + Channel.ADDRESS,
                f"{prefix}_LENGTH": base + Channel.LENGTH, f"{prefix}_SHAPE": Channel.SHAPE[base]}
        assert want.items() <= offsets.items(), f"register offsets of {prefix} differ from the driver"
    clock = next(p.get("VALUE") for p in root.iter("PARAMETER") if p.get("NAME") == "PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ")
    return f"{len(offsets)} registers where the driver expects them, clock {float(clock):g} MHz"


@step("integers", "y8head/csrc or the compiler: rm -r build and try again")
def integers():
    import numpy as np
    import smoke as board

    from y8head import core

    layer, picture = board.filter_layer(), board.drawing()
    x = np.zeros((*picture.shape, 8), np.uint8)
    x[:, :, 0] = picture
    assert np.array_equal(core.conv(x, layer), board.filtered(picture, layer)), "the reference in C and twelve lines of NumPy disagree"
    return "the reference model in C against NumPy, one layer of eight filters"


@step("processor", "ps/: a compiler without C++17, or -march=native on an unusual machine")
def processor():
    import ctypes

    from setup_board import compile_engine

    folder = ROOT / "build" / "smoke"
    folder.mkdir(parents=True, exist_ok=True)
    lib = ctypes.CDLL(str(compile_engine(folder)))
    for name in ("y8_open", "y8_features", "y8_detect", "y8_records", "y8_pixels", "y8_pool5", "y8_upsample"):
        getattr(lib, name)
    return "the C++ of the processor compiles, all entry points are there"


@step("HLS C++", "hls/src/head.cpp: the output of build/tb_head names the first wrong word")
def hls():
    from random_head import SIZE, RandomHead
    from test_hls import compile_tb
    from vectors import frame_layers, write_file

    folder = ROOT / "build" / "smoke"
    folder.mkdir(parents=True, exist_ok=True)
    head = RandomHead(folder / "random_head.npz")
    layers, _, records = frame_layers(head.features, head.box, head.cls, conf=head.thresholds[0], size=SIZE)
    write_file(folder / "frame.bin", layers)
    r = subprocess.run([str(compile_tb("tb_head")), str(folder / "frame.bin")], capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout + r.stderr)[-300:]
    return f"a head with random weights: {len(layers)} layers, {sum(len(l['expect']) for l in layers):,} words, {len(records)} candidates"


@step("lint", "verilator --lint-only names file and line")
def lint():
    quiet = [f"-Wno-{w}" for w in ("fatal", "WIDTHEXPAND", "WIDTHTRUNC", "UNUSEDSIGNAL", "UNUSEDPARAM", "DECLFILENAME", "PINCONNECTEMPTY", "BLKSEQ")]
    core, shell = sorted((ROOT / "rtl").glob("*.v")), sorted((ROOT / "overlay" / "rtl").glob("*.v"))
    for top, files in (("y8_head_axis", core), ("y8_overlay", core + shell + [ROOT / "tb" / "ps7_model.v"])):
        r = subprocess.run(["verilator", "--lint-only", "-Wall", *quiet, "--top-module", top, *map(str, files)], capture_output=True, text=True, cwd=ROOT / "rtl")
        warnings = [m.replace(f"{ROOT}/", "") for m in re.findall(r"%(?:Warning|Error)\S*: .*", r.stderr)]
        assert r.returncode == 0 and not warnings, f"{len(warnings)} warnings: " + "; ".join(warnings[:3])
    return f"{len(core) + len(shell)} files of Verilog without a warning"


@step("overlay", "the step that failed is the name in front; python3 pynq/smoke.py --simulate --hardware shows all of them")
def overlay():
    import smoke as board
    from board import Board

    session = board.Session(board=Board(), hardware=True)
    lines = []
    results = board.run(session, lines.append)
    failed = [f"{name}: {text}" for name, ok, text, _ in results if not ok]
    assert not failed, failed[0]
    assert session.board.counters()["errors"] == 0 and session.board.close() == 0, "the bus protocol was violated"
    return f"{len(results)} steps of pynq/smoke.py against the Verilog, {session.clocks:,} clocks for one layer"


@step("driver", "pynq/y8pynq.py or the accelerator: python -m pytest -q tests/test_driver.py")
def driver():
    from board import Board
    from random_head import RandomHead
    from random_layers import run

    folder = ROOT / "build" / "smoke"
    folder.mkdir(parents=True, exist_ok=True)
    board = Board(latency=60, duty=0.8, poll=17, seed=5)
    head, equal = RandomHead(folder / "random_head.npz").check(board)
    assert equal, "other candidates than the reference"
    assert board.counters()["errors"] == 0 and board.close() == 0, "the bus protocol was violated"
    bad, words = run(12, seed=3)
    assert not bad, bad[0]
    return f"a whole head, 12 random layers and 2 groups at marked cells, {head.clocks:,} clocks for the head"


@step("documents", "python -m pytest tests/test_docs.py names the file; tables: python scripts/tables.py")
def documents():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", "tests/test_docs.py"], capture_output=True, text=True, cwd=ROOT)
    failed = re.findall(r"^E +(?:AssertionError: )?(.+)", r.stdout, re.M)
    assert r.returncode == 0, "; ".join(failed[:3]) or r.stdout[-300:]
    return "links, pictures and commands exist, tables agree with results/, notebooks find their imports"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=[s[0] for s in STEPS], metavar="PART")
    a = ap.parse_args()
    os.chdir(ROOT)
    chosen = [s for s in STEPS if not a.only or s[0] in a.only]
    failed, start = 0, time.perf_counter()
    for number, (name, hint, function) in enumerate(chosen, 1):
        t = time.perf_counter()
        try:
            text, ok = function(), True
        except Exception as problem:
            text, ok = f"{problem}" if isinstance(problem, AssertionError) else f"{type(problem).__name__}: {problem}", False
        failed += not ok
        print(f"{number:2d}/{len(chosen)}  {'ok  ' if ok else 'FAIL'}  {name:12s} {time.perf_counter() - t:5.1f} s  {text}", flush=True)
        if not ok:
            print(f"                                  look at: {hint}", flush=True)
    print(f"{len(chosen) - failed} parts work, {failed} fail, {time.perf_counter() - start:.0f} s")
    return failed


if __name__ == "__main__":
    sys.exit(main())
