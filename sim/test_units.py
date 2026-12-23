"""The arithmetic units alone: every operand of the packed multiplier, millions of random and extreme ones for the others.

    python sim/test_units.py          # one minute
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNITS = {"dsp": ("UNIT_DSP", "y8_dsp_pair"), "requant": ("UNIT_REQUANT", "y8_requant"), "box": ("UNIT_BOX", "y8_box_decoder")}


def compile_unit(name, rtl=ROOT / "rtl", folder=ROOT / "build" / "rtl"):
    define, top = UNITS[name]
    out, source, bench = Path(folder) / f"unit_{name}", Path(rtl) / f"{top}.v", ROOT / "tb" / "tb_units.cpp"
    exe = out / f"unit_{name}"
    if not exe.exists() or exe.stat().st_mtime < max(source.stat().st_mtime, bench.stat().st_mtime):
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run(["verilator", "--cc", "--exe", "--build", "-j", "2", "-O3", "-CFLAGS", f"-O3 -march=native -std=c++17 -D{define}", "--x-assign", "fast",
                        "--x-initial", "fast", "--noassert", "-Wno-fatal", "-Wno-lint", "--Mdir", str(out), "--top-module", top, str(source), str(bench),
                        "-o", exe.name], check=True, capture_output=True, cwd=rtl)
    return exe


def run(name, **where):
    """(passed, comparisons, what the bench printed)"""
    r = subprocess.run([str(compile_unit(name, **where))], capture_output=True, text=True, cwd=where.get("rtl", ROOT / "rtl"))
    return r.returncode == 0, int(re.search(r"(\d+) checked", r.stdout).group(1)), r.stdout.strip()


if __name__ == "__main__":
    bad, rows = 0, {}
    for n in UNITS:
        t = time.time()
        ok, count, text = run(n)
        bad += not ok
        rows[UNITS[n][1]] = dict(results=count, equal=ok)
        print(f"{UNITS[n][1]:16s} {count:12,d} results, {'all equal' if ok else text}, {time.time() - t:.0f} s", flush=True)
    (ROOT / "results" / "units.json").write_text(json.dumps(rows, indent=1) + "\n")
    sys.exit(bad)
