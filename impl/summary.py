"""Collect the place-and-route runs of impl/run.sh into results/implementation.json."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
runs = []
for d in sorted((ROOT / "build" / "impl").glob("f*_s*")):
    if not (d / "pnr.log").exists():
        continue
    log = (d / "pnr.log").read_text()
    f = re.findall(r"Max frequency for clock '\S+': ([\d.]+) MHz", log)
    if not f or "Program finished normally" not in log:
        continue
    use = {k: (int(a), int(b)) for k, a, b in re.findall(r"Info:\s+([A-Z0-9_]+):\s+(\d+)/\s*(\d+)\s+\d+%", log)}
    mhz, seed = re.match(r"f(\d+)_s(\d+)", d.name).groups()
    runs.append(dict(target_mhz=int(mhz), seed=int(seed), max_mhz=float(f[-1]), met=float(f[-1]) >= int(mhz), utilisation=use))
    print(d.name, f[-1], "MHz", {k: v for k, v in use.items() if v[0]})
if not runs:
    raise SystemExit("no finished runs in build/impl: start impl/run.sh first")
(ROOT / "results" / "implementation.json").write_text(json.dumps(dict(device="xc7z020clg400-1", tool="nextpnr-himbaechel, Xilinx", runs=runs), indent=1) + "\n")
