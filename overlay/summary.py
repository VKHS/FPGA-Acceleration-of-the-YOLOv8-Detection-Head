"""Numbers and cell positions of one run of overlay/build.sh, for the documents and the figure of the chip.

    python overlay/summary.py build/overlay/f125_s1 --database prjxray-db
    python overlay/summary.py --sources                       # digest of the Verilog, to see whether a bitstream belongs to it

Writes results/overlay_build.json and results/overlay_cells.npz. Names below the top are lost in synthesis for many cells, so a
cell without a name of its own belongs to the part of the design with which it shares most of its wires.
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARTS = [("DMA, registers", r"u_pl\.(u_dma|u_regs|u_in|u_out|[a-z_]+\b(?!\.)|beat)|^[a-z_]+\b(?!\.)"), ("line buffer", r"u_core\.u_lb"), ("weight memory", r"u_core\.u_w\b"),
         ("multipliers, adder trees", r"u_core\.u_mac"), ("requantisation, table", r"u_core\.lane"), ("class filter, box decoder", r"u_core\.\\?decode"), ("control, packets", r"u_core\.")]
KINDS = {"SLICE_LUTX": 0, "SLICE_FFX": 1, "CARRY4": 2, "SELMUX2_1": 5, "DSP48E1_DSP48E1": 3, "RAMB36E1_RAMB36E1": 4, "RAMB18E1_RAMB18E1": 6}


def sources():
    """Digest of the Verilog that goes into the bitstream. Comments and spaces do not count: they change no gate."""
    files = sorted((ROOT / "rtl").glob("*.v")) + sorted((ROOT / "overlay" / "rtl").glob("*.v"))
    code = [re.sub(r"\s+", " ", re.sub(r"//[^\n]*|/\*.*?\*/", "", p.read_text(), flags=re.S)) for p in files]
    return hashlib.sha256("".join([*code, (ROOT / "rtl" / "exp_table.hex").read_text()]).encode()).hexdigest()[:16]


def part_of(name):
    """Index of the part of the design that a hierarchical name belongs to, or None."""
    name = name.replace("\\", "").replace("$flatten", "")
    name = re.sub(r"^(\$\w+)*\$?(?=u_pl)", "", name)
    if not name.startswith("u_pl."):
        return None
    if not name.startswith("u_pl.u_core."):
        return 0
    return next(i for i, (_, r) in enumerate(PARTS) if i and re.search(r, name))


def cells(placed):
    m = next(iter(json.loads(Path(placed).read_text())["modules"].values()))
    net = {}
    for n, v in m["netnames"].items():
        p = part_of(n)
        if p is not None:
            for b in v["bits"]:
                net.setdefault(b, p)
    out = []
    for n, c in m["cells"].items():
        if c["type"] not in KINDS or "NEXTPNR_BEL" not in c["attributes"]:
            continue
        x, y = map(int, re.match(r"X(\d+)Y(\d+)/", c["attributes"]["NEXTPNR_BEL"]).groups())
        bits = [b for v in c["connections"].values() for b in v if isinstance(b, int)]
        own = [b for p, v in c["connections"].items() if c["port_directions"].get(p) == "output" for b in v]
        part = part_of(n)
        if part is None:
            part = next((net[b] for b in own if b in net), None)
        out.append([x, y, KINDS[c["type"]], part, bits, own])
    for _ in range(6):                                          # unnamed cells take the part of their neighbours
        votes = defaultdict(Counter)
        for c in out:
            if c[3] is not None:
                for b in c[4]:
                    votes[b][c[3]] += 1
        for c in out:
            if c[3] is None:
                v = Counter()
                for b in c[4]:
                    if 0 < sum(votes[b].values()) < 40:
                        v.update(votes[b])
                if v:
                    c[3] = v.most_common(1)[0][0]
    return np.array([[x, y, k, len(PARTS) - 1 if p is None else p] for x, y, k, p, *_ in out], np.int16)


def chip(database):
    """Columns of the chip in the coordinates of the tile grid: (x, kind, first row, last row); kind 0 logic, 3 DSP, 4 memory, 9 processor."""
    root = Path(database)
    root = root if (root / "xc7z020").is_dir() else root / "zynq7"
    grid = json.loads((root / "xc7z020" / "tilegrid.json").read_text())
    col = defaultdict(list)
    for t in grid.values():
        k = 0 if t["type"].startswith("CLBL") else 3 if t["type"].startswith("DSP_") else 4 if re.match(r"BRAM_[LR]$", t["type"]) else 9 if t["type"].startswith("PSS") else None
        if k is not None:
            col[t["grid_x"], k].append(t["grid_y"])
    return np.array([(x, k, min(v), max(v)) for (x, k), v in sorted(col.items())], np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--database")
    ap.add_argument("--sources", action="store_true")
    a = ap.parse_args()
    if a.sources:
        return print(sources())
    run = Path(a.run)
    log = (run / "pnr.log").read_text()
    use = {k: (int(u), int(n)) for k, u, n in re.findall(r"Info:\s+([A-Z0-9_]+):\s+(\d+)/\s*(\d+)\s+\d+%", log)}
    stat = Counter()
    for k, n in re.findall(r"^\s+([A-Z0-9_]+)\s+(\d+)$", (run / "stat.txt").read_text(), re.M):
        stat[k] += int(n)
    wires = re.findall(r"iter=\d+ wires=(\d+) overused=0 ", log)
    d = dict(run=run.name, sources=(run / "sources.txt").read_text().strip(), mhz=float(re.findall(r"Max frequency for clock '\S+': ([\d.]+) MHz", log)[-1]), lut=sum(v for k, v in stat.items() if re.match(r"LUT\d", k)), lut_halves=use["SLICE_LUTX"], ff=use["SLICE_FFX"][0],
             ff_of=use["SLICE_FFX"][1], carry4=stat["CARRY4"], dsp=use["DSP48E1_DSP48E1"][0], bram36=use["RAMB36E1_RAMB36E1"][0] + use["RAMB18E1_RAMB18E1"][0] / 2, wires=int(wires[-1]),
             iterations=len(re.findall(r"iter=\d+ wires", log)), features=sum(1 for l in open(run / "top.fasm") if l.strip() and l[0] != "#"))
    c = cells(run / "placed.json")
    count = lambda part, kind: int(((c[:, 3] == part) & (c[:, 2] == kind)).sum())
    d["parts"] = {n: dict(lut=count(i, 0), ff=count(i, 1), carry4=count(i, 2), dsp=count(i, 3), bram36=count(i, 4) + count(i, 6) / 2) for i, (n, _) in enumerate(PARTS)}
    (ROOT / "results" / "overlay_build.json").write_text(json.dumps(d, indent=1) + "\n")
    np.savez_compressed(ROOT / "results" / "overlay_cells.npz", cells=c, chip=chip(a.database), parts=[n for n, _ in PARTS])
    print(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
