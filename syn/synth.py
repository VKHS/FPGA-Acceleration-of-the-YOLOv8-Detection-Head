"""Yosys synthesis of the accelerator and its blocks for the Zynq-7020 (synth_xilinx -family xc7).

Counts are of mapped primitives: LUTs of logic and of distributed memory, flip-flops, carry chains, DSP48E1, RAMB36E1/18E1.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "syn"
DEVICE = dict(LUT=53200, FF=106400, DSP=220, BRAM36=140)            # XC7Z020
LUTRAM = {"RAM32X1D": 2, "RAM64X1D": 2, "RAM128X1D": 4, "RAM32M": 4, "RAM64M": 4, "RAM32X1S": 1, "RAM64X1S": 1, "RAM128X1S": 2, "RAM256X1S": 4}


def synth(name, top, params=None, files="*.v", extra="", nodsp=False):
    OUT.mkdir(parents=True, exist_ok=True)
    txt = OUT / f"{name}.txt"
    par = " ".join(f"-set {k} {v}" for k, v in (params or {}).items())
    chp = f"chparam {par} {top}; " if par else ""
    script = (f"read_verilog {files} {extra}; {chp}hierarchy -top {top}; synth_xilinx -family xc7 -top {top} -flatten -noiopad"
              f"{' -nodsp' if nodsp else ''}; tee -o {txt} stat; write_verilog -noattr {OUT / (name + '_netlist.v')}")
    subprocess.run(["yosys", "-q", "-l", str(OUT / f"{name}.log"), "-p", script], cwd=ROOT / "rtl", check=True, capture_output=True, text=True)
    return count(txt)


def count(path):
    c = {m[1]: int(m[2]) for m in re.finditer(r"^\s+([A-Z][A-Z0-9_]+)\s+(\d+)\s*$", Path(path).read_text(), re.M)}
    lut = sum(v for k, v in c.items() if re.fullmatch(r"LUT[1-6]", k))
    mem = sum(LUTRAM.get(k, 0) * v for k, v in c.items())
    srl = c.get("SRL16E", 0) + c.get("SRLC32E", 0)
    return dict(LUT=lut + mem + srl, lut_logic=lut, lut_memory=mem + srl, FF=sum(v for k, v in c.items() if k.startswith("FD")),
                CARRY4=c.get("CARRY4", 0), DSP=c.get("DSP48E1", 0), BRAM36=c.get("RAMB36E1", 0) + c.get("RAMB18E1", 0) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="two small blocks only")
    a = ap.parse_args()
    res = {"device": DEVICE, "blocks": {}, "core": {}, "lut_mac": {}}
    blocks = dict(y8_dsp_pair={}, y8_requant={}) if a.smoke else dict(
        y8_dsp_pair={}, y8_mac_array={}, y8_linebuf={}, y8_weights={}, y8_requant={}, y8_class_filter={}, y8_marks={}, y8_box_decoder={}, y8_fifo={})
    for b in blocks:
        res["blocks"][b] = r = synth(b, b)
        print(f"{b:18s}", r, flush=True)
    if not a.smoke:
        for name, par in {"no4": dict(NO=4), "no4_w512": dict(NO=4, WAW=9), "no2": dict(NO=2, DECODE=0), "no4_plain": dict(NO=4, DECODE=0), "no8": dict(NO=8, DECODE=0)}.items():
            res["core"][name] = dict(params=par, **synth(f"core_{name}", "y8_head_core", par))
            print(f"core {name:13s}", res["core"][name], flush=True)
        for w in (3, 4, 5, 6, 8):
            r = synth(f"lut_mac_w{w}", "y8_mac_lut", dict(NO=1, W=w), files="alt/y8_mac_lut.v y8_mac_array.v y8_dsp_pair.v", nodsp=True)
            res["lut_mac"][str(w)] = dict(r, lut_per_mac=r["LUT"] / 72)
            print(f"LUT array, {w}-bit weights", res["lut_mac"][str(w)], flush=True)
        (ROOT / "results" / "synthesis.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
