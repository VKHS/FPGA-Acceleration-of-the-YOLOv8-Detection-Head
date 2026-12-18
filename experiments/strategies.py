"""What each hardware technique is worth: clocks of the whole head for a ladder of designs, and for the alternatives.

The last rungs are the design of this repository, whose clock model equals the RTL simulation (sim/test_clocks.py). The
earlier rungs use the same formulas with a technique taken away. DSP and block RAM of hypothetical designs are counted
from their array shape; those of the real ones come from synthesis (results/synthesis.json).
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from y8head.graph import head_layers
from y8head.perf import OVERHEAD, head_clocks, load_clocks

MHZ = 125


def dense(no, ni=8, kernel=9, wide1=True, size=640):
    """Clocks of the dense head on an array of `kernel` positions x ni inputs x no outputs, weights loaded once per frame."""
    total = 0
    for r in head_layers(size):
        ci, co = math.ceil(r["c1"] / ni), math.ceil(r["c2"] / no)
        if r["k"] == 3:
            steps = ci * math.ceil(9 / kernel)
        else:
            steps = math.ceil(ci / kernel) if wide1 else ci
        load = math.ceil(r["c1"] * r["c2"] * r["k"] ** 2 / 8)
        words = r["h_in"] ** 2 * math.ceil(r["c1"] / 8)
        total += max(r["h_in"] ** 2 * co * steps, words) + load + OVERHEAD
    return total


def main():
    layers = head_layers(640)
    macs = sum(r["h_in"] ** 2 * r["c1"] * r["c2"] * r["k"] ** 2 for r in layers)
    weights = sum(r["c1"] * r["c2"] * r["k"] ** 2 for r in layers)
    syn = json.loads((ROOT / "results" / "synthesis.json").read_text())
    cand = {n: json.loads(p.read_text()) for n in ("coco8", "coco128", "coco2017val") if (p := ROOT / "results" / f"candidates_{n}.json").exists()}
    data = list(cand)[-1]
    gated = next(r for r in cand[data]["gating"] if abs(r["conf"] - 0.25) < 1e-9)["clocks_mean"]
    ladder = [
        dict(name="innermost loop pipelined", adds="one product per clock", mac=1, dsp=1, clocks=macs),
        dict(name="+ unroll 8 inputs × 4 outputs", adds="loop unrolling, memories split to match", mac=32, dsp=32, clocks=dense(4, kernel=1, wide1=False)),
        dict(name="+ all 9 kernel positions", adds="line buffer and window; half the outputs, because 288 slices do not exist", mac=144, dsp=144, clocks=dense(2, wide1=False)),
        dict(name="+ two products per DSP slice", adds="packing; four outputs again", mac=288, dsp=144, clocks=dense(4, wide1=False)),
        dict(name="+ 1 × 1 layers on nine words", adds="the window carries 72 channels", mac=288, dsp=144, clocks=head_clocks()),
        dict(name="+ boxes only at candidates", adds=f"class branch first; mean over {dict(coco8='COCO8', coco128='COCO128', coco2017val='COCO val2017')[data]} at a threshold of 0.25", mac=288, dsp=144, clocks=gated, dataset=data),
    ]
    for r in ladder:
        r["clocks"] = int(round(r["clocks"]))
        r["ms"] = r["clocks"] / MHZ / 1e3
        r["utilisation"] = macs / r["clocks"] / r["mac"]
    dev = syn["device"]
    lut = {int(k): v["lut_per_mac"] for k, v in syn["lut_mac"].items()}
    # one engine per layer: balanced arrays, all weights on the chip
    stream = {}
    for bits in (8, 6, 4):
        mem = weights * bits / 8
        stream[bits] = dict(weight_bytes=mem, bram_bytes=dev["BRAM36"] * 4608, share=mem / (dev["BRAM36"] * 4608))
    out = dict(mhz=MHZ, macs=macs, weights=weights, weight_bytes_8bit=weights, ladder=ladder, streaming=dict(
        weights=stream, dsp=dev["DSP"], best_clocks=macs / (2 * dev["DSP"]), products_per_dsp=2),
        scaling={no: dict(clocks=head_clocks(no=no), ms=head_clocks(no=no) / MHZ / 1e3, mac=72 * no) for no in (2, 4, 8)}, lut_per_mac=lut)
    (ROOT / "results" / "strategies.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in ladder:
        print(f"{r['name']:34s} {r['mac']:4d} MAC/clock {r['dsp']:4d} DSP {r['clocks']:14,d} clocks {r['ms']:10.1f} ms  used {r['utilisation']*100:5.1f} %")
    print("weights", weights, {b: round(v["share"], 2) for b, v in stream.items()}, "streaming at best", f"{out['streaming']['best_clocks']:,.0f}")
    print({k: round(v["ms"], 1) for k, v in out["scaling"].items()})


if __name__ == "__main__":
    main()
