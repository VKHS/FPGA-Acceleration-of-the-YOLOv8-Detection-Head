"""One frame on the PYNQ-Z2 in five arrangements: time on the processor, time in the logic, bytes over the bus.

Processor times: the Cortex-A9 model of ps/profile (results/ps_profile.json) with the low and the high memory latency; two
cores for the network, one for the hand-over and for what lies between the layers. Logic times: clock counts of the RTL at
100 MHz, the clock of overlay/y8head.bit; for backbone, neck and additions they are counted in the simulation of the whole
overlay (results/network_verilog.json), DMA and bus included. Both exclude the driver (register accesses, cache maintenance).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim"), str(ROOT)]
from vectors import BOX_BITS, CLS_BITS, DECODE, branches, data, golden_head

from y8head.fullnet import IntNetwork, load_stats
from y8head.graph import conv_table
from y8head.perf import addition_clocks, head_clocks, network_clocks

MHZ = 100
R = ROOT / "results"


def ps_seconds(run, part, cores, two):
    s = run["seconds"][part]
    k = two if cores == 2 else 1.0
    return [(s["compute"] + s[f"stall_{e}"]) / k for e in ("low", "high")]


def gated_on_coco8(size):
    """Mean clocks of the gated head on eight photographs, from the marks of the integer reference."""
    net = IntNetwork(*load_stats(R / "calibration_full.npz"), ROOT / "data" / "yolov8n.pt")
    box, cls = branches(BOX_BITS, CLS_BITS)
    clocks = []
    for p in data.load("coco8", ROOT / "data").images:
        maps, _ = golden_head(net.run(data.read_image(p, size)[0]), box, cls, DECODE, 0.25, size)
        clocks.append(head_clocks([(maps[f"P{k}.M"], maps[f"P{k}.D"]) for k in (3, 4, 5)], size=size))
    return sum(clocks) / len(clocks)


def main():
    prof = json.loads((R / "ps_profile.json").read_text())
    two = prof["two_core_speedup"]
    cand = next(json.loads(p.read_text()) for n in ("coco2017val", "coco128", "coco8") if (p := R / f"candidates_{n}.json").exists())
    gate = next(r for r in cand["gating"] if abs(r["conf"] - 0.25) < 1e-9)
    example = json.loads((R / "example.json").read_text())
    vol = {m: {d: 8 * sum(t[f"words_{d}"] for t in v.values()) for d in ("in", "out")} for m, v in example["clocks"].items()}
    out = dict(mhz=MHZ, sizes={}, volume=vol, record_bytes=16,
               logits_bytes=sum(8 * t["words_out"] for n, t in example["clocks"]["dense"].items() if n.endswith("3")),
               features_bytes=sum(n * n * c for n, c in ((80, 64), (40, 128), (20, 256))))
    add = lambda *a: [sum(v[i] for v in a) for i in (0, 1)]
    pl = lambda clocks: [clocks / MHZ / 1e6] * 2
    overlay = {r["size"]: r["steps"] for r in reversed(json.loads((R / "network_verilog.json").read_text()))}
    for size in (640, 480, 320):
        run = prof["runs"][f"int8_{size}"]
        part = {p: ps_seconds(run, p, 2, two) for p in ("backbone", "neck", "head")}
        post, handoff, rest = (ps_seconds(run, p, 1, two) for p in ("post", "handoff", "between"))      # handoff: P3, P4, P5 into the DMA buffers
        front = add(part["backbone"], part["neck"], handoff)
        net, dense, additions = network_clocks(size=size), head_clocks(size=size), addition_clocks(size=size)
        gated, dataset = (gate["clocks_mean"], cand["dataset"]) if size == 640 else (gated_on_coco8(size), "coco8")
        before = sum(s["clocks"] for s in overlay[size] if s["part"] in ("backbone", "neck"))
        alone = net["backbone"] + net["neck"] + additions                   # the accelerator without DMA and bus
        rows = [dict(name="processor only", ps=add(*part.values(), post), pl=pl(0)),
                dict(name="head in logic, all logits returned", ps=add(front, post), pl=pl(dense)),
                dict(name="gated head in logic, candidates returned", ps=front, pl=pl(gated)),
                dict(name="all convolutions in logic, all logits returned", ps=add(rest, post), pl=pl(before + dense)),
                dict(name="all convolutions in logic, gated head", ps=rest, pl=pl(before + gated))]
        for r in rows:
            r["latency"] = add(r["ps"], r["pl"])
            r["interval"] = [max(a, b) for a, b in zip(r["ps"], r["pl"])]       # processor and logic on consecutive frames
        out["sizes"][size] = dict(rows=rows, network_clocks=net, addition_clocks=additions, before_head_clocks=before, before_head_alone=alone, dense_head_clocks=dense, gated_head_clocks=gated, gating_dataset=dataset, handoff=handoff,
                                  between=rest, head_share=sum(part["head"]) / sum(rows[0]["ps"]), macs=sum(r["macs"] for r in conv_table(size)))
        print(size, net, "additions", additions, "in the overlay", before, f"{before / alone - 1:+.1%}", "gated head", round(gated), dataset, "between the layers", [round(1e3 * t, 1) for t in rest])
        for r in rows:
            print(f"  {r['name']:46s} PS {r['ps'][0]*1e3:7.1f} to {r['ps'][1]*1e3:7.1f}  PL {r['pl'][0]*1e3:6.1f}  latency {r['latency'][0]*1e3:7.1f} to {r['latency'][1]*1e3:7.1f} ms"
                  f"  interval {r['interval'][0]*1e3:7.1f} to {r['interval'][1]*1e3:7.1f}")
    print("volume", vol, "logits", out["logits_bytes"], "features", out["features_bytes"])
    (R / "system.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
