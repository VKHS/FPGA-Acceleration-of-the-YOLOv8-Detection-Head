"""One frame on the PYNQ-Z2 in five arrangements: time on the processor, time in the logic, bytes over the bus.

Processor times: the Cortex-A9 model of ps/profile (results/ps_profile.json), two cores, with the low and the high memory
latency. Logic times: clock counts of the RTL at MHZ. Both exclude the driver (register writes, cache maintenance).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from y8head.fullnet import plan_views
from y8head.graph import build_graph, conv_table
from y8head.perf import head_clocks, network_clocks

MHZ = 125
R = ROOT / "results"


def ps_seconds(run, part, cores, two):
    s = run["seconds"][part]
    k = two if cores == 2 else 1.0
    return [(s["compute"] + s[f"stall_{e}"]) / k for e in ("low", "high")]


def other_operations(run, prof, size):
    """Pooling, upsampling and additions on the processor, with every byte fetched from DRAM because the logic wrote it."""
    g, *_ = build_graph()
    clocks = next(v for k, v in run["functions"].items() if "4exec" in k)
    touched = sum(g.channels[t] * (size // g.stride[t]) ** 2 for n in g.nodes if n["op"] in ("maxpool", "upsample", "add") for t in n["i"] + n["o"])
    return [clocks / prof["clock_hz"] + touched / 32 * ns * 1e-9 for ns in prof["ddr_ns"]], touched


def strided_bytes(size):
    """Bytes that a plain one-dimensional DMA could not move in place: views narrower than their buffer's pixel."""
    g, *_ = build_graph()
    views, _ = plan_views(g)
    need = lambda t: 0 if views[t].pitch == views[t].c else views[t].c * (size // views[t].stride) ** 2
    reads = sum(need(n["i"][0]) for n in g.nodes if n["op"] == "conv")
    writes = sum(need(n["o"][0]) for n in g.nodes if n["op"] == "conv")
    return reads, writes


def main():
    prof = json.loads((R / "ps_profile.json").read_text())
    two = prof["two_core_speedup"]
    cand = next(json.loads(p.read_text()) for n in ("coco2017val", "coco128", "coco8") if (p := R / f"candidates_{n}.json").exists())
    gate = next(r for r in cand["gating"] if abs(r["conf"] - 0.25) < 1e-9)
    example = json.loads((R / "example.json").read_text())
    vol = {m: {d: 8 * sum(t[f"words_{d}"] for t in v.values()) for d in ("in", "out")} for m, v in example["clocks"].items()}
    out = dict(mhz=MHZ, gating_dataset=cand["dataset"], sizes={}, volume=vol, record_bytes=16,
               logits_bytes=sum(8 * t["words_out"] for n, t in example["clocks"]["dense"].items() if n.endswith("3")),
               features_bytes=sum(n * n * c for n, c in ((80, 64), (40, 128), (20, 256))))
    for size in (640, 480, 320):
        run = prof["runs"][f"int8_{size}"]
        part = {p: ps_seconds(run, p, 2, two) for p in ("backbone", "neck", "head")}
        post = ps_seconds(run, "post", 1, two)
        add = lambda *a: [sum(v[i] for v in a) for i in (0, 1)]
        pl = lambda clocks: [clocks / MHZ / 1e6] * 2
        net = network_clocks(size=size)
        dense = head_clocks(size=size)
        rows = [dict(name="processor only", ps=add(*part.values(), post), pl=pl(0))]
        handoff = ps_seconds(run, "handoff", 1, two)          # P3, P4, P5 into the DMA buffers, one core
        front = add(part["backbone"], part["neck"], handoff)
        rows.append(dict(name="head in logic, all logits returned", ps=add(front, post), pl=pl(dense)))
        rest, touched = other_operations(run, prof, size)
        rows.append(dict(name="all convolutions in logic", ps=add([t / two for t in rest], post), pl=pl(net["backbone"] + net["neck"] + dense)))
        if size == 640:
            rows.insert(2, dict(name="gated head in logic, candidates returned", ps=front, pl=pl(gate["clocks_mean"])))
            rows.append(dict(name="all convolutions in logic, gated head", ps=[t / two for t in rest], pl=pl(net["backbone"] + net["neck"] + gate["clocks_mean"])))
        for r in rows:
            r["latency"] = add(r["ps"], r["pl"])
            r["interval"] = [max(a, b) for a, b in zip(r["ps"], r["pl"])]       # processor and logic on consecutive frames
        reads, writes = strided_bytes(size)
        out["sizes"][size] = dict(rows=rows, network_clocks=net, dense_head_clocks=dense, strided_read_bytes=reads, strided_write_bytes=writes, handoff=handoff,
                                  other_operations=rest, other_bytes=touched, head_share=sum(part["head"]) / sum(rows[0]["ps"]),
                                  macs=sum(r["macs"] for r in conv_table(size)))
        print(size, net, "strided", reads, writes, "other", [round(1e3 * t, 1) for t in rest], touched)
        for r in rows:
            print(f"  {r['name']:42s} PS {r['ps'][0]*1e3:7.1f} to {r['ps'][1]*1e3:7.1f}  PL {r['pl'][0]*1e3:6.1f}  latency {r['latency'][0]*1e3:7.1f} to {r['latency'][1]*1e3:7.1f} ms"
                  f"  interval {r['interval'][0]*1e3:7.1f} to {r['interval'][1]*1e3:7.1f}")
    print("volume", vol, "logits", out["logits_bytes"], "features", out["features_bytes"])
    (R / "system.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
