"""All 63 convolutions of YOLOv8n on the same RTL: the 8-bit network layer by layer, every returned word compared.

The processor keeps the operations between the convolutions (addition, pooling, upsampling; concatenation is free because
the maps share buffers). The clocks of every layer are compared with the clock model as well.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_rtl import compile_core, simulate
from vectors import ROOT, Bits, branches, data, np, pixels

from y8head.fullnet import IntNetwork, load_stats
from y8head.graph import conv_table
from y8head.perf import layer_clocks
from y8head.program import layer_packet


def network_layers(net, box, cls, rgb):
    """Independent test layers: packet, input pixels, expected output words."""
    taps, maps = {}, {}
    feats = net.run(rgb, taps)
    out = []
    at = {"image": rgb}
    for n in net.g.nodes:
        if n["part"] == "head":
            continue
        if n["op"] == "conv":
            x, L = at[n["i"][0]], net.layers[n["name"]]
            y = taps[n["name"]]
            out.append(dict(name=n["name"], part=n["part"], s=n["s"], source=-1, packet=layer_packet(L, x.shape[0], x.shape[0], stride2=n["s"] == 2),
                            pixels=pixels(x), expect=pixels(y)))
            at[n["o"][0]] = y
        elif n["op"] == "split":
            y = at[n["i"][0]]
            c = y.shape[2] // 2
            at[n["o"][0]], at[n["o"][1]] = y[:, :, :c], y[:, :, c:]
        elif n["op"] == "concat":
            at[n["o"][0]] = np.concatenate([at[t] for t in n["i"]], 2)
        else:
            at[n["o"][0]] = taps[n["name"]]
    from y8head import core

    for br, key, b in (("box", "cv2", box), ("cls", "cv3", cls)):
        for s, f in enumerate(feats):
            x = f
            for l, L in enumerate(b.layers[s]):
                y = core.conv(x, L)
                out.append(dict(name=f"model.22.{key}.{s}.{l}", part="head", s=1, source=-1, packet=layer_packet(L, x.shape[0], x.shape[0]),
                                pixels=pixels(x), expect=pixels((y & 0xFF).astype(np.uint8))))
                x = y
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="coco8")
    ap.add_argument("--index", type=int, default=0)
    a = ap.parse_args()
    stats, grid = load_stats(ROOT / "results" / "calibration_full.npz")
    net = IntNetwork(stats, grid, ROOT / "data" / "yolov8n.pt")
    box, cls = branches(Bits(out=8))
    rgb = data.read_image(data.load(a.dataset, ROOT / "data").images[a.index])[0]
    layers = network_layers(net, box, cls, rgb)
    ok, per, msg = simulate(compile_core(), layers, vec=ROOT / "build" / "network.bin")
    table = {r["name"]: r for r in conv_table()}
    rows, same = [], 0
    for l, t in zip(layers, per):
        r = table[l["name"]]
        model = layer_clocks(r["h_in"], r["c1"], r["c2"], r["k"], not (l["part"] == "head" and r["k"] == 1), s2=r["s"] == 2)[0]
        same += model == t["clocks"]
        rows.append(dict(name=l["name"], part=l["part"], macs=r["macs"], clocks=t["clocks"], model=model, words=t["words_out"], errors=t["errors"]))
        if model != t["clocks"] or t["errors"]:
            print(rows[-1])
    total = {p: sum(r["clocks"] for r in rows if r["part"] == p) for p in ("backbone", "neck", "head")}
    print(msg)
    print(f"{len(rows)} convolutions, clocks {total}, sum {sum(total.values())}; clock model equal on {same}")
    (ROOT / "results" / "rtl_network.json").write_text(json.dumps(dict(layers=rows, total=total), indent=1) + "\n")
    return 0 if ok and same == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
