"""The running example of the figures: one COCO val2017 photograph through the detector and through the RTL simulation.

Photograph 301421: flickr.com/photos (farm4/2511994966), CC BY 2.0, distributed with COCO. Writes results/example.json
(clocks per layer, candidates, detections) and build/example.npz (image and maps).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim"))
from test_rtl import compile_core, simulate
from vectors import BOX_BITS, DECODE, Bits, FloatReference, branches, data, frame_layers, golden_head, np

from y8head import core, evaluate as ev
from y8head.program import parse_records, record_words

IMAGE = "000000301421.jpg"


def main(conf=0.25):
    ds = data.load("coco2017val", ROOT / "data")
    path = next(p for p in ds.images if p.name == IMAGE)
    rgb, r, left, top, hw = data.read_image(path)
    ref = FloatReference(ROOT / "data" / "yolov8n.pt")
    feats = ref.features(data.to_input(rgb))
    box, cls = branches()
    q = [box.quantise_input(f, s) for s, f in enumerate(feats)]
    exe = compile_core()
    out = dict(image=IMAGE, confidence=conf, clocks={})
    for mode, b in (("gated", box), ("dense", branches(Bits(out=8))[0])):
        layers, _, rec = frame_layers(feats, b, cls, conf=conf, gated=mode == "gated")
        ok, per, msg = simulate(exe, layers, vec=ROOT / "build" / "example.bin")
        assert ok, msg
        out["clocks"][mode] = {t["name"]: dict(clocks=t["clocks"], run=t["run"], load=t["load"], words_in=t["words_in"], words_out=t["words_out"]) for t in per}
    maps, rec = golden_head(q, box, cls, DECODE, conf)
    _, low = golden_head(q, box, cls, DECODE, 0.01)
    b, s, c = parse_records(record_words(rec), DECODE.frac, cls.frac)
    keep, pairs = core.nms(b, s, c, 0.7, 300)
    fb, fc = ref.head(feats)
    fbox = ev.dist_to_box(core.dfl_float(np.concatenate(fb)))
    fdet = ev.detect(fbox, np.concatenate(fc), conf=conf, multi=False)
    out.update(candidates=len(rec), candidates_001=len(low), nms_pairs=pairs,
               records=[dict(zip(("x1", "y1", "x2", "y2", "score", "cls", "scale", "cx", "cy"), map(int, t))) for t in rec],
               detections=[dict(box=[round(float(v), 3) for v in b[k]], score=round(float(1 / (1 + np.exp(-s[k]))), 4), cls=ref.names[c[k]]) for k in keep],
               float_detections=[dict(box=[round(float(v), 3) for v in bb], score=round(float(ss), 4), cls=ref.names[cc]) for bb, ss, cc in zip(*fdet)])
    (ROOT / "results" / "example.json").write_text(json.dumps(out, indent=1) + "\n")
    best = {f"best{k}": maps[f"P{k}.cls3"].max(-1) for k in (3, 4, 5)}
    marks = {f"{m}{k}": maps[f"P{k}.{m}"] for m in "MD" for k in (3, 4, 5)}
    logits = {f"box{k}": maps[f"P{k}.box3"] for k in (3, 4, 5)}
    maps_in = {f"feat{k}": np.abs(feats[k - 3]).mean(-1) for k in (3, 4, 5)}
    np.savez_compressed(ROOT / "build" / "example.npz", rgb=rgb, keep=keep, **best, **marks, **logits, **maps_in)
    print(len(rec), "candidates,", len(keep), "detections,", len(low), "candidates at 0.01")
    for m, v in out["clocks"].items():
        print(m, sum(t["clocks"] for t in v.values()), "clocks")
    for d in out["detections"]:
        print(d)


if __name__ == "__main__":
    main()
