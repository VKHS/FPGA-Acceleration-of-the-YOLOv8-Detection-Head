"""Weight, activation and coordinate precision of the two branches, varied one at a time and together.

Each one-at-a-time sweep keeps everything else at high precision (12-bit weights and activations, 14-bit logits) and the
other branch in floating point, so a loss has one cause. The combined settings use 8-bit activations, as the hardware does.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CONF_GRID, FLOAT_BOX, FLOAT_CLS, ROOT, Bits, BoxSetting, ClsSetting, Decode, data, error_summary, run, save)

HI = dict(w=12, a=12, out=14)
FINE = Decode(16, 8)


def settings():
    box, cls, pairs = {"float": FLOAT_BOX}, {"float": FLOAT_CLS}, [("float", "float")]

    def add_box(name, bits, dec=None, bc=True):
        box[name] = BoxSetting(bits, dec, bc)
        pairs.append((name, "float"))

    def add_cls(name, bits, bc=True):
        cls[name] = ClsSetting(bits, bc)
        pairs.append(("float", name))

    add_box("high", Bits(**HI))
    add_cls("high", Bits(**HI))
    for w in (3, 4, 5, 6, 7, 8):
        add_box(f"weight{w}", Bits(w=w, a=12, out=14))
        add_cls(f"weight{w}", Bits(w=w, a=12, out=14))
    for a in (4, 5, 6, 7, 8, 10):
        add_box(f"act{a}", Bits(w=12, a=a, out=14))
        add_cls(f"act{a}", Bits(w=12, a=a, out=14))
    for n in (5, 6, 7, 8, 10, 12):
        add_box(f"logit{n}", Bits(w=12, a=12, out=n))
    for n in (6, 7, 8, 10):
        add_box(f"logit{n}r16", Bits(w=12, a=12, out=n, out_frac=n - 5))
    for n in (4, 5, 6, 7, 8, 10):
        add_cls(f"logit{n}", Bits(w=12, a=12, out=n))
    for f in (1, 2, 3, 4, 5, 6):
        add_box(f"frac{f}", Bits(**HI), Decode(16, f))
    for e in (4, 6, 8, 10, 12):
        add_box(f"exp{e}", Bits(**HI), Decode(e, 8))
    for b, a in (("weight4", 12), ("weight8", 12)):
        w = int(b[-1])
        add_box(f"{b}_plain", Bits(w=w, a=a, out=14), bc=False)
        add_cls(f"{b}_plain", Bits(w=w, a=a, out=14), bc=False)
    # hardware settings: 8-bit activations, integer decoder
    box["U8"] = BoxSetting(Bits(out=8, out_frac=3), Decode(12, 4))      # every word 8 bits wide
    for w in (3, 4, 5, 6, 7, 8):
        box[f"W{w}A8"] = BoxSetting(Bits(w=w, out=10), Decode(12, 6))
        cls[f"W{w}A8"] = ClsSetting(Bits(w=w))
    for a in (4, 5, 6, 7):
        box[f"W8A{a}"] = BoxSetting(Bits(a=a, out=10), Decode(12, 6))
        cls[f"W8A{a}"] = ClsSetting(Bits(a=a))
    cls["W4A8o8"] = ClsSetting(Bits(w=4, wout=8))
    box["W4A8o8"] = BoxSetting(Bits(w=4, wout=8, out=10), Decode(12, 6))
    pairs += [("U8", "W8A8"), ("U8", "float"), ("float", "W4A8o8"), ("W4A8o8", "float"), ("W8A8", "W4A8o8")]
    for b in ["float"] + [f"W{w}A8" for w in range(3, 9)]:
        for c in ["float"] + [f"W{w}A8" for w in range(3, 9)]:
            if (b, c) != ("float", "float"):
                pairs.append((b, c))
    for a in (4, 5, 6, 7, 8):
        for d in (4, 5, 6, 7, 8):
            if (a, d) != (8, 8):
                pairs.append((f"W8A{a}", f"W8A{d}"))
        if a != 8:
            pairs += [(f"W8A{a}", "float"), ("float", f"W8A{a}")]
    return box, cls, pairs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=["coco8", "coco128"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    box, cls, pairs = settings()
    for name in a.datasets:
        ds = data.load(name, ROOT / "data", a.limit)
        t = time.time()
        aps, err, cand, work = run(ds, box, cls, pairs)
        keep = ("AP", "AP50", "AP75", "AP90", "APs", "APm", "APl", "AR", "per_iou")
        save(f"precision_{name}", dict(
            dataset=name, images=len(ds.images), seconds=round(time.time() - t), conf_grid=CONF_GRID,
            pairs=[dict(box=b, cls=c, candidates=w[0], nms_pairs=w[1], **{k: r[k] for k in keep}) for (b, c), r, w in zip(pairs, aps, work)],
            box_error={n: error_summary(e) for n, e in err.items()},
            candidates={n: dict(labels=v[: len(CONF_GRID)], cells=v[len(CONF_GRID):]) for n, v in cand.items()}))
        for (b, c), r in list(zip(pairs, aps))[:8]:
            print(f"  {b:>8s} x {c:<8s} AP {r['AP']*100:6.2f}  AP50 {r['AP50']*100:6.2f}  AP75 {r['AP75']*100:6.2f}  AP90 {r['AP90']*100:6.2f}")
