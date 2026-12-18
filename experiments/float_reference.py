"""Average precision of the floating-point reference, with the three read-out protocols that matter for the hardware.

multi    every class of a cell may give a detection (the usual evaluation protocol)
single   only the best class of a cell (what a one-record-per-cell hardware filter sends)
"""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, data, ev, core, np, save


def work(k, workers, ds, conf, q):
    from y8head.onnx_model import FloatReference

    ref = FloatReference(ROOT / "data" / "yolov8n.pt", threads=1)
    out = {m: ev.Detections() for m in ("multi", "single")}
    classes = None if len(ds.classes) == 80 else ds.classes
    for i in range(k, len(ds.images), workers):
        im, r, left, top, hw = data.read_image(ds.images[i])
        b, c = ref.head(ref.features(data.to_input(im)))
        box, c = ev.dist_to_box(core.dfl_float(np.concatenate(b))), np.concatenate(c)
        for m in out:
            bb, s, cl = ev.detect(box, c, conf=conf, multi=m == "multi", classes=classes)
            out[m].add(i, ev.to_image(bb, r, left, top, hw), s, cl)
    q.put((k, {m: d.parts for m, d in out.items()}))


def detections(ds, conf=0.001, workers=2):
    q = mp.Queue()
    ps = [mp.Process(target=work, args=(k, workers, ds, conf, q)) for k in range(workers)]
    [p.start() for p in ps]
    res = [q.get() for _ in ps]
    [p.join() for p in ps]
    out = {}
    for m in ("multi", "single"):
        out[m] = ev.Detections()
        for _, r in sorted(res, key=lambda t: t[0]):
            out[m].parts += r[m]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=["coco8", "coco128"])
    ap.add_argument("--dump", help="also store the raw detections in this .npz")
    a = ap.parse_args()
    res = {}
    for name in a.datasets:
        ds = data.load(name, ROOT / "data")
        det = detections(ds)
        res[name] = dict(images=len(ds.images), objects=int(((ds.gt["crowd"] | ds.gt["ignore"]) == 0).sum()),
                         **{m: ev.average_precision(d, ds.gt, ds.classes, len(ds.images)) for m, d in det.items()})
        for m in det:
            r = res[name][m]
            print(f"{name:12s} {m:6s} AP {r['AP']*100:.2f}  AP50 {r['AP50']*100:.2f}  AP75 {r['AP75']*100:.2f}  AP90 {r['AP90']*100:.2f}", flush=True)
        if a.dump:
            i, b, s, c = det["multi"].arrays()
            np.savez(f"{a.dump}_{name}.npz", img=i, box=b, score=s, cls=c)
    save("float_reference", res)
