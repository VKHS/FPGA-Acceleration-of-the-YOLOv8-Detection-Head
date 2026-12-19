"""Accuracy of the complete integer pipeline: 8-bit backbone and neck as on the processor, integer head as in the logic.

    float        the whole detector in floating point
    head         floating-point features, integer head and decoder (the saved-feature configuration)
    complete     integer arithmetic from the pixels to the boxes

Sizes other than 640 use the calibration made at 640. `single` keeps the best class of a cell, as the hardware does; `board` is
`single` at the threshold with which pynq/measure.py evaluates a dataset, so it is what a PYNQ-Z2 has to show.
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT, Bits, Calibration, Decode, build_branch, core, data, decode_int, ev, np, save


BOARD = 0.01


def at_least(d, conf):
    """What a higher threshold leaves of these detections. NMS goes down from the best score, so a low score never removes a higher one."""
    image, box, score, cls = d.arrays()
    keep = score >= conf
    out = ev.Detections()
    out.parts.append((image[keep], box[keep], score[keep], cls[keep]))
    return out


def summary(d, ds):
    m = ev.average_precision(d, ds.gt, ds.classes, len(ds.images))
    return {k: m[k] for k in ("AP", "AP50", "AP75", "AP90", "APs", "APm", "APl", "AR", "per_iou")}


def work(k, workers, ds, size, q):
    from y8head.fullnet import IntNetwork, load_stats
    from y8head.onnx_model import FloatReference

    ref = FloatReference(ROOT / "data" / "yolov8n.pt", threads=1)
    cal = Calibration.load(RESULTS / "calibration.json")
    box, cls = build_branch("box", Bits(out=10), cal), build_branch("cls", Bits(), cal)
    net = IntNetwork(*load_stats(RESULTS / "calibration_full.npz"), ROOT / "data" / "yolov8n.pt")
    xy, st = ev.anchors(size)
    classes = None if len(ds.classes) == 80 else ds.classes
    out = {(m, p): ev.Detections() for m in ("float", "head", "complete") for p in ("multi", "single")}
    t0, done = time.time(), 0
    for i in range(k, len(ds.images), workers):
        im, r, left, top, hw = data.read_image(ds.images[i], size)
        f = ref.features(data.to_input(im))
        fb, fc = ref.head(f)
        res = {"float": (ev.dist_to_box(core.dfl_float(np.concatenate(fb)), xy, st), np.concatenate(fc))}
        for m, (x, quantised) in (("head", (f, False)), ("complete", (net.run(im), True))):
            res[m] = (ev.dist_to_box(decode_int(box.run(x, quantised=quantised), box, Decode(12, 6)), xy, st), cls.to_float(cls.run(x, quantised=quantised)))
        for (m, p), d in out.items():
            bb, s, c = ev.detect(*res[m], multi=p == "multi", classes=classes)
            d.add(i, ev.to_image(bb, r, left, top, hw), s, c)
        done += 1
        if k == 0 and done % 250 == 0:
            print(f"  {done * workers}/{len(ds.images)}  {(time.time() - t0) / done / workers * 1e3:.0f} ms per image", flush=True)
    q.put((k, {n: d.parts for n, d in out.items()}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", default=["coco8:640", "coco128:640", "coco128:480", "coco128:320"], help="dataset:size")
    ap.add_argument("--keep", type=Path, help="folder for the detections themselves (best class of a cell)")
    a = ap.parse_args()
    for spec in a.runs:
        name, size = spec.split(":")
        size, ds = int(size), data.load(name, ROOT / "data")
        q = mp.Queue()
        ps = [mp.Process(target=work, args=(k, 2, ds, size, q)) for k in range(2)]
        [p.start() for p in ps]
        res = sorted((q.get() for _ in ps), key=lambda t: t[0])
        [p.join() for p in ps]
        rec = {}
        for n in res[0][1]:
            d = ev.Detections()
            for r in res:
                d.parts += r[1][n]
            rec.setdefault(n[0], {})[n[1]] = m = summary(d, ds)
            if n[1] == "single":
                rec[n[0]]["board"] = summary(at_least(d, BOARD), ds)
            if a.keep and n[1] == "single":
                a.keep.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(a.keep / f"{name}_{size}_{n[0]}.npz", **dict(zip(("image", "box", "score", "cls"), d.arrays())))
            print(f"{name} {size} {n[0]:9s} {n[1]:6s} AP {m['AP']*100:5.2f}  AP50 {m['AP50']*100:5.2f}  AP75 {m['AP75']*100:5.2f}  AP90 {m['AP90']*100:5.2f}", flush=True)
        save(f"full_{name}_{size}", dict(dataset=name, size=size, images=len(ds.images), modes=rec))
