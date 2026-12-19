"""Confidence threshold, candidate limit and candidate gating, with the accelerator's arithmetic.

For every image the integer head gives the class maxima of the 8400 cells. From them follow, for each threshold: the
candidates per scale, the cells the gated box branch computes, its exact clocks, the words that travel to the processor,
the box pairs that NMS compares, and the detections. The candidate limit keeps the best K of the frame.
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT, Bits, Calibration, Decode, build_branch, core, data, decode_int, ev, np, save

from y8head.perf import dilate, head_clocks
from y8head.program import MAX_CAND

CONF = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5)
LIMITS = (10, 25, 50, 100, 200, 300, 500, 1000)
SIZES = (80, 40, 20)


def work(k, workers, ds, q):
    from y8head.onnx_model import FloatReference

    ref = FloatReference(ROOT / "data" / "yolov8n.pt", threads=1)
    cal = Calibration.load(RESULTS / "calibration.json")
    box, cls = build_branch("box", Bits(out=10), cal), build_branch("cls", Bits(), cal)
    classes = None if len(ds.classes) == 80 else ds.classes
    runs = [("multi", 0.001, None)] + [("single", c, None) for c in CONF] + [("single", 0.001, n) for n in LIMITS] + [("single", 0.01, n) for n in LIMITS]
    dets = [ev.Detections() for _ in runs]
    stat = [[] for _ in runs]
    gate = []
    t0 = time.time()
    for j, i in enumerate(range(k, len(ds.images), workers)):
        im, r, left, top, hw = data.read_image(ds.images[i])
        f = ref.features(data.to_input(im))
        z = cls.to_float(cls.run(f))
        b = ev.dist_to_box(decode_int(box.run(f), box, Decode(12, 6)))
        for n, (mode, conf, lim) in enumerate(runs):
            bb, s, c, nc, np_ = ev.detect(b, z, conf=conf, multi=mode == "multi", classes=classes, topk=lim, pairs=True)
            dets[n].add(i, ev.to_image(bb, r, left, top, hw), s, c)
            stat[n].append((nc, np_, len(s)))
        best = z.max(1)
        row = []
        for conf in CONF:
            m = best > ev.logit(conf)
            masks, at = [], 0
            for w in SIZES:
                a = m[at:at + w * w].reshape(w, w)
                masks.append((a, dilate(a)))
                at += w * w
            row.append([int(a.sum()) for a, _ in masks] + [int(d.sum()) for _, d in masks] + [head_clocks(masks)])
        gate.append(row)
        if k == 0 and (j + 1) % 250 == 0:
            print(f"  {(j + 1) * workers}/{len(ds.images)}  {(time.time() - t0) / (j + 1) / workers * 1e3:.0f} ms per image", flush=True)
    q.put((k, [d.parts for d in dets], [np.array(s) for s in stat], np.array(gate), runs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=["coco8", "coco128"])
    a = ap.parse_args()
    for name in a.datasets:
        ds = data.load(name, ROOT / "data")
        q = mp.Queue()
        ps = [mp.Process(target=work, args=(k, 2, ds, q)) for k in range(2)]
        [p.start() for p in ps]
        res = sorted((q.get() for _ in ps), key=lambda t: t[0])
        [p.join() for p in ps]
        runs, out = res[0][4], []
        for n, (mode, conf, lim) in enumerate(runs):
            d = ev.Detections()
            for r in res:
                d.parts += r[1][n]
            m = ev.average_precision(d, ds.gt, ds.classes, len(ds.images))
            s = np.concatenate([r[2][n] for r in res])
            out.append(dict(mode=mode, conf=conf, limit=lim, candidates=float(s[:, 0].mean()), kept=float(np.minimum(s[:, 0], lim or 1 << 30).mean()), candidates_p99=float(np.percentile(s[:, 0], 99)),
                            candidates_max=int(s[:, 0].max()), nms_pairs=float(s[:, 1].mean()), nms_pairs_p99=float(np.percentile(s[:, 1], 99)),
                            detections=float(s[:, 2].mean()), **{k: m[k] for k in ("AP", "AP50", "AP75", "AP90", "AR")}))
            print(f"{name} {mode:6s} conf {conf:<6} limit {str(lim):>5s}  AP {m['AP']*100:5.2f}  AR {m['AR']*100:5.2f}  candidates {out[-1]['candidates']:7.1f} (max {out[-1]['candidates_max']})  pairs {out[-1]['nms_pairs']:.0f}", flush=True)
        g = np.concatenate([r[3] for r in res])                       # [image, threshold, 7]
        gating = [dict(conf=c, cells=g[:, j, :3].mean(0), dilated=g[:, j, 3:6].mean(0), clocks_mean=g[:, j, 6].mean(),
                       clocks_p50=np.percentile(g[:, j, 6], 50), clocks_p99=np.percentile(g[:, j, 6], 99), clocks_max=int(g[:, j, 6].max()),
                       clocks_min=int(g[:, j, 6].min()), overflows=int((g[:, j, :3].max(1) > MAX_CAND).sum()), histogram=np.histogram(g[:, j, 6], bins=40, range=(3.8e6, 6.6e6))[0]) for j, c in enumerate(CONF)]
        save(f"candidates_{name}", dict(dataset=name, images=len(ds.images), runs=out, gating=gating, dense_clocks=head_clocks()))
