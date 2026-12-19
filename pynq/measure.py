"""Run a dataset through the detector on the board: time of every step, number of candidates, accuracy.

    from measure import STEPS, measure, show
    rows = [measure(det, "coco8")]                       # start with eight images
    show(rows)

Each image is timed at the confidence that an application would use (0.25) and, with the feature maps still in memory, evaluated
at a low one (0.01), because average precision needs the uncertain detections as well.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from y8pynq import letterbox, unletterbox

# from simple to medium: name, images, what it is
STEPS = [("coco8", 8, "eight images, seconds"), ("coco128", 128, "a few minutes"), ("voc07test", 4952, "20 classes, mostly one to three large objects"),
         ("coco2017val", 5000, "80 classes, everyday scenes, many small objects")]


def read_rgb(path):
    try:
        import cv2

        return cv2.imread(str(path))[:, :, ::-1]
    except ImportError:
        from PIL import Image

        return np.asarray(Image.open(path).convert("RGB"))


def measure(det, dataset, images=None, conf=0.25, conf_ap=0.01, processor=False, progress=print):
    """Returns a dict with means over the images. `processor`: time the version without the logic as well."""
    from y8head import data, evaluate

    ds = data.load(dataset, ROOT / "data", images)
    found, times, only, candidates, same = evaluate.Detections(), [], [], [], []
    for i, p in enumerate(ds.images):
        im = read_rgb(p)
        frame, r, left, top = letterbox(im, det.size)
        det.head.set_confidence(conf)
        boxes, scores, classes = det(frame)
        times.append([*det.ms.values(), det.head.ms or 0])
        candidates.append(det.candidates)
        if processor:
            alone = det.processor_only(frame, conf)
            only.append(det.ms["everything, PS"])
            same.append(all(np.array_equal(a, b) for a, b in zip((boxes, scores, classes), alone)))
        det.head.set_confidence(conf_ap)
        b, s, c = det.nms(det.head_in_logic(), 0.7, 300)
        found.add(i, unletterbox(b, r, left, top, *im.shape[:2]), s, c)
        if progress and (i + 1) % max(1, len(ds.images) // 10) == 0:
            progress(f"{dataset}: {i + 1} of {len(ds.images)} images")
    ap = evaluate.average_precision(found, ds.gt, ds.classes, len(ds.images), areas=("all",))
    t = np.mean(times, 0)
    out = dict(dataset=dataset, images=len(ds.images), backbone_neck_ms=t[0], head_ms=t[1], head_clocks_ms=t[3], nms_ms=t[2], candidates=float(np.mean(candidates)),
               AP=100 * ap["AP"], AP50=100 * ap["AP50"], AP75=100 * ap["AP75"])
    if processor:
        out.update(processor_only_ms=float(np.mean(only)), identical=int(sum(same)))
    return {k: round(float(v), 3) if isinstance(v, (float, np.floating)) else v for k, v in out.items()}


def show(rows, simulated=False):
    """Print the rows as a table. In the simulation only clock counts mean anything, times of the processor do not."""
    head = ["dataset", "images", "backbone + neck, PS", "head, PL", "NMS, PS", "frame", "processor only", "candidates", "AP", "AP50", "AP75"]
    ms = lambda v: "-" if simulated or v is None else f"{v:.1f} ms"
    lines = [head]
    for r in rows:
        logic = r["head_clocks_ms"] if simulated else r["head_ms"]
        lines.append([r["dataset"], str(r["images"]), ms(r["backbone_neck_ms"]), f"{logic:.1f} ms", ms(r["nms_ms"]), ms(r["backbone_neck_ms"] + r["head_ms"] + r["nms_ms"]),
                      ms(r.get("processor_only_ms")), f"{r['candidates']:.0f}", f"{r['AP']:.1f}", f"{r['AP50']:.1f}", f"{r['AP75']:.1f}"])
    width = [max(len(l[i]) for l in lines) for i in range(len(head))]
    print("\n".join("  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(l, width))) for l in lines))


def save(rows, name="board.json"):
    path = ROOT / "pynq" / "files" / name
    path.write_text(json.dumps(rows, indent=1) + "\n")
    return path
