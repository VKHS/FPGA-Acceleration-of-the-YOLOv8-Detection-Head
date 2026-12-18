"""Average precision of this repository against pycocotools, on identical detections. Writes results/check_ap.json.

    python experiments/float_reference.py coco8 coco128 --dump build/detections/det
    python experiments/check_ap.py coco8 coco128            (needs the package pycocotools)
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from y8head import data, evaluate as ev

out_file = ROOT / "results" / "check_ap.json"
out = json.loads(out_file.read_text()) if out_file.exists() else {}
for name in sys.argv[1:] or ["coco8", "coco128"]:
    ds = data.load(name, ROOT / "data")
    z = np.load(ROOT / "build" / "detections" / f"det_{name}.npz")
    with contextlib.redirect_stdout(io.StringIO()):
        if name == "coco2017val":
            gt = COCO(str(ROOT / "data/coco2017labels/coco/annotations/instances_val2017.json"))
            ids, cat = [int(p.stem) for p in ds.images], data.COCO80_TO_91
        else:
            g = ds.gt
            gt = COCO()
            gt.dataset = dict(images=[dict(id=i + 1) for i in range(len(ds.images))], categories=[dict(id=i + 1) for i in range(80)],
                              annotations=[dict(id=k + 1, image_id=int(i) + 1, category_id=int(c) + 1, iscrowd=0, area=float(a),
                                                bbox=[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])])
                                           for k, (i, c, b, a) in enumerate(zip(g["img"], g["cls"], g["box"], g["area"]))])
            gt.createIndex()
            ids, cat = [i + 1 for i in range(len(ds.images))], list(range(1, 81))
        b = z["box"]
        rows = np.column_stack([np.array(ids)[z["img"]], b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1], z["score"], np.array(cat)[z["cls"]]])
        e = COCOeval(gt, gt.loadRes(rows.astype(np.float64)), "bbox")
        e.params.imgIds = ids
        e.evaluate(), e.accumulate(), e.summarize()
    d = ev.Detections()
    order = np.argsort(z["img"], kind="stable")
    for k in np.split(order, np.flatnonzero(np.diff(z["img"][order])) + 1):
        d.add(int(z["img"][k[0]]), z["box"][k], z["score"][k], z["cls"][k])
    m = ev.average_precision(d, ds.gt, ds.classes, len(ds.images))
    out[name] = dict(images=len(ds.images), detections=len(z["img"]), here={k: round(float(m[k]), 6) for k in ("AP", "AP50", "AP75", "APs", "APm", "APl")},
                     pycocotools=dict(zip(("AP", "AP50", "AP75", "APs", "APm", "APl"), np.round(e.stats[:6], 6).tolist())))
    print(name, out[name])
out_file.write_text(json.dumps(out, indent=1) + "\n")
