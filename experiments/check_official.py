"""Does this repository's YOLOv8n equal the official one? Two steps, because the official package is not a dependency here.

    python experiments/check_official.py dump                 (this repository's environment)
    python experiments/check_official.py compare              (an environment with the packages torch and ultralytics)

The first step stores inputs, feature maps, distances and scores of the COCO8 images; the second runs the same inputs
through the published model and writes the largest differences to results/check_official.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DUMP = ROOT / "build" / "check_official.npz"


def dump():
    sys.path.insert(0, str(ROOT))
    from y8head import core, data, evaluate as ev
    from y8head.onnx_model import FloatReference

    ds = data.load("coco8", ROOT / "data")
    ref = FloatReference(ROOT / "data" / "yolov8n.pt")
    out = {"n": len(ds.images)}
    for i, p in enumerate(ds.images):
        x = data.to_input(data.read_image(p)[0])
        f = ref.features(x)
        b, c = ref.head(f)
        out[f"x{i}"] = x
        for s in range(3):
            out[f"f{i}_{s}"] = f[s]
        out[f"box{i}"] = ev.dist_to_box(core.dfl_float(np.concatenate(b)))
        out[f"score{i}"] = 1 / (1 + np.exp(-np.concatenate(c)))
    DUMP.parent.mkdir(exist_ok=True)
    np.savez(DUMP, **out)
    print("wrote", DUMP)


def compare():
    import torch
    import ultralytics
    from ultralytics import YOLO

    m = YOLO(str(ROOT / "data" / "yolov8n.pt")).model.float().eval()
    m.fuse()
    taps = {}
    m.model[-1].register_forward_pre_hook(lambda mod, inp: taps.update(f=[a.clone() for a in inp[0]]))
    z = np.load(DUMP)
    worst = dict(features=0.0, box_px=0.0, score=0.0)
    for i in range(int(z["n"])):
        with torch.no_grad():
            y = m(torch.from_numpy(z[f"x{i}"])[None])
        p = (y[0] if isinstance(y, (tuple, list)) else y)[0].T.numpy()
        f = max(float(np.abs(a[0].permute(1, 2, 0).numpy() - z[f"f{i}_{s}"]).max()) for s, a in enumerate(taps["f"]))
        b = z[f"box{i}"]
        xywh = np.concatenate([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]], 1)
        for k, v in (("features", f), ("box_px", np.abs(xywh - p[:, :4]).max()), ("score", np.abs(z[f"score{i}"] - p[:, 4:]).max())):
            worst[k] = max(worst[k], float(v))
    out = dict(images=int(z["n"]), torch=torch.__version__, ultralytics=ultralytics.__version__, largest_difference=worst)
    (ROOT / "results" / "check_official.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    {"dump": dump, "compare": compare}[sys.argv[1]]()
