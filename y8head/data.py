"""Images and annotations: COCO8, COCO128, VOC2007 and COCO val2017, all from one public release page."""
from __future__ import annotations

import json
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import cv2

    cv2.setNumThreads(1)
except ImportError:                      # on a board without OpenCV only the annotations are needed
    cv2 = None
BASE = "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
ARCHIVES = {
    "coco8": ["coco8.zip"],
    "coco128": ["coco128.zip"],
    "voc07test": ["VOCtest_06-Nov-2007.zip"],
    "voc07trainval": ["VOCtrainval_06-Nov-2007.zip"],
    "coco2017val": ["coco2017val.zip", "coco2017labels.zip"],
}
VOC_TO_COCO = {
    "aeroplane": 4, "bicycle": 1, "bird": 14, "boat": 8, "bottle": 39, "bus": 5, "car": 2, "cat": 15, "chair": 56,
    "cow": 19, "diningtable": 60, "dog": 16, "horse": 17, "motorbike": 3, "person": 0, "pottedplant": 58,
    "sheep": 18, "sofa": 57, "train": 6, "tvmonitor": 62,
}
# class index of the detector -> category id of the COCO annotation files
COCO80_TO_91 = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35,
    36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
    65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]


@dataclass
class Dataset:
    name: str
    images: list            # paths
    gt: dict                # img, cls, box (xyxy, pixels), area, crowd, ignore: one entry per object
    classes: list           # class indices that the annotations cover


def fetch(name, root="data"):
    """Download and unpack a dataset into its own folder, once."""
    root = Path(root)
    for z in ARCHIVES[name]:
        folder = root / (name if z != "coco2017labels.zip" else "coco2017labels")
        if folder.exists():
            continue
        path = root / z
        if not path.exists():
            root.mkdir(parents=True, exist_ok=True)
            print(f"downloading {z}")
            urllib.request.urlretrieve(BASE + z, path)
        tmp = folder.with_suffix(".part")
        with zipfile.ZipFile(path) as f:
            f.extractall(tmp)
        tmp.rename(folder)
    return root


def _pack(rows):
    a = np.array(rows, np.float64).reshape(-1, 9)
    return dict(img=a[:, 0].astype(np.int32), cls=a[:, 1].astype(np.int32), box=a[:, 2:6].astype(np.float32),
                area=a[:, 6], crowd=a[:, 7].astype(np.uint8), ignore=a[:, 8].astype(np.uint8))


def _size(path):
    """(height, width) of an image file."""
    if cv2 is not None:
        return cv2.imread(str(path)).shape[:2]
    from PIL import Image

    return Image.open(path).size[::-1]


def _yolo_labels(images, label_of):
    rows = []
    for i, p in enumerate(images):
        lab = label_of(p)
        if not lab.exists():
            continue
        h, w = _size(p)
        for line in lab.read_text().splitlines():
            v = [float(t) for t in line.split()]
            if len(v) < 5:
                continue
            c, cx, cy, bw, bh = v[0], v[1] * w, v[2] * h, v[3] * w, v[4] * h
            rows.append((i, c, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, bw * bh, 0, 0))
    return _pack(rows)


def _voc(root, split):
    base = root / "VOCdevkit" / "VOC2007"
    ids = (base / "ImageSets" / "Main" / f"{split}.txt").read_text().split()
    images, rows = [], []
    for i, n in enumerate(ids):
        images.append(base / "JPEGImages" / f"{n}.jpg")
        for o in ET.parse(base / "Annotations" / f"{n}.xml").getroot().iter("object"):
            b = o.find("bndbox")
            x1, y1, x2, y2 = (float(b.find(t).text) for t in ("xmin", "ymin", "xmax", "ymax"))
            x1, y1 = x1 - 1, y1 - 1  # 1-based inclusive corners -> 0-based half-open
            rows.append((i, VOC_TO_COCO[o.find("name").text], x1, y1, x2, y2, (x2 - x1) * (y2 - y1), 0,
                         int(o.find("difficult").text)))
    return images, _pack(rows)


def load(name, root="data", limit=None) -> Dataset:
    root = fetch(name, root)
    if name == "coco8":
        base = root / "coco8" / "coco8"
        images = sorted(base.glob("images/*/*.jpg"))
        gt = _yolo_labels(images, lambda p: base / "labels" / p.parent.name / f"{p.stem}.txt")
        ds = Dataset(name, images, gt, list(range(80)))
    elif name == "coco128":
        base = root / "coco128" / "coco128"
        images = sorted(base.glob("images/train2017/*.jpg"))
        gt = _yolo_labels(images, lambda p: base / "labels" / "train2017" / f"{p.stem}.txt")
        ds = Dataset(name, images, gt, list(range(80)))
    elif name in ("voc07test", "voc07trainval"):
        images, gt = _voc(root / name, name[5:])
        ds = Dataset(name, images, gt, sorted(VOC_TO_COCO.values()))
    elif name == "coco2017val":
        base = root / "coco2017val" / "coco" / "images" / "val2017"
        ann = json.loads((root / "coco2017labels" / "coco" / "annotations" / "instances_val2017.json").read_text())
        images = sorted(base.glob("*.jpg"))
        index = {int(p.stem): i for i, p in enumerate(images)}
        c80 = {c: i for i, c in enumerate(COCO80_TO_91)}
        rows = []
        for a in ann["annotations"]:
            x, y, w, h = a["bbox"]
            rows.append((index[a["image_id"]], c80[a["category_id"]], x, y, x + w, y + h, a["area"], a["iscrowd"], 0))
        ds = Dataset(name, images, _pack(rows), list(range(80)))
    else:
        raise ValueError(name)
    if limit and limit < len(ds.images):
        keep = ds.gt["img"] < limit
        ds = Dataset(ds.name, ds.images[:limit], {k: v[keep] for k, v in ds.gt.items()}, ds.classes)
    return ds


def letterbox(bgr, size=640, fill=114):
    """Scale the longer side to `size`, centre on a grey square. Returns (image, scale, left, top)."""
    h, w = bgr.shape[:2]
    r = size / max(h, w)
    nw, nh = round(w * r), round(h * r)
    if (nw, nh) != (w, h):
        bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    left, top = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), fill, np.uint8)
    out[top:top + nh, left:left + nw] = bgr
    return out, r, left, top


def read_image(path, size=640):
    """Returns (RGB uint8 HWC square image, scale, left, top, (height, width) of the file)."""
    bgr = cv2.imread(str(path))
    im, r, left, top = letterbox(bgr, size)
    return im[:, :, ::-1], r, left, top, bgr.shape[:2]


def to_input(rgb):
    return (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)
