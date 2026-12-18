"""From logits to detections, and from detections to COCO average precision."""
from __future__ import annotations

import math

import numpy as np

from . import core
from .graph import STRIDES

IOU_THRS = np.linspace(0.5, 0.95, 10)
REC_THRS = np.linspace(0.0, 1.0, 101)
AREAS = {"all": (0, 1e10), "small": (0, 32**2), "medium": (32**2, 96**2), "large": (96**2, 1e10)}


def logit(p):
    return math.log(p / (1 - p))


def anchors(size=640):
    """Cell centres in grid units and strides of the 8400 cells, P3 first, row by row."""
    xy, st = [], []
    for s in STRIDES:
        n = size // s
        y, x = np.mgrid[0:n, 0:n]
        xy.append(np.stack([x.ravel() + 0.5, y.ravel() + 0.5], 1))
        st.append(np.full(n * n, s))
    return np.concatenate(xy).astype(np.float32), np.concatenate(st).astype(np.float32)


_XY, _ST = anchors()


def dist_to_box(dist, xy=None, st=None):
    """Distances (left, top, right, bottom) in cells -> corners in pixels of the network input."""
    xy = _XY if xy is None else xy
    st = _ST if st is None else st
    return np.concatenate([xy - dist[:, :2], xy + dist[:, 2:]], 1) * st[:, None]


def detect(boxes, cls_logit, conf=0.001, iou=0.7, max_det=300, multi=True, classes=None, topk=None, pairs=False):
    """NMS over the cells of one image: (boxes, sigmoid scores, classes) in descending score order.

    multi: every class of a cell that passes may give a detection; otherwise only its best class.
    topk: keep only the k best candidates before NMS (the size of the hardware's candidate buffer).
    """
    z = cls_logit if classes is None else cls_logit[:, classes]
    cell, c, s = core.candidates(z, logit(conf), multi)
    if classes is not None:
        c = np.asarray(classes, np.int32)[c]
    n_cand = len(s)
    if topk is not None and n_cand > topk:
        o = np.argsort(-s, kind="stable")[:topk]
        cell, c, s = cell[o], c[o], s[o]
    b = boxes[cell]
    keep, np_ = core.nms(b, s, c, iou, max_det)
    out = (b[keep], 1 / (1 + np.exp(-s[keep])), c[keep])
    return (*out, n_cand, np_) if pairs else out


def to_image(box, r, left, top, hw):
    """Undo the letterbox and clip to the image."""
    b = (box - np.array([left, top, left, top], np.float32)) / r
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, hw[1])
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, hw[0])
    return b


class Detections:
    """Collects the detections of a dataset."""

    def __init__(self):
        self.parts = []

    def add(self, img, box, score, cls):
        n = len(score)
        if n:
            self.parts.append((np.full(n, img, np.int32), box.astype(np.float32), score.astype(np.float32), cls.astype(np.int32)))

    def arrays(self):
        if not self.parts:
            return np.empty(0, np.int32), np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.int32)
        return tuple(np.concatenate(a) for a in zip(*self.parts))

    @staticmethod
    def merge(many):
        d = Detections()
        for m in many:
            d.parts += m.parts
        return d


def average_precision(det, gt, classes, n_img, max_det=100, areas=("all", "small", "medium", "large")):
    """COCO average precision (101-point interpolation, IoU 0.50:0.05:0.95).

    Returns {'AP', 'AP50', 'AP75', 'AP90', 'APs', 'APm', 'APl', 'AR', 'per_iou': [10], 'per_class': {class: AP}}.
    """
    img, box, score, cls = det.arrays() if isinstance(det, Detections) else det
    nc = max(max(classes), int(cls.max(initial=0)), int(gt["cls"].max(initial=0))) + 1
    sel = np.isin(cls, classes)
    img, box, score, cls = img[sel], box[sel], score[sel], cls[sel]
    dkey, gkey = cls.astype(np.int64) * n_img + img, gt["cls"].astype(np.int64) * n_img + gt["img"]
    do = np.lexsort((-score, dkey))
    go = np.argsort(gkey, kind="stable")
    img, box, score, cls, dkey, gkey = img[do], box[do], score[do], cls[do], dkey[do], gkey[go]
    keys = np.union1d(dkey, gkey)
    dp = np.append(np.searchsorted(dkey, keys), len(dkey))
    gp = np.append(np.searchsorted(gkey, keys), len(gkey))
    arng = np.array([AREAS[a] for a in areas], np.float64)
    flag, npos = core.match(dp, gp, (keys // n_img).astype(np.int32), box, gt["box"][go], gt["area"][go],
                            gt["crowd"][go], gt["ignore"][go], IOU_THRS, arng, max_det, nc)
    nt, na = len(IOU_THRS), len(areas)
    ap = np.full((nt, na, nc), np.nan)
    ar = np.full((nt, na, nc), np.nan)
    cb = np.append(np.searchsorted(cls, np.arange(nc)), len(cls))
    for c in classes:
        lo, hi = cb[c], cb[c + 1]
        order = lo + np.argsort(-score[lo:hi], kind="stable")
        f = flag[:, :, order]
        tp, fp = np.cumsum(f == 1, 2, dtype=np.float64), np.cumsum(f == 0, 2, dtype=np.float64)
        for a in range(na):
            if npos[c, a] == 0:
                continue
            for t in range(nt):
                rc = tp[t, a] / npos[c, a]
                pr = tp[t, a] / (tp[t, a] + fp[t, a] + np.spacing(1))
                ar[t, a, c] = rc[-1] if len(rc) else 0
                pr = np.maximum.accumulate(pr[::-1])[::-1]
                i = np.searchsorted(rc, REC_THRS, side="left")
                q = np.zeros(len(REC_THRS))
                ok = i < len(pr)
                q[ok] = pr[i[ok]]
                ap[t, a, c] = q.mean()
    mean = lambda x: float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")
    i75, i90 = 5, 8
    out = dict(AP=mean(ap[:, 0]), AP50=mean(ap[0, 0]), AP75=mean(ap[i75, 0]), AP90=mean(ap[i90, 0]),
               AR=mean(ar[:, 0]), per_iou=[mean(ap[t, 0]) for t in range(nt)],
               per_class={int(c): mean(ap[:, 0, c]) for c in classes if npos[c, 0]})
    for a, k in (("small", "APs"), ("medium", "APm"), ("large", "APl")):
        if a in areas:
            out[k] = mean(ap[:, areas.index(a)])
    return out


def recall_at(det, gt, classes, n_img, max_det=100):
    """Recall at IoU 0.50 and 0.75 over the whole set."""
    r = average_precision(det, gt, classes, n_img, max_det, areas=("all",))
    return r
