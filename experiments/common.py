"""Shared machinery of the dataset studies: many precision settings of both branches in one pass over the images.

The images are worked off in blocks, and every finished block is a file in build/studies. A study that was interrupted goes
on where it stopped.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from y8head import core, data, evaluate as ev
from y8head.quant import Bits, Calibration, Decode, build_branch, decode_int

RESULTS = ROOT / "results"
CONF_GRID = (0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5)


@dataclass(frozen=True)
class BoxSetting:
    """Precision of the box branch and of its decoder; None means floating point."""
    bits: Bits | None = None
    dec: Decode | None = None
    bc: bool = True         # fold the mean error of the rounded weights into the bias


@dataclass(frozen=True)
class ClsSetting:
    bits: Bits | None = None
    bc: bool = True


FLOAT_BOX, FLOAT_CLS = BoxSetting(), ClsSetting()


def _iou_pairs(a, b):
    w = np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0])
    h = np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1])
    i = np.clip(w, 0, None) * np.clip(h, 0, None)
    area = lambda t: np.clip(t[:, 2] - t[:, 0], 0, None) * np.clip(t[:, 3] - t[:, 1], 0, None)
    return i / np.maximum(area(a) + area(b) - i, 1e-9)


def _run_shared(branches, feats):
    """Integer logits of every branch setting; settings with the same hidden layers run them once."""
    out, hidden = {}, {}
    for (b, bc), br in branches.items():
        key = (b.w, b.a, b.a_in, b.index, b.wide, bc)
        if key not in hidden:
            hidden[key] = br.hidden(feats)
        out[b, bc] = br.logits(hidden[key])
    return out


DET = np.dtype([("image", "i4"), ("box", "f4", 4), ("score", "f4"), ("cls", "u1")])
BLOCK = 100
_job = {}


def _worker(k, workers):
    from y8head.onnx_model import FloatReference

    ds, box, cls, pairs, opt, folder = (_job[n] for n in ("ds", "box", "cls", "pairs", "opt", "folder"))
    ref = FloatReference(ROOT / "data" / "yolov8n.pt", threads=1)
    calib = Calibration.load(RESULTS / "calibration.json")
    # settings that differ only in the decoder share their convolutions
    make = lambda br, settings: {k: build_branch(br, k[0], calib, correct_bias=k[1])
                                 for k in dict.fromkeys((s.bits, s.bc) for s in settings if s.bits is not None)}
    bb, cb = make("box", box.values()), make("cls", cls.values())
    thr = np.array([ev.logit(c) for c in CONF_GRID], np.float32)
    blocks = range(0, len(ds.images), BLOCK)
    for number, first in enumerate(blocks):
        done = folder / f"{number:04d}.npz"
        if number % workers != k or done.exists():
            continue
        t0, dets, err, cand, work = time.time(), [[] for _ in pairs], {n: [] for n in box}, {n: [] for n in cls}, []
        for i in range(first, min(first + BLOCK, len(ds.images))):
            im, r, left, top, hw = data.read_image(ds.images[i])
            feats = ref.features(data.to_input(im))
            fb, fc = ref.head(feats)
            fb, fc = np.concatenate(fb), np.concatenate(fc)
            z = _run_shared(bb, feats)
            boxes = {}
            for n, b in box.items():
                key = (b.bits, b.bc)
                d = core.dfl_float(fb) if b.bits is None else (
                    decode_int(z[key], bb[key], b.dec) if b.dec is not None else core.dfl_float(bb[key].to_float(z[key])))
                boxes[n] = ev.dist_to_box(d)
            zc = _run_shared(cb, feats)
            logits = {n: fc if c.bits is None else cb[c.bits, c.bc].to_float(zc[c.bits, c.bc]) for n, c in cls.items()}
            # box error on the cells that the floating-point detector keeps at confidence 0.25
            ref_box = ev.dist_to_box(core.dfl_float(fb))
            cell, c_, s_ = core.candidates(fc if opt["classes"] is None else fc[:, opt["classes"]], ev.logit(0.25), False)
            keep, _ = core.nms(ref_box[cell], s_, c_, 0.7, 300)
            cell = cell[keep]
            if len(cell):
                scale = np.digitize(cell, [6400, 8000])
                for n in box:
                    e = np.abs(boxes[n][cell] - ref_box[cell])
                    err[n].append(np.column_stack([scale, _iou_pairs(boxes[n][cell], ref_box[cell]), e.mean(1), e.max(1)]).astype(np.float32))
            for n in cls:
                z_ = logits[n] if opt["classes"] is None else logits[n][:, opt["classes"]]
                best = z_.max(1)
                cand[n].append([(z_ > t).sum() for t in thr] + [(best > t).sum() for t in thr])
            work.append([])
            for j, (b, c) in enumerate(pairs):
                q = ev.detect(boxes[b], logits[c], conf=opt["conf"], multi=opt["multi"], classes=opt["classes"], topk=opt["topk"], pairs=True)
                d = np.empty(len(q[1]), DET)
                d["image"], d["box"], d["score"], d["cls"] = i, ev.to_image(q[0], r, left, top, hw), q[1], q[2]
                dets[j].append(d)
                work[-1].append((q[3], q[4]))
        dets = [np.concatenate(d) for d in dets]
        np.save(folder / f"{number:04d}.npy", np.concatenate(dets))
        part = folder / f"{number:04d}.{k}.part"
        with open(part, "wb") as f:
            np.savez(f, start=np.cumsum([0] + [len(d) for d in dets]), work=np.array(work), **{f"cand_{n}": np.array(v) for n, v in cand.items()},
                     **{f"err_{n}": np.concatenate(v) if v else np.zeros((0, 4), np.float32) for n, v in err.items()})
        part.rename(done)                      # the block counts as finished from here on
        if opt["log"]:
            print(f"  block {number + 1} of {len(blocks)}, {(time.time() - t0) / len(work):.2f} s per image on one core", flush=True)


def run(ds, box, cls, pairs, conf=0.001, multi=True, topk=None, workers=2, log=True):
    """box, cls: {name: setting}; pairs: [(box name, class name)].

    Returns (one AP record per pair, {box name: errors}, {class name: mean candidate counts}, [mean (candidates, NMS pairs)]).
    """
    classes = None if len(ds.classes) == 80 else ds.classes
    opt = dict(conf=conf, multi=multi, topk=topk, classes=classes, log=log)
    what = repr(([p.name for p in ds.images], sorted(box.items(), key=str), sorted(cls.items(), key=str), pairs, conf, multi, topk, BLOCK))
    folder = ROOT / "build" / "studies" / hashlib.sha256(what.encode()).hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    _job.update(ds=ds, box=box, cls=cls, pairs=pairs, opt=opt, folder=folder)
    ps = [mp.get_context("fork").Process(target=_worker, args=(k, workers)) for k in range(workers)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    blocks = range((len(ds.images) + BLOCK - 1) // BLOCK)
    missing = [b for b in blocks if not (folder / f"{b:04d}.npz").exists()]
    if missing:
        raise RuntimeError(f"blocks {missing} are missing, start the study again")
    meta = [dict(np.load(folder / f"{b:04d}.npz")) for b in blocks]
    dets = [np.load(folder / f"{b:04d}.npy", mmap_mode="r") for b in blocks]
    aps = []
    for j in range(len(pairs)):
        q = np.concatenate([np.asarray(d[m["start"][j]:m["start"][j + 1]]) for d, m in zip(dets, meta)])
        d = ev.Detections()
        d.parts = [(q["image"].copy(), q["box"].copy(), q["score"].copy(), q["cls"].astype(np.int32))]
        aps.append(ev.average_precision(d, ds.gt, ds.classes, len(ds.images)))
    err = {n: np.concatenate([m[f"err_{n}"] for m in meta]) for n in box}
    cand = {n: np.concatenate([m[f"cand_{n}"] for m in meta]).mean(0) for n in cls}
    work = np.concatenate([m["work"] for m in meta]).mean(0)
    del dets
    return aps, err, cand, work


def forget(ds_folder=ROOT / "build" / "studies"):
    """Removes the blocks of all studies (about 3 GB for COCO val2017)."""
    shutil.rmtree(ds_folder, ignore_errors=True)


def error_summary(e):
    """Agreement of the quantised boxes with the floating-point ones, on the same cells."""
    if not len(e):
        return {}
    q = lambda v, p: float(np.percentile(v, p))
    return dict(n=int(len(e)), mean_iou=float(e[:, 1].mean()), p05_iou=q(e[:, 1], 5), below_90=float((e[:, 1] < 0.9).mean()),
                below_95=float((e[:, 1] < 0.95).mean()), mean_px=float(e[:, 2].mean()), p95_px=q(e[:, 3], 95),
                per_scale=[dict(n=int((e[:, 0] == s).sum()), mean_iou=float(e[e[:, 0] == s, 1].mean()),
                                mean_px=float(e[e[:, 0] == s, 2].mean())) for s in range(3) if (e[:, 0] == s).any()])


def save(name, obj):
    RESULTS.mkdir(exist_ok=True)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple, np.ndarray)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return None if not np.isfinite(o) else round(float(o), 6)
        if isinstance(o, np.integer):
            return int(o)
        return o

    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(clean(obj), indent=1) + "\n")
    print("wrote", path.relative_to(ROOT))
    return path
