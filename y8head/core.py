"""ctypes bindings of csrc/y8core.cpp. The library is compiled on first use with the system's g++."""
from __future__ import annotations

import ctypes as C
import hashlib
import os
import subprocess
import sysconfig
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "csrc" / "y8core.cpp"
FLAGS = ["-O3", "-march=native", "-fwrapv", "-fopenmp", "-shared", "-fPIC", "-std=c++17"]


def _build() -> C.CDLL:
    flags = list(FLAGS)
    if "avx512" in (Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""):
        flags.append("-mprefer-vector-width=512")
    tag = hashlib.sha256(SRC.read_bytes() + " ".join(flags).encode()).hexdigest()[:16]
    lib = Path(os.environ.get("Y8HEAD_CACHE", ROOT / "build")) / f"y8core-{tag}{sysconfig.get_config_var('SHLIB_SUFFIX') or '.so'}"
    if not lib.exists():
        lib.parent.mkdir(parents=True, exist_ok=True)
        tmp = lib.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["g++", *flags, str(SRC), "-o", str(tmp)], check=True)
        os.replace(tmp, lib)
    return C.CDLL(str(lib))


_lib = _build()


def _p(a, t):
    return None if a is None else a.ctypes.data_as(C.POINTER(t))


def conv(x, layer, minmax=None):
    """One integer convolution layer. x: HWC array; layer: see quant.IntConv. Returns an HWC array."""
    h, w, c1 = x.shape
    s = layer.stride
    ho, wo, c2 = (h + s - 1) // s, (w + s - 1) // s, layer.weight.shape[0]
    k = layer.weight.shape[1]
    amin = amax = None
    if minmax is not None:
        amin, amax = minmax
    x = np.ascontiguousarray(x)
    args = (h, w, c1, c2, k)
    b, m, sh = (_p(a, C.c_int32) for a in (layer.bias, layer.mul, layer.shift))
    mm = (_p(amin, C.c_int32), _p(amax, C.c_int32))
    if x.dtype == np.uint8:
        wt = _p(layer.weight, C.c_int8)
        if layer.lut is not None:
            y = np.empty((ho, wo, c2), np.uint8)
            _lib.y8_conv_u8(*args, s, _p(x, C.c_uint8), layer.zx, wt, b, m, sh, _p(layer.lut, C.c_uint8),
                            layer.lut_bits, _p(y, C.c_uint8), *mm)
        else:
            y = np.empty((ho, wo, c2), np.int16)
            _lib.y8_conv_u8_out(*args, _p(x, C.c_uint8), layer.zx, wt, b, m, sh, layer.out_bits, _p(y, C.c_int16), *mm)
    else:
        y = np.empty((ho, wo, c2), np.int16)
        _lib.y8_conv_i16(*args, _p(x, C.c_int16), layer.zx, _p(layer.weight, C.c_int16), b, m, sh,
                         _p(layer.lut, C.c_int16), layer.lut_bits, layer.out_bits, _p(y, C.c_int16), *mm)
    return y


def dfl_int(z, elut, frac):
    """z: [n, 64] integer box logits. Returns [n, 4] distances in units of 2^-frac cells."""
    z = np.ascontiguousarray(z, np.int16)
    elut = np.ascontiguousarray(elut, np.int32)
    d = np.empty((len(z), 4), np.int32)
    _lib.y8_dfl_int(len(z), _p(z, C.c_int16), _p(elut, C.c_int32), len(elut), int(frac), _p(d, C.c_int32))
    return d


def dfl_float(z):
    z = np.ascontiguousarray(z, np.float32)
    d = np.empty((len(z), 4), np.float32)
    _lib.y8_dfl_float(len(z), _p(z, C.c_float), _p(d, C.c_float))
    return d


def candidates(logit, thr, multi=True, cap=400000):
    """Cells and classes whose logit exceeds thr: (cell, class, logit)."""
    logit = np.ascontiguousarray(logit, np.float32)
    cell, cls, sc = np.empty(cap, np.int32), np.empty(cap, np.int32), np.empty(cap, np.float32)
    n = _lib.y8_candidates(*logit.shape, _p(logit, C.c_float), C.c_float(thr), int(multi), cap,
                           _p(cell, C.c_int32), _p(cls, C.c_int32), _p(sc, C.c_float))
    return cell[:n].copy(), cls[:n].copy(), sc[:n].copy()


def nms(box, score, cls, iou=0.7, max_det=300, max_in=30000):
    """Greedy per-class NMS: (indices kept in descending score order, box pairs compared)."""
    box = np.ascontiguousarray(box, np.float32)
    score = np.ascontiguousarray(score, np.float32)
    cls = np.ascontiguousarray(cls, np.int32)
    keep, pairs = np.empty(max(max_det, 1), np.int32), C.c_int64(0)
    n = _lib.y8_nms(len(score), _p(box, C.c_float), _p(score, C.c_float), _p(cls, C.c_int32), C.c_float(iou),
                    int(max_det), int(max_in), _p(keep, C.c_int32), C.byref(pairs))
    return keep[:n].copy(), pairs.value


def match(det_ptr, gt_ptr, group_cls, db, gb, garea, gcrowd, gignore, thr, arng, max_det, nc):
    nd, nt, na = len(db), len(thr), len(arng)
    flag = np.zeros(nt * na * nd, np.uint8)
    npos = np.zeros(nc * na, np.int64)
    a = np.ascontiguousarray
    det_ptr, gt_ptr, group_cls = a(det_ptr, np.int64), a(gt_ptr, np.int64), a(group_cls, np.int32)
    db, gb, garea = a(db, np.float32), a(gb, np.float32), a(garea, np.float64)
    gcrowd, gignore = a(gcrowd, np.uint8), a(gignore, np.uint8)
    thr, arng = a(thr, np.float64), a(arng, np.float64)
    _lib.y8_match(len(group_cls), _p(det_ptr, C.c_int64), _p(gt_ptr, C.c_int64), _p(group_cls, C.c_int32),
                  _p(db, C.c_float), _p(gb, C.c_float), _p(garea, C.c_double), _p(gcrowd, C.c_uint8),
                  _p(gignore, C.c_uint8), nt, _p(thr, C.c_double), na, _p(arng, C.c_double), int(max_det),
                  _p(flag, C.c_uint8), C.c_int64(nd), _p(npos, C.c_int64))
    return flag.reshape(nt, na, nd), npos.reshape(nc, na)


_lib.y8_run_clocks.restype = C.c_int64


def run_clocks(w, h, ci, co, k1=False, s2=False, gate=None, present=None):
    """Clocks of one layer in the accelerator's RUN state, and those without a MAC step."""
    idle = C.c_int64(0)
    g = None if gate is None else np.ascontiguousarray(gate, np.uint8).reshape(-1)
    q = None if present is None else np.ascontiguousarray(present, np.uint8).reshape(-1)
    t = _lib.y8_run_clocks(int(w), int(h), int(ci), int(co), int(k1), int(s2), _p(g, C.c_uint8), _p(q, C.c_uint8), C.byref(idle))
    return t, idle.value
