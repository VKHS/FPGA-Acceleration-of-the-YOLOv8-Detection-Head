"""Post-training quantisation of the detection head, branch by branch.

Number formats
    activation   unsigned A bits, real = s * (q - z); z makes zero exact (SiLU reaches down to -0.278)
    weight       signed W bits, symmetric, one scale per output channel, |q| <= 2^(W-1)-1
    bias         int32, includes the zero-point term -z * sum(w), so that the MAC array multiplies q directly
    requantiser  (acc * mul + 2^(shift-1)) >> shift, mul in [2^15, 2^16): one 25x18 multiplier
    SiLU         a table of 2^I entries addressed by the requantised pre-activation
    logits       signed, power-of-two scale: box 2^-fl, class 2^-fs (one table and one threshold for all scales)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import core
from .graph import SCALES
from .weights import load_yolov8n

BRANCH_KEY = {"box": "cv2", "cls": "cv3"}
SILU_MIN = -0.27846455


# ---------------------------------------------------------------- precision of one branch
@dataclass(frozen=True)
class Bits:
    """Word lengths of one branch."""
    w: int = 8              # weights of the two 3x3 layers
    a: int = 8              # hidden activations
    ain: int | None = None  # input features (default: as a)
    wout: int | None = None  # weights of the 1x1 output layer (default: as w)
    lut: int | None = None  # address bits of the SiLU table (default: 11, wider when a > 8)
    out: int = 8            # logits
    out_frac: int | None = None  # fraction bits of the logits (default below)

    @property
    def a_in(self):
        return self.a if self.ain is None else self.ain

    @property
    def w_out(self):
        return self.w if self.wout is None else self.wout

    @property
    def index(self):
        return self.lut or (11 if self.a <= 8 else min(16, self.a + 3))

    @property
    def wide(self):
        """More than 8 bits anywhere: the C++ core then works on 16-bit operands."""
        return max(self.w, self.w_out, self.a, self.a_in) > 8


@dataclass(frozen=True)
class Decode:
    """Word lengths of the box decoder."""
    exp: int = 12   # bits of the exponential table
    frac: int = 4   # fraction bits of a distance, in grid cells


def default_frac(branch, out_bits):
    """Box logits cover +-32, class logits +-8."""
    return out_bits - 6 if branch == "box" else out_bits - 4


# ---------------------------------------------------------------- calibration
class Calibration:
    """Scales and moments of the head's tensors, measured on images that no evaluation uses."""

    def __init__(self, table):
        self.table = table

    def activation(self, tensor, bits):
        s, z = self.table[tensor]["grid"][str(bits)]
        return float(s), int(z)

    def moments(self, tensor):
        t = self.table[tensor]
        return np.array(t["mean"]), np.array(t["second"])

    def hi(self, tensor):
        return self.table[tensor]["max"]

    def save(self, path):
        Path(path).write_text(json.dumps(self.table, separators=(",", ":")))

    @staticmethod
    def load(path="results/calibration.json"):
        return Calibration(json.loads(Path(path).read_text()))


def _best_grid(sample, hi, bits):
    """Scale and zero point of least squared error on the sample, for a SiLU output in [SILU_MIN, hi]."""
    levels = 2**bits - 1
    best = None
    for f in np.concatenate([np.linspace(0.1, 1.0, 46), [1.05]]):
        s = (f * hi - SILU_MIN) / levels
        z = int(round(-SILU_MIN / s))
        q = np.clip(np.rint(sample / s) + z, 0, levels)
        e = float(np.mean((s * (q - z) - sample) ** 2))
        if best is None or e < best[0]:
            best = (e, s, z)
    return best[1], best[2]


def calibrate(reference, inputs, per_image=4096, seed=0, bits=range(3, 17)):
    """inputs: iterable of [3, 640, 640] arrays. Returns a Calibration."""
    rng = np.random.default_rng(seed)
    acc = {}
    for x in inputs:
        feats = reference.features(x)
        taps = dict(zip(SCALES, feats))
        taps.update({k: v for k, v in reference.head(feats, taps=True).items()})
        for name, a in taps.items():
            d = acc.setdefault(name, dict(n=0, sum=0.0, sq=0.0, max=-np.inf, min=np.inf, sample=[]))
            f = a.reshape(-1, a.shape[-1]).astype(np.float64)
            d["n"] += len(f)
            d["sum"] = d["sum"] + f.sum(0)
            d["sq"] = d["sq"] + (f * f).sum(0)
            d["max"], d["min"] = max(d["max"], float(f.max())), min(d["min"], float(f.min()))
            d["sample"].append(rng.choice(f.ravel(), per_image, replace=False).astype(np.float32))
    table = {}
    for name, d in acc.items():
        t = dict(max=d["max"], min=d["min"], mean=np.round(d["sum"] / d["n"], 6).tolist(),
                 second=np.round(d["sq"] / d["n"], 6).tolist())
        if not name.endswith(".2"):  # tensors behind a SiLU
            s = np.concatenate(d["sample"])
            t["grid"] = {str(b): [round(float(v), 9) if i == 0 else v for i, v in enumerate(_best_grid(s, d["max"], b))]
                         for b in bits}
        table[name] = t
    return Calibration(table)


# ---------------------------------------------------------------- integer layers
@dataclass
class IntConv:
    weight: np.ndarray          # OHWI
    bias: np.ndarray
    mul: np.ndarray
    shift: np.ndarray
    zx: int
    lut: np.ndarray | None
    lut_bits: int
    out_bits: int
    stride: int = 1
    meta: dict = field(default_factory=dict)


def quantise_weight(w, bits, energy=None):
    """w: OHWI float. Per-channel symmetric grid of least (energy-weighted) squared error."""
    c = w.shape[0]
    top = 2 ** (bits - 1) - 1
    flat = w.reshape(c, -1).astype(np.float64)
    e = np.ones(w.shape[-1]) if energy is None else energy / energy.mean()
    ew = np.broadcast_to(e, w.shape[1:]).reshape(-1)
    peak = np.abs(flat).max(1)
    best_e, best_s = np.full(c, np.inf), peak / top
    for f in np.linspace(0.3, 1.0, 36):
        s = f * peak / top
        q = np.clip(np.rint(flat / s[:, None]), -top, top)
        err = (((q * s[:, None] - flat) ** 2) * ew).sum(1)
        better = err < best_e
        best_e, best_s = np.where(better, err, best_e), np.where(better, s, best_s)
    q = np.clip(np.rint(flat / best_s[:, None]), -top, top)
    return q.reshape(w.shape).astype(np.int32), best_s


def _multiplier(m):
    """Real factor -> (mul, shift) with mul in [2^15, 2^16)."""
    e = np.floor(np.log2(m)).astype(int)
    shift = 15 - e
    mul = np.rint(m * 2.0**shift).astype(np.int64)
    over = mul == 2**16
    mul[over], shift[over] = 2**15, shift[over] - 1
    return mul.astype(np.int32), shift.astype(np.int32)


def silu(x):
    return x / (1 + np.exp(-x))


def _offset(bits):
    """The 16-bit path stores q - 2^(A-1) when A > 8."""
    return 2 ** (bits - 1) if bits > 8 else 0


def make_layer(w_oihw, b, sx, zx, ain, wbits, *, mean=None, energy=None, hidden=None, out=None, correct_bias=True,
               wide=False):
    """Build one integer layer.

    hidden: (sy, zy, abits, index_bits) for a layer followed by SiLU; out: (bits, fraction bits) for a logit layer.
    mean: mean input per channel; the mean error of the rounded weights is folded into the bias.
    """
    w = w_oihw.transpose(0, 2, 3, 1)
    q, sw = quantise_weight(w, wbits, energy)
    bias = b.astype(np.float64).copy()
    if correct_bias and mean is not None:
        bias -= ((q * sw[:, None, None, None] - w).sum((1, 2)) * mean).sum(1)
    z = zx - _offset(ain)
    bq = np.rint(bias / (sw * sx)).astype(np.int64) - z * q.sum((1, 2, 3)).astype(np.int64)
    lut, lut_bits, out_bits = None, 0, 8
    if hidden:
        sy, zy, abits, lut_bits = hidden
        reach = max(8.0, sy * (2**abits - 1 - zy))
        s_idx = reach / 2 ** (lut_bits - 1)
        idx = np.arange(-(2 ** (lut_bits - 1)), 2 ** (lut_bits - 1)) * s_idx
        lut = np.clip(np.rint(silu(idx) / sy) + zy, 0, 2**abits - 1).astype(np.int64)
        lut = (lut - _offset(abits)).astype(np.int16) if wide else lut.astype(np.uint8)
        target = s_idx
    else:
        out_bits, frac = out
        target = 2.0**-frac
    mul, shift = _multiplier(sw * sx / target)
    dt = np.int16 if wide else np.int8
    return IntConv(np.ascontiguousarray(q, dt), bq.astype(np.int32), mul, shift, int(z), lut, lut_bits, out_bits,
                   meta=dict(sx=sx, sw=sw, target=target, wbits=wbits, ain=ain))


@dataclass
class IntBranch:
    """The three convolutions of one branch at the three scales."""
    name: str
    bits: Bits
    layers: list        # [scale][0..2] IntConv
    sx: list            # input scale and zero point per pyramid level
    zx: list
    frac: int           # fraction bits of the logits

    def quantise_input(self, feat, scale):
        b = self.bits.a_in
        q = np.clip(np.rint(feat / self.sx[scale]) + self.zx[scale], 0, 2**b - 1)
        return (q - _offset(b)).astype(np.int16) if self.bits.wide else q.astype(np.uint8)

    def hidden(self, feats):
        """Outputs of the second layer at the three scales (shared by settings that differ only in the last one)."""
        return [core.conv(core.conv(self.quantise_input(f, s), self.layers[s][0]), self.layers[s][1])
                for s, f in enumerate(feats)]

    def logits(self, hidden):
        out = [core.conv(x, self.layers[s][2]) for s, x in enumerate(hidden)]
        return np.concatenate([x.reshape(-1, x.shape[-1]) for x in out])

    def run(self, feats, taps=None, ranges=None, quantised=False):
        """feats: three HWC float maps (or integer ones). Returns [8400, channels] integer logits."""
        out = []
        for s, f in enumerate(feats):
            x = f if quantised else self.quantise_input(f, s)
            for l, layer in enumerate(self.layers[s]):
                if taps is not None:
                    taps[(s, l)] = x
                x = core.conv(x, layer, None if ranges is None else ranges[s][l])
            out.append(x.reshape(-1, x.shape[-1]))
        return np.concatenate(out)

    def to_float(self, z):
        return z.astype(np.float32) * np.float32(2.0**-self.frac)


_weights_cache = {}


def head_weights(path="data/yolov8n.pt"):
    if path not in _weights_cache:
        _weights_cache[path] = load_yolov8n(path)[0]
    return _weights_cache[path]


def build_branch(branch, bits: Bits, calib: Calibration, weights=None, correct_bias=True) -> IntBranch:
    weights = weights or head_weights()
    key = BRANCH_KEY[branch]
    layers, sxs, zxs = [], [], []
    frac = default_frac(branch, bits.out) if bits.out_frac is None else bits.out_frac
    for s, p in enumerate(SCALES):
        names = [f"model.22.{key}.{s}.{l}" for l in range(3)]
        sx, zx = calib.activation(p, bits.a_in)
        sxs.append(sx)
        zxs.append(zx)
        src, ain, row = p, bits.a_in, []
        for l, n in enumerate(names):
            w, b = weights[n]
            mean, second = calib.moments(src)
            if l < 2:
                sy, zy = calib.activation(n, bits.a)
                kw = dict(hidden=(sy, zy, bits.a, bits.index))
            else:
                kw = dict(out=(bits.out, frac))
            row.append(make_layer(w, b, sx, zx, ain, bits.w if l < 2 else bits.w_out, mean=mean, energy=second,
                                  correct_bias=correct_bias, wide=bits.wide, **kw))
            if l < 2:
                sx, zx, ain, src = sy, zy, bits.a, n
        layers.append(row)
    return IntBranch(branch, bits, layers, sxs, zxs, frac)


def exp_table(logit_bits, logit_frac, exp_bits):
    """Entry d holds round((2^E - 1) * exp(-d * 2^-frac)), d = max(z) - z_i."""
    d = np.arange(2**logit_bits)
    return np.rint((2**exp_bits - 1) * np.exp(-d * 2.0**-logit_frac)).astype(np.int32)


def decode_int(z, branch: IntBranch, dec: Decode):
    """Integer box logits -> distances in cells (float view of the fixed-point words)."""
    e = exp_table(branch.bits.out, branch.frac, dec.exp)
    return core.dfl_int(z, e, dec.frac).astype(np.float32) * np.float32(2.0**-dec.frac)


__all__ = ["Bits", "Decode", "Calibration", "IntBranch", "IntConv", "build_branch", "calibrate", "decode_int",
           "exp_table", "replace"]
