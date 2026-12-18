"""The fixed-point identities that the hardware relies on."""
from pathlib import Path

import numpy as np

from y8head import core
from y8head.graph import conv_table, head_layers
from y8head.program import pack_weights, parse_records, record_words
from y8head.quant import _multiplier, exp_table

ROOT = Path(__file__).resolve().parents[1]


def split(p):
    """The two sums of a cascaded DSP pair: the low 17 bits, and the bits above plus the borrow."""
    low = ((p + 2**16) % 2**17) - 2**16
    return low, (p >> 17) + ((p >> 16) & 1)


def test_two_products_in_one_slice_exhaustive():
    """Every weight pair against every activation: 255 x 255 x 256 cases."""
    w0 = np.arange(-127, 128, dtype=np.int64)[:, None]
    x = np.arange(256, dtype=np.int64)[None, :]
    for w1 in range(-127, 128):
        low, high = split((w1 * 2**17 + w0) * x)
        assert (low == w0 * x).all() and (high == w1 * x).all()


def test_cascaded_pair_at_its_limits_and_at_random():
    edge = np.array([-127, -126, -1, 0, 1, 126, 127])
    xe = np.array([0, 1, 127, 128, 254, 255])
    g = np.array(np.meshgrid(edge, edge, edge, edge, xe, xe)).reshape(6, -1).astype(np.int64)
    rng = np.random.default_rng(1)
    r = np.concatenate([rng.integers(-127, 128, (4, 10**6)), rng.integers(0, 256, (2, 10**6))])
    for w0a, w1a, w0b, w1b, xa, xb in (g, r):
        ad, bd = w1a * 2**17 + w0a, w1b * 2**17 + w0b
        assert np.abs(ad).max() < 2**24 and np.abs(bd).max() < 2**24                # the 25-bit port
        low, high = split(ad * xa + bd * xb)
        assert (low == w0a * xa + w0b * xb).all() and (high == w1a * xa + w1b * xb).all()


def test_requantisation_is_rounding():
    """(acc * mul + half) >> shift is within half a step plus the error of a 16-bit multiplier."""
    rng = np.random.default_rng(2)
    real = 10 ** rng.uniform(-4.5, -0.4, 4000)
    mul, shift = _multiplier(real)
    assert mul.min() >= 2**15 and mul.max() < 2**16 and shift.min() >= 16
    acc = rng.integers(-(2**24), 2**24, 4000)
    acc = np.where(np.abs(acc * real) < 1023, acc, (1000 / real).astype(np.int64))
    got = (acc * mul.astype(np.int64) + (np.int64(1) << (shift - 1))) >> shift
    assert np.abs(got - acc * real).max() <= 0.5 + 1023 * 2**-16


def test_box_decoder_against_the_softmax():
    """Table, sums and division: the distance is the softmax mean within rounding, for logits of any shape."""
    rng = np.random.default_rng(3)
    z = np.clip(np.rint(rng.normal(0, rng.uniform(5, 120, (4000, 1)), (4000, 64))), -512, 511).astype(np.int16)
    q = core.dfl_int(z, exp_table(10, 4, 12), 6)
    e = np.exp((z.reshape(-1, 4, 16) - z.reshape(-1, 4, 16).max(-1, keepdims=True)) / 16.0)
    exact = (e * np.arange(16)).sum(-1) / e.sum(-1)
    err = np.abs(q / 64 - exact)
    assert err.max() < 1 / 128 + 0.013 and err.mean() < 1 / 200


def test_tables_of_the_rtl_and_the_c_version():
    t = exp_table(10, 4, 12)[:256]
    assert [int(v, 16) for v in (ROOT / "rtl/exp_table.hex").read_text().split()] == t.tolist()
    inc = (ROOT / "hls/include/y8hls/exp_table.inc").read_text()
    body = "".join(l.split("//")[0] for l in inc.splitlines())
    assert [int(v) for v in body.replace("{", ",").replace("}", ",").split(",") if v.strip().isdigit()] == t.tolist()
    assert exp_table(10, 4, 12)[256:].max() == 0            # larger differences may saturate


def test_records_survive_the_bus():
    rec = np.array([[-37, 12, 5000, 4100, -33, 79, 2, 19, 0], [0, 0, 8, 8, 127, 0, 0, 79, 79]])
    boxes, logit, cls = parse_records(record_words(rec), 6, 4)
    assert (boxes == rec[:, :4] / 8).all() and (logit == rec[:, 4] / 16).all() and (cls == rec[:, 5]).all()


def test_weight_layout():
    rng = np.random.default_rng(4)
    w = rng.integers(-127, 128, (10, 3, 3, 20)).astype(np.int8)
    p = pack_weights(w)                                      # [address, output, channel, position]
    assert p.shape == (3 * 3, 4, 8, 9) and p[1 * 3 + 2, 1, 3, 4] == w[5, 1, 1, 19] and (p[2 * 3 + 2, 2:] == 0).all()
    w = rng.integers(-127, 128, (8, 1, 1, 80)).astype(np.int8)
    p = pack_weights(w)
    assert p.shape == (2 * 2, 4, 8, 9) and p[1 * 2 + 1, 2, 7, 0] == w[6, 0, 0, 79] and p[0, 0, 5, 8] == w[0, 0, 0, 69]


def test_network_counts():
    t = conv_table(640)
    assert len(t) == 63 and sum(r["macs"] for r in t) == 4371456000
    assert sum(r["weights"] for r in t) + sum(r["c2"] for r in t) == 3151888
    h = head_layers(640)
    assert len(h) == 18 and sum(r["macs"] for r in h) == 1810636800 and sum(r["h_out"] ** 2 for r in h if r["pos"] == 3) == 2 * 8400
