"""A complete head on a 128 x 128 input with random weights: C version and RTL against the integer reference.

No download is needed. Both programs see all 18 layers in the gated and in the dense mode, and every word is compared.
"""
import shutil
import subprocess

import numpy as np
import pytest
from vectors import DECODE, ROOT, Bits, Calibration, build_branch, frame_layers, golden_head, write_file

from y8head.graph import BOX_CHANNELS, CLS_CHANNELS, HEAD_CHANNELS
from y8head.perf import head_clocks

SIZE = 128


def random_weights(seed):
    """Layers with the shapes of the real head; the scale keeps the activations alive and the class scores low."""
    rng, w = np.random.default_rng(seed), {}
    for key, c, out in (("cv2", BOX_CHANNELS, 64), ("cv3", CLS_CHANNELS, 80)):
        for s, c1 in enumerate(HEAD_CHANNELS):
            for l, (a, b, k) in enumerate(((c1, c, 3), (c, c, 3), (c, out, 1))):
                bias, gain = (-4.0, 1.0) if key == "cv3" and l == 2 else (0.1, 3.0)
                w[f"model.22.{key}.{s}.{l}"] = (rng.normal(0, gain / np.sqrt(a * k * k), (b, a, k, k)).astype(np.float32),
                                               rng.normal(bias, 0.3, b).astype(np.float32))
    return w


@pytest.fixture(scope="module")
def frames():
    """Test vectors: (gated layers, masks), (dense layers, None)."""
    w, cal, rng = random_weights(5), Calibration.load(ROOT / "results" / "calibration.json"), np.random.default_rng(6)
    feats = [np.maximum(rng.normal(0.2, 0.8, (SIZE // s, SIZE // s, c)), -0.27).astype(np.float32) for s, c in zip((8, 16, 32), HEAD_CHANNELS)]
    box, cls = build_branch("box", Bits(out=10), cal, w), build_branch("cls", Bits(), cal, w)
    maps, _ = golden_head([box.quantise_input(f, s) for s, f in enumerate(feats)], box, cls, DECODE, 0.5, SIZE)
    best = np.concatenate([m.reshape(-1, 80).max(1) for k, m in maps.items() if k.endswith("cls3")])
    logit = (np.sort(best)[-25] - 0.5) / 16                  # about 25 of the 336 cells become candidates
    conf = float(1 / (1 + np.exp(-logit)))
    gated, maps, rec = frame_layers(feats, box, cls, conf=conf, size=SIZE)
    assert 5 < len(rec) < 80
    dense, _, _ = frame_layers(feats, build_branch("box", Bits(out=8), cal, w), cls, gated=False, size=SIZE)
    return {"gated": (gated, [(maps[f"P{k}.M"], maps[f"P{k}.D"]) for k in (3, 4, 5)]), "dense": (dense, None)}


@pytest.mark.parametrize("mode", ["gated", "dense"])
def test_rtl(frames, mode):
    if not shutil.which("verilator"):
        pytest.skip("verilator is not installed")
    from test_rtl import compile_core, simulate

    layers, masks = frames[mode]
    exe = compile_core()
    ok, per, msg = simulate(exe, layers, vec=ROOT / "build" / f"unit_{mode}.bin")
    assert ok, msg
    model = head_clocks(masks, size=SIZE, per_layer=True)
    assert {t["name"]: t["clocks"] for t in per} == model    # the clock model is exact
    ok, _, msg = simulate(exe, layers, "--start", 100, "--duty", 0.6, "--stall", 0.4, vec=ROOT / "build" / f"unit_{mode}.bin")
    assert ok, msg                                           # a slow, irregular memory changes nothing but the time


@pytest.mark.parametrize("mode", ["gated", "dense"])
def test_c_version(frames, mode, tmp_path):
    from test_hls import compile_tb

    vec = tmp_path / "frame.bin"
    write_file(vec, frames[mode][0])
    exe = compile_tb("tb_head_checked", "-DY8_CHECK_WIDTHS")
    r = subprocess.run([str(exe), str(vec)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-400:] + r.stderr[-400:]
