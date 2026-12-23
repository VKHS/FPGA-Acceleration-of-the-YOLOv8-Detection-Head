"""A complete head on a 128 x 128 input with random weights: C version and RTL against the integer reference.

No download is needed. Both programs see all 18 layers in the gated and in the dense mode, and every word is compared.
"""
import shutil
import subprocess

import numpy as np
import pytest
from random_head import SIZE, RandomHead
from vectors import ROOT, Bits, Calibration, build_branch, frame_layers, write_file

from y8head.perf import head_clocks


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    """Test vectors: (gated layers, masks), (dense layers, None)."""
    head = RandomHead(tmp_path_factory.mktemp("head") / "program.npz")
    gated, maps, rec = frame_layers(head.features, head.box, head.cls, conf=head.thresholds[0], size=SIZE)
    assert 5 < len(rec) < 80
    logits = np.sort(np.concatenate([maps[f"P{k}.cls3"].reshape(-1, 80)[maps[f"P{k}.M"].reshape(-1)] for k in (3, 4, 5)]))
    assert (logits[:, -1] == logits[:, -2]).mean() > 0.5          # two classes share the best score: the lower one has to win
    dense_box = build_branch("box", Bits(out=8), Calibration.load(ROOT / "results" / "calibration.json"), head.weights)
    dense, _, _ = frame_layers(head.features, dense_box, head.cls, gated=False, size=SIZE)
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
