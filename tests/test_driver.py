"""The board program with the simulated overlay: registers, DMA and accelerator behind the pins of the processing system. No download."""
import shutil

import numpy as np
import pytest
from test_accelerator import SIZE, random_weights
from vectors import DECODE, ROOT, Bits, Calibration, build_branch, golden_head, pixels, record_words

from y8head.graph import HEAD_CHANNELS

pytestmark = pytest.mark.skipif(not shutil.which("verilator"), reason="verilator is not installed")


@pytest.fixture(scope="module")
def board():
    from board import Board

    b = Board(latency=60, duty=0.8, poll=17, seed=5)
    yield b
    assert b.counters()["errors"] == 0                       # no violation of the bus protocol in all of this file
    assert b.close() == 0


def test_registers(board):
    from test_overlay import registers

    registers(board)


def test_head_through_the_driver(board, tmp_path):
    from export_program import export
    from test_overlay import recovery
    from y8pynq import HeadAccelerator

    w, cal, rng = random_weights(5), Calibration.load(ROOT / "results" / "calibration.json"), np.random.default_rng(8)
    feats = [np.maximum(rng.normal(0.2, 0.8, (SIZE // s, SIZE // s, c)), -0.27).astype(np.float32) for s, c in zip((8, 16, 32), HEAD_CHANNELS)]
    box, cls = build_branch("box", Bits(out=10), cal, w), build_branch("cls", Bits(), cal, w)
    maps = [box.quantise_input(f, s) for s, f in enumerate(feats)]
    logits, _ = golden_head(maps, box, cls, DECODE, 0.5, SIZE)
    best = np.sort(np.concatenate([m.reshape(-1, 80).max(1) for k, m in logits.items() if k.endswith("cls3")]))
    conf = [float(1 / (1 + np.exp(-(best[-n] - 0.5) / 16))) for n in (25, 60)]      # about 25 and 60 of the 336 cells
    export(tmp_path / "program.npz", conf[0], size=SIZE, weights=w, names=[str(i) for i in range(80)])
    head = HeadAccelerator(board, tmp_path / "program.npz")
    for b, m in zip(head.features, maps):
        b[:] = pixels(m).reshape(-1)
    for c in (conf[0], conf[1], conf[0]):
        head.set_confidence(c)
        _, rec = golden_head(maps, box, cls, DECODE, c, SIZE)
        assert len(rec) > 5 and np.array_equal(head.run().reshape(-1), record_words(rec))
    recovery(board, head)                                    # a receiver that is too short, then a reset
    assert np.array_equal(head.run().reshape(-1), record_words(rec))
    assert head.clocks > 100_000
