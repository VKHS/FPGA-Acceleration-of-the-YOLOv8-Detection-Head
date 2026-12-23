"""The board program with the simulated overlay: registers, DMA and accelerator behind the pins of the processing system. No download."""
import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not shutil.which("verilator"), reason="verilator is not installed")


@pytest.fixture(scope="module")
def board():
    from board import Board

    b = Board(latency=60, duty=0.8, poll=17, seed=5)
    yield b
    assert b.counters()["errors"] == 0                       # no violation of the bus protocol in all of this file
    assert b.close() == 0


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    import ctypes

    from setup_board import compile_engine

    return ctypes.CDLL(str(compile_engine(tmp_path_factory.mktemp("engine"))))


def test_registers(board):
    from test_overlay import registers

    registers(board)


def test_head_through_the_driver(board, tmp_path):
    from random_head import RandomHead
    from test_overlay import recovery, resets

    test = RandomHead(tmp_path / "program.npz")
    head, equal = test.check(board)
    assert equal
    recovery(board, head)                                    # a receiver that is too short, then a reset
    resets(board, head, 10, 3)                               # and resets at random moments of a layer
    assert np.array_equal(head.run().reshape(-1), test.expected(test.thresholds[0]))
    assert head.clocks > 100_000
    assert test.check_full_list(board)                       # more candidates than the list holds


@pytest.mark.parametrize("whole_buffers", [False, True])
@pytest.mark.parametrize("first, channels", [(16, 16), (32, 32)])
def test_neighbours_in_a_cache_line_survive(engine, whole_buffers, first, channels):
    """The processor writes some channels of a map whose other channels the logic has written, maybe in the same cache lines."""
    from board import Board
    from y8network import UPSAMPLE, NetworkAccelerator, View

    board, rng = Board(whole_buffers=whole_buffers), np.random.default_rng(4)
    a, b = (board.allocate(shape=(n * n * pitch // 8,)) for n, pitch in ((10, 64), (20, 96)))
    a.sum(), b.sum()                                         # the processor has seen the old contents
    for x in (a, b):                                         # then the logic writes new ones
        x.memory.dram[:] = rng.integers(0, 256, len(x.memory.dram), np.uint8)
    source, want = a.in_memory().reshape(10, 10, 64).copy(), b.in_memory().reshape(20, 20, 96).copy()
    want[:, :, first:first + channels] = source[:, :, 8:8 + channels].repeat(2, 0).repeat(2, 1)
    driver = NetworkAccelerator.__new__(NetworkAccelerator)
    driver.lib, driver.between_ms = engine, 0.0
    driver._between(UPSAMPLE, View(a, 0, 8, channels, 64, 10), View(b, 0, first, channels, 96, 20))
    assert np.array_equal(b.in_memory().reshape(20, 20, 96), want)


def test_old_program_files_are_refused(tmp_path):
    from y8pynq import FORMAT, read_program

    for name, more in (("none.npz", {}), ("old.npz", {"format": FORMAT - 1}), ("now.npz", {"format": FORMAT})):
        np.savez(tmp_path / name, words=np.zeros(3, np.uint64), **more)
    assert len(read_program(tmp_path / "now.npz")["words"]) == 3
    for name in ("none.npz", "old.npz"):
        with pytest.raises(RuntimeError, match="setup_board.py"):
            read_program(tmp_path / name)


def test_random_layers():
    """Any kernel, stride, width, height, number of channels, and strided views into wider maps."""
    from random_layers import run

    bad, words = run(60, seed=2)
    assert not bad and words > 30_000, bad


@pytest.mark.parametrize("unit", ["dsp", "requant", "box"])
def test_units(unit):
    """All operands of the packed multiplier, millions of random ones for the others."""
    from test_units import run

    ok, count, text = run(unit)
    assert ok and count > 1_000_000, text
