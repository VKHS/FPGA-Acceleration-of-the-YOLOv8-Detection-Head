"""The smoke test has to pass on a good board, and to stop at the right step on a bad one. No download, simulated overlay."""
import shutil
import sys

import numpy as np
import pytest
from vectors import ROOT

sys.path.insert(0, str(ROOT / "pynq"))
pytestmark = pytest.mark.skipif(not shutil.which("verilator"), reason="verilator is not installed")


def result(board):
    import smoke

    return smoke.run(smoke.Session(board, hardware=True), show=lambda line: None)


@pytest.mark.parametrize("options", [{}, dict(latency=150, duty=0.5, poll=41, seed=3), dict(whole_buffers=True)], ids=["prompt", "slow memory", "PYNQ 4"])
def test_a_good_board_passes(options):
    from board import Board

    board = Board(**options)
    steps = result(board)
    assert len(steps) == 9 and all(ok for _, ok, _, _ in steps), steps[-1]
    assert board.counters()["errors"] == 0 and board.close() == 0


class Faulty:
    """The registers of a good board, with one thing wrong."""

    def __init__(self, mmio, read=None, write=None):
        self.mmio, self._read, self._write = mmio, read or (lambda a, v: v), write or (lambda a, v: v)

    def read(self, offset):
        return self._read(offset, self.mmio.read(offset))

    def write(self, offset, value):
        self.mmio.write(offset, self._write(offset, int(value)))


FAULTS = {
    "another overlay in the chip": ("bitstream", dict(read=lambda a, v: 0 if a == 0x60 else v)),
    "data line 7 of the register port is stuck": ("registers", dict(read=lambda a, v: v | 0x80 if a == 0x80 else v)),
    "the reset never releases the channels": ("reset", dict(write=lambda a, v: 0 if a in (0x00, 0x30) and v == 1 else v)),
    "transfers begin eight bytes too late": ("memory", dict(write=lambda a, v: v + 8 if a == 0x18 else v)),
    "the DMA ignores the gaps": ("strides", dict(write=lambda a, v: 0 if a in (0x74, 0x78) else v)),
    "errors are not reported": ("errors", dict(read=lambda a, v: (v & ~0x70 | 2) if a == 0x34 else v)),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_bad_board_stops_at_the_right_step(fault):
    from board import Board

    step, change = FAULTS[fault]
    board = Board()
    board.mmio = Faulty(board, **change)
    steps = result(board)
    assert steps[-1][:2] == (step, False), steps[-1]
    assert all(ok for _, ok, _, _ in steps[:-1])


def test_a_clock_that_stands_still():
    from board import Board

    board = Board()
    stuck = board.read(0x64)
    board.mmio = Faulty(board, read=lambda a, v: stuck if a == 0x64 else v)
    assert result(board)[-1][:2] == ("clock", False)


@pytest.mark.parametrize("mhz, passes", [(100, True), (50, False)])
def test_the_branches_of_a_real_board(mhz, passes, tmp_path):
    """The simulation shortens some steps. Here the overlay claims to be a real one: 2 MB through the memory, the clock against the time."""
    import time

    from board import Board

    import smoke

    class Real(Board):
        simulated = False

        def read(self, offset):
            value = super().read(offset)
            return int(time.perf_counter() * mhz * 1e6) & 0xFFFFFFFF if offset == 0x64 else value

    session = smoke.Session(Real(), hardware=True)
    steps = smoke.run(session, show=lambda line: None)
    text = smoke.report(session, steps, tmp_path).read_text()
    assert session.area == 512 and text.startswith("# Smoke test, PYNQ-Z2")
    if passes:
        assert text.count("| ok |") == 9 and "FAILED" not in text, steps[-1]
    else:
        assert steps[-1][:2] == ("clock", False) and "50.0" in steps[-1][2]


def test_a_weak_arithmetic_unit():
    """One bit of one weight flips on its way into the chip, as it would with a clock that is too fast."""
    from board import Board

    import smoke

    board, make, packets = Board(), Board.allocate, []

    def allocate(shape, dtype=np.uint64, **_):
        b = make(board, shape, dtype)
        plain = b.flush
        if len(b) == 2 + 8 + 256 + 72:                           # packets with 72 words of weights
            packets.append(b)

        def flush():
            plain()
            if len(packets) == 2 and b is packets[1]:            # the first copied words, the second is the 3 x 3 layer
                b.memory.dram[8 * (2 + 8 + 256 + 9)] ^= 2
        b.flush = flush
        return b

    board.allocate = allocate
    steps = smoke.run(smoke.Session(board, hardware=True), show=lambda line: None)
    assert steps[-1][:2] == ("one layer", False), steps[-1]


def test_a_forgotten_flush_is_an_error():
    """The simulated board has caches: a transfer over lines that were not flushed is refused, old data stay visible."""
    from board import Board

    board = Board()
    b = board.allocate(shape=(64,), dtype=np.uint64)
    b[:] = 5
    with pytest.raises(RuntimeError, match="not flushed"):
        board.write(0x18, b.physical_address)
        board.write(0x28, 8 * 64)
    b.flush()
    b.memory.dram[:] = 7                                         # the logic writes
    assert b[0] == 5                                             # the processor does not see it yet
    b.invalidate()
    assert b[0] == 0x0707070707070707


def test_the_faults_still_fit(tmp_path):
    """sim/mutants.py changes the Verilog by its text. After an edit of the Verilog every place must still be there, exactly once."""
    import json

    from mutants import FAULTS, faulty_sources

    good = {p.name: p.read_text() for p in faulty_sources(None, tmp_path / "good")[0]}
    for i, (name, _, before, after) in enumerate(FAULTS):
        sources, _ = faulty_sources((name, before, after), tmp_path / str(i))
        assert [p.stem for p in sources if p.read_text() != good[p.name]] == [name]
    found = json.loads((ROOT / "results" / "mutants.json").read_text())
    assert [(r["file"], r["fault"]) for r in found] == [f[:2] for f in FAULTS], "results/mutants.json is from another list: run sim/mutants.py"
