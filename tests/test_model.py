"""The model of the Cortex-A9 (ps/profile): what a loop costs must not depend on where the linker has put it."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ps" / "profile"))
from a9model import analyse, join, schedule

LOOP = ("vld1.8\t{d0-d1}, [r0 :64]!", "vld1.8\t{d2-d3}, [r1 :64]!", "vmull.s8\tq2, d0, d2", "vmlal.s8\tq2, d1, d3", "vpadal.s16\tq8, q2", "subs\tr3, r3, #1", "bne\t8000 <loop>")


def clocks(folder, start, blocks):
    """The loop at an address, and how often which blocks (first instruction, length) ran."""
    path = folder / "profile.txt"
    path.write_text("".join(f"T {start + 4 * at:x} {n} {count}\n" for (at, n), count in blocks.items()))
    r = analyse(path, {start + 4 * i: t for i, t in enumerate(LOOP)}, {}, {})
    assert r["instructions"] == sum(n * count for (_, n), count in blocks.items())
    return r["clocks"]


@pytest.mark.parametrize("before", range(1, len(LOOP)))
def test_a_page_does_not_change_the_cost(tmp_path, before):
    n = len(LOOP)
    assert clocks(tmp_path, 0x9000 - 4 * before, {(0, before): 1000, (before, n - before): 1000}) == clocks(tmp_path, 0x8000, {(0, n): 1000}) == 1000 * schedule(LOOP)


def test_only_what_a_page_has_cut_is_joined():
    n = len(LOOP)
    at = lambda start: {start + 4 * i: t for i, t in enumerate(LOOP)}
    apart = {(0x8000, 3): 10, (0x800C, n - 3): 10}                            # a jump goes into the middle: no page, no join
    assert join(apart, at(0x8000)) == apart
    entered = {(0x9000 - 12, 3): 10, (0x9000, n - 3): 25}                     # 15 times the rest was entered from somewhere else
    assert join(entered, at(0x9000 - 12)) == {(0x9000 - 12, n): 10, (0x9000, n - 3): 15}
    ends = {(0x9000 - 4 * n, n): 10, (0x9000, 1): 10}                         # the page ends behind a branch
    assert join(ends, at(0x9000 - 4 * n)) == ends
