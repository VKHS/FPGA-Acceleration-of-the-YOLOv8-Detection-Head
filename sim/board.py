"""A simulated PYNQ-Z2 for the board driver: DRAM, caches, registers and the overlay's Verilog behind the PS7 block.

    board = Board()                          # compiles tb/tb_overlay.cpp with Verilator
    head = HeadAccelerator(board)

`allocate` and `mmio` behave like pynq.allocate and pynq.MMIO as far as pynq/y8pynq.py uses them. The DRAM is a file that this
process and the simulator map into memory, but only the logic works in it directly. The processor sees every buffer through a
cache, and always the worst one that the hardware allows: what it reads stays old until `invalidate`, what it writes stays
invisible to the logic until `flush`, and both work on whole lines of 32 bytes. A transfer that touches lines which are not
flushed is an error. So a driver that forgets a cache operation fails here, and not only on the board.
"""
import mmap
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE, REGISTERS = 0x10000000, 0x40400000


def compile_overlay(sources=None, name="overlay", defines=(), force=False):
    """Verilator model of the overlay with the PS7 block replaced by tb/ps7_model.v."""
    out = ROOT / "build" / "rtl" / name
    exe = out / "tb_overlay"
    sources = [str(p) for p in sources or [*sorted((ROOT / "rtl").glob("*.v")), *sorted((ROOT / "overlay" / "rtl").glob("*.v"))]]
    bench = [str(ROOT / "tb" / "ps7_model.v"), str(ROOT / "tb" / "tb_overlay.cpp")]
    if force or not exe.exists() or exe.stat().st_mtime < max(Path(p).stat().st_mtime for p in sources + bench):
        out.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["verilator", "--cc", "--exe", "--build", "-j", "2", "-O3", "-CFLAGS", "-O3 -march=native -std=c++17", "--x-assign", "fast",
                            "--x-initial", "fast", "--noassert", "-Wno-fatal", "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC", "-Wno-BLKSEQ", "-Wno-DECLFILENAME",
                            "-Wno-SELRANGE", *defines, "--Mdir", str(out), "--top-module", "y8_overlay", *sources, *bench, "-o", "tb_overlay"],
                           capture_output=True, text=True, cwd=ROOT / "rtl")
        if r.returncode:
            raise RuntimeError("\n".join(l for l in (r.stdout + r.stderr).splitlines() if "rror" in l)[:3000])
    return exe


LINE = 32


class Memory:
    """One allocation: its bytes in the DRAM, and the processor's view of them."""

    def __init__(self, dram, address, whole):
        self.dram, self.address, self.whole = dram, address, whole
        self.cpu = np.array(dram)                       # what the processor sees
        self.known = np.array(dram)                     # the same after the last cache operation; a difference is a dirty line

    def lines(self, first, count):
        """The lines of a range, as rows of the three arrays. PYNQ 4.0 always takes the whole buffer."""
        a, b = (0, len(self.cpu)) if self.whole else (first // LINE * LINE, -(-(first + count) // LINE) * LINE)
        return (m[a:b].reshape(-1, LINE // 8, 8).view(np.uint64)[:, :, 0] for m in (self.cpu, self.known, self.dram))

    def dirty(self, first=0, count=None):
        cpu, known, _ = self.lines(first, len(self.cpu) if count is None else count)
        return (cpu != known).any(1)

    def flush(self, first, count):
        cpu, known, dram = self.lines(first, count)
        d = (cpu != known).any(1)
        dram[d] = known[d] = cpu[d]

    def invalidate(self, first, count):
        cpu, known, dram = self.lines(first, count)
        cpu[:] = known[:] = dram


class Buffer(np.ndarray):
    """As pynq.buffer.PynqBuffer: an array that knows its physical address, also as a slice."""

    def __array_finalize__(self, other):
        self.memory = getattr(other, "memory", None)

    @property
    def offset(self):
        at = self.__array_interface__["data"][0] - self.memory.cpu.ctypes.data
        assert 0 <= at and at + self.nbytes <= len(self.memory.cpu), "this array is a copy, not a part of the buffer"
        return at

    @property
    def physical_address(self):
        return self.memory.address + self.offset

    def flush(self):
        self.memory.flush(self.offset, self.nbytes)

    def invalidate(self):
        self.memory.invalidate(self.offset, self.nbytes)

    def in_memory(self):
        """The bytes in the DRAM, whatever the processor's cache says. Only for tests: a program on the board has no such view."""
        return self.memory.dram[self.offset:self.offset + self.nbytes]


class Board:
    """`whole_buffers`: cache operations as in PYNQ 4.0, on the whole buffer, instead of on the slice. Options for the memory:
    latency, duty, poll, seed (tb/tb_overlay.cpp)."""
    simulated, mhz = True, 100

    def __init__(self, megabytes=64, exe=None, whole_buffers=False, **options):
        file = ROOT / "build" / f"dram_{os.getpid()}_{id(self):x}.bin"
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(b"")
        os.truncate(file, megabytes << 20)
        with open(file, "r+b") as f:
            self.dram = np.frombuffer(mmap.mmap(f.fileno(), 0), np.uint8)
        self.next, self.memories, self.whole, self.transfer = 0, [], whole_buffers, {}
        args = [str(x) for k, v in options.items() for x in (f"--{k}", v)]
        self.p = subprocess.Popen([str(exe or compile_overlay()), str(file), hex(BASE), *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT / "rtl")
        self.mmio = self
        try:
            self.counters()                             # the first answer: the simulator has the file open
        finally:
            file.unlink()                               # the name can go, the memory stays until both processes end

    def _ask(self, replies, *words):
        self.p.stdin.write(np.array(words, np.uint64).tobytes())
        self.p.stdin.flush()
        if replies:
            raw = self.p.stdout.read(8 * replies)
            if len(raw) < 8 * replies:
                raise RuntimeError("the simulation stopped")
            return [int(v) for v in np.frombuffer(raw, np.uint64)]

    # as pynq.MMIO
    def write(self, offset, value):
        value = int(value) & 0xFFFFFFFF
        self.transfer[offset] = value
        for length, address, shape in ((0x28, 0x18, 0x74), (0x58, 0x48, 0x78)):
            if offset == length:                        # this write starts a transfer
                self._caches_are_clean(self.transfer.get(address, 0), value, self.transfer.pop(shape, 0))
        self._ask(0, 1, REGISTERS + offset, value)

    def _caches_are_clean(self, address, length, shape):
        run, skip = shape & 0xFFF, shape >> 16
        extent = length if not run else length + 8 * skip * ((length // 8 - 1) // run)
        for m in self.memories:
            a, b = max(address, m.address) - m.address, min(address + extent, m.address + len(m.cpu)) - m.address
            if a < b and (n := int(m.dirty(a, b - a).sum())):
                raise RuntimeError(f"a transfer touches {n} lines that the processor has written and not flushed")

    def read(self, offset):
        return self._ask(1, 2, REGISTERS + offset)[0]

    # as pynq.allocate
    def allocate(self, shape, dtype=np.uint64, **_):
        dtype = np.dtype(dtype)
        n = int(np.prod(shape)) * dtype.itemsize
        if self.next + n > len(self.dram):
            raise MemoryError("simulated DRAM is full")
        whole = (n + 4095) // 4096 * 4096
        m = Memory(self.dram[self.next:self.next + whole], BASE + self.next, self.whole)
        self.memories.append(m)
        self.next += whole
        b = m.cpu[:n].view(dtype).reshape(shape).view(Buffer)
        b.memory = m
        return b

    def run(self, clocks):
        self._ask(0, 3, clocks)

    def counters(self):
        """Clocks since the start, words read, words written, violations of the bus protocol."""
        return dict(zip(("clocks", "read", "written", "errors"), self._ask(4, 4)))

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            self.p.wait()
        return self.p.returncode

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
