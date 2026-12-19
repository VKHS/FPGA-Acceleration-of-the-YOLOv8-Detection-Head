"""A simulated PYNQ-Z2 for the board driver: DRAM, registers and the overlay's Verilog behind the PS7 block.

    board = Board()                          # compiles tb/tb_overlay.cpp with Verilator
    head = HeadAccelerator(board)

`allocate` and `mmio` behave like pynq.allocate and pynq.MMIO as far as pynq/y8pynq.py uses them. Processor and logic share the
DRAM: it is a file that this process and the simulator map into memory.
"""
import mmap
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE, REGISTERS = 0x10000000, 0x40400000


def compile_overlay(sources=None, name="overlay", defines=()):
    """Verilator model of the overlay with the PS7 block replaced by tb/ps7_model.v."""
    out = ROOT / "build" / "rtl" / name
    exe = out / "tb_overlay"
    sources = [str(p) for p in sources or [*sorted((ROOT / "rtl").glob("*.v")), *sorted((ROOT / "overlay" / "rtl").glob("*.v"))]]
    bench = [str(ROOT / "tb" / "ps7_model.v"), str(ROOT / "tb" / "tb_overlay.cpp")]
    if not exe.exists() or exe.stat().st_mtime < max(Path(p).stat().st_mtime for p in sources + bench):
        out.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["verilator", "--cc", "--exe", "--build", "-j", "2", "-O3", "-CFLAGS", "-O3 -march=native -std=c++17", "--x-assign", "fast",
                            "--x-initial", "fast", "--noassert", "-Wno-fatal", "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC", "-Wno-BLKSEQ", "-Wno-DECLFILENAME",
                            "-Wno-SELRANGE", *defines, "--Mdir", str(out), "--top-module", "y8_overlay", *sources, *bench, "-o", "tb_overlay"],
                           capture_output=True, text=True, cwd=ROOT / "rtl")
        if r.returncode:
            raise RuntimeError("\n".join(l for l in (r.stdout + r.stderr).splitlines() if "rror" in l)[:3000])
    return exe


class Buffer(np.ndarray):
    """As pynq.buffer.PynqBuffer: an array that knows its physical address. The simulation has no caches."""

    def flush(self): pass

    def invalidate(self): pass


class Board:
    simulated, mhz = True, 100

    def __init__(self, megabytes=8, exe=None, **options):
        file = ROOT / "build" / f"dram_{os.getpid()}_{id(self):x}.bin"
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(b"")
        os.truncate(file, megabytes << 20)
        with open(file, "r+b") as f:
            self.dram = np.frombuffer(mmap.mmap(f.fileno(), 0), np.uint8)
        self.next = 0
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
        self._ask(0, 1, REGISTERS + offset, int(value) & 0xFFFFFFFF)

    def read(self, offset):
        return self._ask(1, 2, REGISTERS + offset)[0]

    # as pynq.allocate
    def allocate(self, shape, dtype=np.uint64, **_):
        dtype = np.dtype(dtype)
        n = int(np.prod(shape)) * dtype.itemsize
        if self.next + n > len(self.dram):
            raise MemoryError("simulated DRAM is full")
        b = self.dram[self.next:self.next + n].view(dtype).reshape(shape).view(Buffer)
        b.physical_address = BASE + self.next
        self.next += (n + 4095) // 4096 * 4096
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
