"""YOLOv8n on the PYNQ-Z2: the detection head, or all convolutions, in the logic (PL); the rest on the processor (PS).

    from y8pynq import Detector, letterbox, open_board
    board = open_board()                                 # loads overlay/y8head.bit, PYNQ reads the .hwh next to it
    det = Detector(board)                                # the 18 convolutions of the head in the logic
    det = Detector(board, logic="all")                   # all 63 convolutions in the logic
    frame, scale, left, top = letterbox(image)           # any RGB array -> 640 x 640 x 3 bytes
    boxes, scores, classes = det(frame)                  # corners in pixels of the frame
    print(det.ms)                                        # milliseconds of every step

Run setup_board.py once before. The classes, from the metal up:

    Board               bitstream, clock, data port, registers, memory. The only class that needs the pynq package;
                        sim/board.py offers the same members for the simulated overlay (Y8_SIMULATE=1).
    Channel             one direction of the DMA: address, shape, length, wait
    Accelerator         both channels and the engine behind them: reset, state, clock counter, one layer
    HeadAccelerator     the 18 layers of the detection head
    NetworkAccelerator  the 45 layers in front of them as well (y8network.py)
    Detector            a frame: pixels in, one of the two accelerators, NMS (C++ engine)

Memory and caches: the logic reads and writes the DRAM behind the back of the processor's caches. So the processor flushes
what it has written before the logic reads it, and invalidates what the logic has written before it reads that itself.
PYNQ 2.7 to 3.0 do this for a slice of a buffer, PYNQ 4.0 always for the whole buffer; the driver is right with both, and
fast with both because everything that the processor touches in a frame lies in buffers of its own.
"""
import ctypes
import math
import os
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
FILES = HERE / "files"                                   # written by setup_board.py: liby8ps.so, yolov8n_int8.bin, head_program.npz
FORMAT = 2                                               # of the program files; export_program.py notes it in them


def read_program(path):
    """A program file of export_program.py, if it fits this driver."""
    z = np.load(path)
    if "format" not in z.files or int(z["format"]) != FORMAT:
        raise RuntimeError(f"{path} is from another version of this repository: run python3 pynq/setup_board.py again")
    return z


def open_board(**options):
    """The board, or its simulation when the environment variable Y8_SIMULATE is set."""
    if os.environ.get("Y8_SIMULATE"):
        sys.path.insert(0, str(HERE.parent / "sim"))
        from board import Board as Simulated

        return Simulated(**options)
    return Board(**options)


class Board:
    """The overlay in the chip. `mhz` is the clock of the logic; the .hwh asks for 100."""
    simulated = False

    def __init__(self, bitfile=HERE.parent / "overlay" / "y8head.bit", mhz=None):
        try:
            from pynq import MMIO, Clocks, Overlay, allocate
        except ImportError as e:
            raise ImportError("This Python does not have the pynq package. On the board: sudo -i, then source /etc/profile.d/pynq_venv.sh, or use a "
                              "terminal of Jupyter. On a PC: run.py --simulate, or Y8_SIMULATE=1.") from e

        self.overlay = Overlay(str(bitfile))
        if mhz:
            Clocks.fclk0_mhz = mhz
        self.mhz = Clocks.fclk0_mhz
        # The logic uses the high-performance port 0 with 64 bits. Its width is a setting of the processing system that the
        # boot image has made, and loading an overlay does not touch it: bit 0 of two control registers means 32 bits.
        port = MMIO(0xF8008000, 0x1000)
        for control in (0x00, 0x14):                     # read side, write side
            port.write(control, port.read(control) & ~1)
        self.mmio = self.overlay.dma.mmio                # registers of the DMA
        self.allocate = allocate                         # physically contiguous memory


class Channel:
    """One direction of the DMA. Registers of AMD's AXI DMA in direct mode (PG021); overlay/rtl/y8_dma.v has the same ones.

    Writing the registers directly, instead of using pynq.lib.dma, keeps the number of cache operations under control: only
    the maps that the processor wrote are flushed, and only the words that it reads are invalidated.
    """
    CONTROL, STATUS, ADDRESS, LENGTH = 0x00, 0x04, 0x18, 0x28
    SHAPE = {0x00: 0x74, 0x30: 0x78}                                              # not in AMD's DMA

    def __init__(self, mmio, base):
        self.mmio, self.base = mmio, base

    def run(self):
        self.mmio.write(self.base + self.CONTROL, 1)

    def start(self, buffer, first_word, words, run=0, skip=0):
        """`words` words from `first_word` on; with a shape, `run` of them at a time and then `skip` places further."""
        self.mmio.write(self.base + self.ADDRESS, buffer.physical_address + 8 * first_word)
        if run:
            self.mmio.write(self.SHAPE[self.base], skip << 16 | run)              # holds for this transfer only
        self.mmio.write(self.base + self.LENGTH, 8 * words)                       # this write starts the transfer

    def wait(self, seconds=5.0):
        end = time.monotonic() + seconds
        while True:
            s = self.mmio.read(self.base + self.STATUS)
            if s & 0x70:
                raise RuntimeError(f"DMA error, status {s:#x}: {'packet longer than the buffer' if s & 0x10 else 'bad address'}")
            if s & 2:                                                             # idle: complete
                return
            if time.monotonic() > end:
                raise TimeoutError(f"the transfer did not end, status {s:#x}; Accelerator.status() tells more")

    def words(self):
        """What the receiving channel has written: the end of a packet ends a transfer early."""
        return self.mmio.read(self.base + self.LENGTH) // 8


class Span(NamedTuple):
    """Words of a buffer: `words` of them from `first` on; with a shape, `run` at a time and then `skip` places further."""
    buffer: np.ndarray
    first: int
    words: int
    run: int = 0
    skip: int = 0


class Accelerator:
    """The engine behind the two DMA channels: reset, state, clock counter, and one layer. What to compute is a program for it."""

    def __init__(self, board):
        self.board, self.mmio, self.mhz = board, board.mmio, board.mhz
        self.send, self.recv = Channel(self.mmio, 0x00), Channel(self.mmio, 0x30)
        self.own_dma = self.mmio.read(0x60) == 0x59384844                         # "Y8HD", overlay/rtl/y8_dma.v: can count clocks
        self.version = self.mmio.read(0x7C) if self.own_dma else 0                # 2: two-dimensional transfers
        self.clocks = self.ms = None
        self.reset()

    def buffer(self, words, content=None):
        """Memory that processor and logic share. After a flush the processor's cache holds nothing back."""
        b = self.board.allocate(shape=(int(words),), dtype=np.uint64)
        if content is not None:
            b[:] = content
        b.flush()
        return b

    def reset(self):
        """Back to the state after loading, also when a transfer hangs."""
        self.mmio.write(0x00, 4)
        end = time.monotonic() + 2
        while self.mmio.read(0x00) & 4:                                           # until the memory has answered every request
            if time.monotonic() > end:
                raise TimeoutError("the reset does not end: a request to the memory has no answer; load the overlay again")
        self.send.run()
        self.recv.run()

    def status(self):
        s = self.mmio.read(0x6C) if self.own_dma else 0
        phase = ("idle", "header", "parameters", "table", "weights", "prepare", "run", "drain", "end", "marks")
        return dict(phase=phase[s & 15] if s & 15 < 10 else s & 15, sending=bool(s & 16), receiving=bool(s & 32), words_to_head=s >> 8 & 127, words_to_memory=s >> 16 & 127)

    def layer(self, header, source, target):
        """One layer is three transfers: the receiver is started with room for the largest possible result, then the header
        (configuration, multipliers, table, weights) goes out, then the pixels. The end of the result ends the third
        transfer. Returns the number of words that have come."""
        self.recv.start(*target)
        self.send.start(*header)
        self.send.wait()
        if source.words:
            self.send.start(*source)
            self.send.wait()
        self.recv.wait()
        return self.recv.words()

    def clear_clocks(self):
        if self.own_dma:
            self.mmio.write(0x68, 0)

    def work(self):
        """Clocks in which a layer was in work, since clear_clocks. AMD's DMA has no such counter."""
        return self.mmio.read(0x68) if self.own_dma else 0

    def read_clocks(self):
        if self.own_dma:
            self.clocks = self.work()
            self.ms = self.clocks / self.mhz / 1e3


class HeadAccelerator(Accelerator):
    """The 18 layers of the detection head. Every buffer is allocated once.

    `size` is the width and height of the image; the program file holds the weights, which do not depend on it.
    `overflow` names the strides on which the last frame had more candidates than the list in the logic holds; the first ones
    in reading order are kept then. That happens with thresholds near zero only.
    """
    CANDIDATES = 1024                                                             # per scale, y8head/program.py

    def __init__(self, board, program=FILES / "head_program.npz", size=None):
        super().__init__(board)
        z = read_program(program)
        self.names, self.classes = [str(n) for n in z["names"]], [str(n) for n in z["classes"]]
        self.gated, self.layers, self.fraction, self.confidence = bool(z["gated"]), z["layers"].copy(), int(z["fraction"]), float(z["conf"])
        made_for = int(z["size"]) if "size" in z.files else 640
        self.size = size or made_for
        self.layers[:, 5] = self.layers[:, 5] * self.size // made_for             # width = height of the maps
        self.layers[:, 7] = self.layers[:, 7] * self.size // made_for * self.size // made_for
        self.start = np.concatenate([[0], np.cumsum(self.layers[:, 0])])
        self.header = self.buffer(len(z["words"]), set_extent(z["words"], self.start[:-1], self.layers[:, 5]))   # all headers, back to back
        self.features = self.inputs()                                             # P3, P4, P5: 8 channels per word
        self.maps = [self.buffer(int(self.layers[:, 7].max()) + 8) for _ in range(2)]    # a layer reads one and writes the other
        self.answer = self.buffer(2 * self.CANDIDATES + 8)                        # what the processor reads: records, trailers
        self.trace, self.overflow = [], []                                        # trace of the last frame: (layer, words sent, words that came, clocks)

    def inputs(self):
        first = [l for l in self.layers.tolist() if l[1] < 0 and not l[3]]        # the first class layer of every scale
        return [self.buffer(l[5] ** 2 * l[6]) for l in first]

    def set_confidence(self, conf):
        """Change the threshold: it is one 16-bit field in the headers of the three class layers."""
        if conf == self.confidence:
            return
        level = math.floor(math.log(conf / (1 - conf)) * 2.0 ** self.fraction)
        for i, l in enumerate(self.layers):
            if not l[3] and l[4] == 3:
                w = int(self.start[i]) + 1
                self.header[w] = np.uint64(int(self.header[w]) & ~0xFFFF | level & 0xFFFF)
        self.header.flush()
        self.confidence = conf

    def run(self):
        """The maps of the neck are in self.features. Returns the candidate records [n, 2] (gated program)."""
        for f in self.features:
            f.flush()
        return self.again()

    def again(self):
        """The head on the maps that are in memory already: another threshold, or another program."""
        self.trace = []
        self.clear_clocks()
        records = self.head()
        self.read_clocks()
        return records

    def head(self):
        records, skip, last, self.overflow = [], set(), None, []
        for i, (length, source, scale, is_box, pos, n, c1, _) in enumerate(self.layers.tolist()):
            if is_box and scale in skip:
                continue
            source = last if source >= 0 else Span(self.features[scale], 0, n * n * c1)
            read = self.gated and pos == 3                                        # by the processor, not by the next layer
            out = self.answer if read else self.maps[source.buffer is self.maps[0]]
            before = self.work()
            count = self.layer(Span(self.header, int(self.start[i]), length), source, Span(out, 0, len(out)))
            last = Span(out, 0, count)                                            # a compact map is as long as it came
            self.trace.append((self.names[i], source.words, count, self.work() - before))
            if read:
                out[:count].invalidate()                                          # only these words are read
                end = int(out[count - 1])                                         # how many candidates, and whether there were more
                if not is_box and end >> 16 & 1:
                    self.overflow.append(8 << scale)
                if not is_box and end & 0xFFFF == 0:
                    skip.add(scale)                                               # no candidate: no work for the box branch
                if is_box:
                    records.append(np.array(out[: count - 1]).reshape(-1, 2))
        return np.concatenate(records) if records else np.zeros((0, 2), np.uint64)


class Detector:
    """A complete frame. What the processor does is C++ (ps/), called through ctypes.

    logic   "head": the 18 convolutions of the detection head run in the logic, "all": all 63
    size    width and height of the frame, a multiple of 32: 640, or smaller and faster
    """

    def __init__(self, board=None, files=FILES, threads=2, logic="head", size=640):
        self.files, self.threads, self.logic, self.size, self.ms = Path(files), threads, logic, size, {}
        self.lib = ctypes.CDLL(str(self.files / "liby8ps.so"))
        self.lib.y8_open.restype = ctypes.c_void_p
        self._engine = None
        program = self.files / "head_program.npz"
        self.classes = [str(n) for n in read_program(program)["classes"]]
        self.head = None
        if board and logic == "all":
            from y8network import NetworkAccelerator

            self.head = NetworkAccelerator(board, self.lib, self.files, size)
        elif board:
            self.head = HeadAccelerator(board, program, size)
            assert [self.lib.y8_feature_bytes(self.engine, s) for s in range(3)] == [f.nbytes for f in self.head.features]

    @property
    def engine(self):
        """The engine of the processor, opened when it is needed: with logic="all" only for processor_only."""
        if self._engine is None:
            path = self.files / ("yolov8n_int8.bin" if self.size == 640 else f"yolov8n_int8_{self.size}.bin")
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing: python3 pynq/setup_board.py --sizes {self.size}")
            self._engine = ctypes.c_void_p(self.lib.y8_open(str(path).encode(), self.threads))
            if not self._engine or self.lib.y8_size(self._engine) != self.size:
                raise RuntimeError(f"cannot open the model file {path}")
        return self._engine

    # ------------------------------------------------------------------ the steps
    def backbone_and_neck(self, rgb):
        """Processor: 45 convolutions on two cores. The three feature maps go straight into the buffers of the DMA."""
        self.lib.y8_features(self.engine, _ptr(rgb), *map(_ptr, self.head.features))

    def head_in_logic(self):
        """Logic: 18 convolutions, class threshold, box decoder. What comes back are the candidates, 16 bytes each."""
        return self.head.run()

    def nms(self, records, iou, max_det):
        """Processor: overlapping boxes of one class are removed."""
        records = np.ascontiguousarray(records, np.uint64)
        out = np.zeros((max_det, 6), np.float32)
        n = self.lib.y8_records(_ptr(records), len(records), ctypes.c_float(iou), max_det, _ptr(out))
        return out[:n, :4], out[:n, 4], out[:n, 5].astype(int)

    # ------------------------------------------------------------------ a frame
    def __call__(self, rgb, iou=0.7, max_det=300):
        rgb = np.ascontiguousarray(rgb, np.uint8)
        assert rgb.shape == (self.size, self.size, 3)
        t = [time.perf_counter()]
        if self.logic == "all":
            self.head.load(rgb)
            t.append(time.perf_counter())
            records = self.head.run()
        else:
            self.backbone_and_neck(rgb)
            t.append(time.perf_counter())
            records = self.head_in_logic()
        t.append(time.perf_counter())
        out = self.nms(records, iou, max_det)
        t.append(time.perf_counter())
        before, accelerator, after = np.diff(t) * 1e3
        if self.logic == "all":
            between = self.head.between_ms
            self.ms = {"pixels, PS": before, "all convolutions, PL": accelerator - between, "between them, PS": between, "NMS, PS": after}
        else:
            self.ms = {"backbone and neck, PS": before, "head, PL": accelerator, "NMS, PS": after}
        self.candidates = len(records)
        return out

    def processor_only(self, rgb, conf=0.25, iou=0.7, max_det=300):
        """The same detector without the logic: all 63 convolutions, decoding and NMS on the two Cortex-A9 cores."""
        rgb = np.ascontiguousarray(rgb, np.uint8)
        out = np.zeros((max_det, 6), np.float32)
        t = time.perf_counter()
        n = self.lib.y8_detect(self.engine, _ptr(rgb), ctypes.c_float(conf), ctypes.c_float(iou), max_det, _ptr(out))
        self.ms = {"everything, PS": (time.perf_counter() - t) * 1e3}
        return out[:n, :4], out[:n, 4], out[:n, 5].astype(int)


def _ptr(a, offset=0):
    return ctypes.c_void_p(a.ctypes.data + offset)


def set_extent(words, starts, n):
    """The headers for maps of n x n pixels: width and height, 10 bits each, are the lowest bits of a header's first word."""
    words, n = words.copy(), np.asarray(n, np.uint64)
    words[starts] = words[starts] >> np.uint64(20) << np.uint64(20) | n << np.uint64(10) | n
    return words


def letterbox(rgb, size=640, fill=114):
    """Longer side to `size`, centred on grey. Returns (frame, scale, left, top)."""
    h, w = rgb.shape[:2]
    r = size / max(h, w)
    nw, nh = round(w * r), round(h * r)
    if (nw, nh) != (w, h):
        try:
            import cv2                                                            # the same resize as the reference

            rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        except ImportError:
            from PIL import Image

            rgb = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR))
    out = np.full((size, size, 3), fill, np.uint8)
    left, top = (size - nw) // 2, (size - nh) // 2
    out[top:top + nh, left:left + nw] = rgb
    return out, r, left, top


def unletterbox(boxes, scale, left, top, height, width):
    """Corners in the frame -> corners in the photograph."""
    b = (boxes - np.array([left, top, left, top], np.float32)) / scale
    return np.clip(b, 0, [width, height, width, height])
