"""YOLOv8n on the PYNQ-Z2: backbone and neck on the processor (PS), head in the logic (PL), NMS on the processor.

    from y8pynq import Detector, letterbox, open_board
    board = open_board()                                 # loads overlay/y8head.bit, PYNQ reads the .hwh next to it
    det = Detector(board)
    frame, scale, left, top = letterbox(image)           # any RGB array -> 640 x 640 x 3 bytes
    boxes, scores, classes = det(frame)                  # corners in pixels of the frame
    print(det.ms)                                        # milliseconds of the three steps

Run setup_board.py once before. The four classes, from the metal up:

    Board            bitstream, clock, data port, registers, memory. The only class that needs the pynq package;
                     sim/board.py offers the same members for the simulated overlay (Y8_SIMULATE=1).
    Channel          one direction of the DMA: address, length, wait
    HeadAccelerator  the 18 layers of the detection head, each one a few DMA transfers
    Detector         a frame: backbone and neck (C++ engine), HeadAccelerator, NMS (C++ engine)
"""
import ctypes
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FILES = HERE / "files"                                   # written by setup_board.py: liby8ps.so, yolov8n_int8.bin, head_program.npz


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

    def __init__(self, mmio, base):
        self.mmio, self.base = mmio, base

    def run(self):
        self.mmio.write(self.base + self.CONTROL, 1)

    def start(self, buffer, first_word, words):
        self.mmio.write(self.base + self.ADDRESS, buffer.physical_address + 8 * first_word)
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
                raise TimeoutError(f"the transfer did not end, status {s:#x}; HeadAccelerator.status() tells more")

    def words(self):
        """What the receiving channel has written: the end of a packet ends a transfer early."""
        return self.mmio.read(self.base + self.LENGTH) // 8


class HeadAccelerator:
    """Runs the 18 layers of the head. Every buffer is allocated once.

    A layer is three transfers: the receiver is started with room for the largest possible result, then the header of the layer
    (configuration, multipliers, table, weights) goes out, then the pixels. The end of the result ends the third transfer.
    """

    def __init__(self, board, program=FILES / "head_program.npz"):
        z = np.load(program)
        self.names, self.classes = [str(n) for n in z["names"]], [str(n) for n in z["classes"]]
        self.gated, self.layers, self.fraction = bool(z["gated"]), z["layers"], int(z["fraction"])
        self.mmio, self.mhz = board.mmio, board.mhz
        self.send, self.recv = Channel(self.mmio, 0x00), Channel(self.mmio, 0x30)
        self.own_dma = self.mmio.read(0x60) == 0x59384844                         # overlay/rtl/y8_dma.v: can count clocks
        self.reset()
        buf = lambda words: board.allocate(shape=(int(words),), dtype=np.uint64)
        self.header = buf(len(z["words"]))                                        # all headers, back to back
        self.header[:] = z["words"]
        self.start = np.concatenate([[0], np.cumsum(self.layers[:, 0])])
        self.header.flush()
        first = [l for l in self.layers if l[1] < 0 and not l[3]]                 # the first class layer of every scale
        self.features = [buf(int(l[5]) ** 2 * int(l[6])) for l in first]          # P3, P4, P5: 8 channels per word
        self.maps = [buf(int(self.layers[:, 7].max()) + 8) for _ in range(2)]     # a layer reads one and writes the other
        for m in self.maps:
            m.flush()                                                             # the processor never writes them again
        self.clocks = self.ms = None

    def reset(self):
        """Back to the state after loading, also when a transfer hangs."""
        self.mmio.write(0x00, 4)
        while self.mmio.read(0x00) & 4:
            pass
        self.send.run()
        self.recv.run()

    def status(self):
        s = self.mmio.read(0x6C) if self.own_dma else 0
        phase = ("idle", "header", "parameters", "table", "weights", "prepare", "run", "drain", "end", "marks")
        return dict(phase=phase[s & 15] if s & 15 < 10 else s & 15, sending=bool(s & 16), receiving=bool(s & 32), words_to_head=s >> 8 & 127, words_to_memory=s >> 16 & 127)

    def set_confidence(self, conf):
        """Change the threshold: it is one 16-bit field in the headers of the three class layers."""
        level = math.floor(math.log(conf / (1 - conf)) * 2.0 ** self.fraction)
        for i, l in enumerate(self.layers):
            if not l[3] and l[4] == 3:
                w = int(self.start[i]) + 1
                self.header[w] = np.uint64(int(self.header[w]) & ~0xFFFF | level & 0xFFFF)
        self.header.flush()

    def _layer(self, i, source, words):
        """Header i, then `words` words of the map `source`. Returns (result buffer, words received)."""
        out = self.maps[source is self.maps[0]]
        self.recv.start(out, 0, len(out))
        self.send.start(self.header, int(self.start[i]), int(self.layers[i, 0]))
        self.send.wait()
        if words:
            self.send.start(source, 0, words)
            self.send.wait()
        self.recv.wait()
        return out, self.recv.words()

    def run(self):
        """The maps of the neck are in self.features. Returns the candidate records [n, 2] (gated program)."""
        records, skip, last, self.trace = [], set(), None, []
        for f in self.features:
            f.flush()
        if self.own_dma:
            self.mmio.write(0x68, 0)
        for i, (_, source, scale, is_box, pos, n, c1, _) in enumerate(self.layers):
            if is_box and scale in skip:
                continue
            src, words = last if source >= 0 else (self.features[scale], int(n) ** 2 * int(c1))
            last = self._layer(i, src, words)                                     # a compact map is as long as it came
            self.trace.append((self.names[i], words, last[1]))
            if self.gated and pos == 3:
                out, count = last
                out[:count].invalidate()                                          # only these words are read
                if not is_box and int(out[count - 1]) & 0xFFFF == 0:
                    skip.add(scale)                                               # no candidate: no work for the box branch
                if is_box:
                    records.append(np.array(out[: count - 1]).reshape(-1, 2))
        if self.own_dma:
            self.clocks = self.mmio.read(0x68)                                    # clocks in which a layer was in work
            self.ms = self.clocks / self.mhz / 1e3
        return np.concatenate(records) if records else np.zeros((0, 2), np.uint64)


class Detector:
    """A complete frame. The two steps on the processor are in the C++ engine (ps/), called through ctypes."""

    def __init__(self, board=None, files=FILES, threads=2):
        files = Path(files)
        self.lib = ctypes.CDLL(str(files / "liby8ps.so"))
        self.lib.y8_open.restype = ctypes.c_void_p
        self.engine = ctypes.c_void_p(self.lib.y8_open(str(files / "yolov8n_int8.bin").encode(), threads))
        if not self.engine:
            raise RuntimeError("cannot open the model file")
        self.size = self.lib.y8_size(self.engine)
        self.classes = [str(n) for n in np.load(files / "head_program.npz")["classes"]]
        self.ms = {}
        self.head = HeadAccelerator(board, files / "head_program.npz") if board else None
        if board:
            assert [self.lib.y8_feature_bytes(self.engine, s) for s in range(3)] == [f.nbytes for f in self.head.features]

    # ------------------------------------------------------------------ the three steps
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
        self.backbone_and_neck(rgb)
        t.append(time.perf_counter())
        records = self.head_in_logic()
        t.append(time.perf_counter())
        out = self.nms(records, iou, max_det)
        t.append(time.perf_counter())
        self.ms = dict(zip(("backbone and neck, PS", "head, PL", "NMS, PS"), np.diff(t) * 1e3))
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


def _ptr(a):
    return ctypes.c_void_p(a.ctypes.data)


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
