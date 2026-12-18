"""YOLOv8n on the PYNQ-Z2: backbone and neck on the processor, head in the logic, NMS on the processor.

    from pynq import Overlay, allocate
    from y8pynq import Detector
    ol = Overlay("y8head.bit")
    det = Detector("yolov8n_int8.bin", "head_program.npz", ol.dma.mmio, allocate)
    boxes, scores, classes = det(rgb)                     # rgb: 640 x 640 x 3 bytes, letterboxed

Only the main program at the end imports pynq, so the same code runs against the RTL simulation (sim/test_system.py).
"""
import ctypes
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class Channel:
    """One direction of the AXI DMA in direct register mode (AMD PG021): address and length registers, no interrupts.

    Writing the registers directly keeps the number of cache operations under control: only the maps that the processor
    wrote are flushed and only the words that it reads are invalidated.
    """
    CONTROL, STATUS, ADDRESS, LENGTH = 0x00, 0x04, 0x18, 0x28

    def __init__(self, mmio, base):
        self.mmio, self.base = mmio, base
        mmio.write(base + self.CONTROL, 1)                                        # run

    def start(self, buffer, first_word, words):
        self.mmio.write(self.base + self.ADDRESS, buffer.physical_address + 8 * first_word)
        self.mmio.write(self.base + self.LENGTH, 8 * words)                       # this write starts the transfer

    def wait(self):
        while True:
            s = self.mmio.read(self.base + self.STATUS)
            if s & 0x70:
                raise RuntimeError(f"DMA error, status {s:#x}")
            if s & 2:                                                             # idle
                return self.mmio.read(self.base + self.LENGTH) // 8               # words that were moved


class HeadAccelerator:
    """Runs the 18 layers. Every buffer is allocated once; a layer is three DMA transfers."""

    def __init__(self, program, mmio, allocate):
        z = np.load(program)
        self.names, self.classes = [str(n) for n in z["names"]], [str(n) for n in z["classes"]]
        self.gated, self.layers = bool(z["gated"]), z["layers"]
        self.send, self.recv = Channel(mmio, 0x00), Channel(mmio, 0x30)
        buf = lambda words: allocate(shape=(int(words),), dtype=np.uint64)
        self.header = buf(len(z["words"]))                                        # all headers, back to back
        self.header[:] = z["words"]
        self.header.flush()
        self.start = np.concatenate([[0], np.cumsum(self.layers[:, 0])])
        first = [l for l in self.layers if l[1] < 0 and not l[3]]                 # the first class layer of every scale
        self.features = [buf(int(l[5]) ** 2 * int(l[6])) for l in first]
        self.maps = [buf(int(self.layers[:, 7].max()) + 8) for _ in range(2)]     # a layer reads one and writes the other

    def _layer(self, i, source, words):
        """Header i, then `words` words of the map `source`. Returns (result buffer, words received)."""
        out = self.maps[source is self.maps[0]]
        self.recv.start(out, 0, len(out))
        self.send.start(self.header, int(self.start[i]), int(self.layers[i, 0]))
        self.send.wait()
        if words:
            self.send.start(source, 0, words)
            self.send.wait()
        return out, self.recv.wait()

    def run(self):
        """The maps of the neck are in self.features. Returns the candidate records [n, 2] (gated program)."""
        records, skip, last, self.trace = [], set(), None, []
        for f in self.features:
            f.flush()
        for i, (_, source, scale, is_box, pos, n, c1, _) in enumerate(self.layers):
            if is_box and scale in skip:
                continue
            src, words = last if source >= 0 else (self.features[scale], int(n) ** 2 * int(c1))
            last = self._layer(i, src, words)                                     # a compact map is as long as it came
            self.trace.append((self.names[i], words, last[1]))
            if self.gated and pos == 3:
                out, count = last
                out.invalidate()
                if not is_box and int(out[count - 1]) & 0xFFFF == 0:
                    skip.add(scale)                                               # no candidate: no work for the box branch
                if is_box:
                    records.append(np.array(out[: count - 1]).reshape(-1, 2))
        return np.concatenate(records) if records else np.zeros((0, 2), np.uint64)


class Detector:
    def __init__(self, model, program, mmio, allocate, library=HERE / "liby8ps.so", threads=2):
        self.lib = ctypes.CDLL(str(library))
        self.lib.y8_open.restype = ctypes.c_void_p
        self.engine = ctypes.c_void_p(self.lib.y8_open(str(model).encode(), threads))
        if not self.engine:
            raise RuntimeError(f"cannot open {model}")
        self.size = self.lib.y8_size(self.engine)
        self.head = HeadAccelerator(program, mmio, allocate)
        assert [self.lib.y8_feature_bytes(self.engine, s) for s in range(3)] == [f.nbytes for f in self.head.features]
        self.ms = {}

    def __call__(self, rgb, iou=0.7, max_det=300):
        rgb = np.ascontiguousarray(rgb, np.uint8)
        assert rgb.shape == (self.size, self.size, 3)
        ptr = lambda a: ctypes.c_void_p(a.ctypes.data)
        t = [time.perf_counter()]
        self.lib.y8_features(self.engine, ptr(rgb), *map(ptr, self.head.features))
        t.append(time.perf_counter())
        rec = self.head.run()
        t.append(time.perf_counter())
        rec = np.ascontiguousarray(rec, np.uint64)
        out = np.zeros((max_det, 6), np.float32)
        n = self.lib.y8_records(ptr(rec), len(rec), ctypes.c_float(iou), max_det, ptr(out))
        t.append(time.perf_counter())
        self.ms = dict(zip(("backbone and neck", "head", "nms"), np.diff(t) * 1e3))
        return out[:n, :4], out[:n, 4], out[:n, 5].astype(int)

    def processor_only(self, rgb, conf=0.25, iou=0.7, max_det=300):
        """The same detector without the logic, for comparison."""
        rgb = np.ascontiguousarray(rgb, np.uint8)
        out = np.zeros((max_det, 6), np.float32)
        t = time.perf_counter()
        n = self.lib.y8_detect(self.engine, ctypes.c_void_p(rgb.ctypes.data), ctypes.c_float(conf), ctypes.c_float(iou), max_det, ctypes.c_void_p(out.ctypes.data))
        self.ms = {"processor only": (time.perf_counter() - t) * 1e3}
        return out[:n, :4], out[:n, 4], out[:n, 5].astype(int)


def letterbox(rgb, size=640, fill=114):
    """Longer side to `size`, centred on grey, with PIL (part of the PYNQ image). Returns (frame, scale, left, top)."""
    from PIL import Image

    h, w = rgb.shape[:2]
    r = size / max(h, w)
    nw, nh = round(w * r), round(h * r)
    im = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR))
    out = np.full((size, size, 3), fill, np.uint8)
    left, top = (size - nw) // 2, (size - nh) // 2
    out[top:top + nh, left:left + nw] = im
    return out, r, left, top


if __name__ == "__main__":
    import sys

    from PIL import Image
    from pynq import Overlay, allocate

    ol = Overlay(str(HERE / "y8head.bit"))
    det = Detector(HERE / "yolov8n_int8.bin", HERE / "head_program.npz", ol.dma.mmio, allocate)
    for path in sys.argv[1:]:
        frame, r, left, top = letterbox(np.asarray(Image.open(path).convert("RGB")))
        boxes, scores, classes = det(frame)
        print(path, {k: round(v, 1) for k, v in det.ms.items()})
        for b, s, c in zip(boxes, scores, classes):
            print(f"  {det.head.classes[c]:14s} {s:.2f}  " + " ".join(f"{v:7.1f}" for v in (b - [left, top, left, top]) / r))
