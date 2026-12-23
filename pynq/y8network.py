"""All 63 convolutions of YOLOv8n in the logic. The processor hands over the pixels and does what lies between the layers.

The 45 layers of backbone and neck run on the same bitstream as the head, each one with a header of its own, and so do the six
additions, as 1 x 1 convolutions (y8head/network_program.py). Left for the processor are three 5 x 5 maxima and two
upsamplings (ps/glue.cpp). The maps never move: tensors that meet in a concatenation are channel ranges of one buffer, and the
DMA reads and writes such a range directly, a run of words for every pixel and then a gap (overlay/rtl/y8_dma.v, version 2).
With a DMA that cannot do this, such as the one in the block design for Vivado, the processor copies the ranges.
"""
import time

import numpy as np
from y8pynq import FILES, HeadAccelerator, Span, _ptr, read_program, set_extent

CONV, POOL, UPSAMPLE = range(3)                                                   # y8head/network_program.py
LINE = 32                                                                         # bytes in a cache line of the processor


class View:
    """A range of channels in a map: what a layer reads or writes."""

    def __init__(self, buffer, first_byte, channel, channels, pitch, n):
        self.buffer, self.offset, self.channels, self.pitch, self.n = buffer, first_byte + channel, channels, pitch, n
        shape = () if channels == pitch else (channels // 8, (pitch - channels) // 8)
        self.span = Span(buffer, self.offset // 8, n * n * channels // 8, *shape)
        self.whole_lines = not (self.offset % LINE or channels % LINE or pitch % LINE)      # no line holds a neighbour's bytes

    @property
    def pointer(self):
        return _ptr(self.buffer, self.offset)


class NetworkAccelerator(HeadAccelerator):
    """`load` takes a frame, `run` returns the candidate records, `between_ms` is the processor's share in between."""

    def __init__(self, board, lib, files=FILES, size=640, strided=None):
        if size % 32 or size > 640:
            raise ValueError("the size of the frame has to be a multiple of 32, 640 at most")
        self.lib, self.strided = lib, strided
        self.program = z = read_program(files / "network_program.npz")
        super().__init__(board, files / "head_program.npz", size)
        self.net_start = z["starts"].tolist()
        self.net_header = self.buffer(len(z["words"]), set_extent(z["words"], z["starts"][:-1], [s[2].n for s in self.steps if s[0] == CONV]))
        self.between_ms = 0.0

    def inputs(self):
        """The head reads three of the maps that the neck leaves behind. This makes all maps, and the list of the steps."""
        z, cells = self.program, (self.size // 32) ** 2                           # sizes in the file are bytes per cell of the coarsest map
        if self.strided is None:
            self.strided = self.version >= 2
        wide = {int(b) for b, _, c in z["views"] if c != z["buffers"][b, 0]}      # buffers with a view narrower than a pixel
        arena, buffers = self.buffer(int(z["arena"]) * cells // 8), []
        for b, (pitch, stride, shared, offset) in enumerate(z["buffers"].tolist()):
            own = shared or (not self.strided and b in wide)                      # the processor touches it: memory of its own
            n = self.size // stride
            buffers.append((self.buffer(n * n * pitch // 8) if own else arena, 0 if own else offset * cells, pitch, n))
        views = [View(buffers[b][0], buffers[b][1], c0, c, *buffers[b][2:]) for b, c0, c in z["views"].tolist()]
        self.image = views[0]
        self.steps = [(k, h, views[a], views[y]) for k, h, a, y in z["steps"].tolist()]
        self.step_names = [str(n) for n in z["names"]]
        if not self.strided:                                                      # contiguous copies of the widest views
            most = max(v.span.words for v in views if v.span.run)
            self.gathered, self.scattered = self.buffer(most), self.buffer(most)
        return [f.buffer[f.first:f.first + f.words] for f in (views[v].span for v in z["features"])]

    def load(self, rgb):
        """The frame, size x size x 3 bytes, into the format of the accelerator: one word per pixel."""
        rgb = np.ascontiguousarray(rgb, np.uint8)
        assert rgb.shape == (self.size, self.size, 3)
        self.lib.y8_pixels(_ptr(rgb), self.image.pointer, self.size ** 2)
        self.image.buffer.flush()

    def _convolution(self, name, header, x, y):
        """A layer whose input and output are views."""
        a, b = self.net_start[header], self.net_start[header + 1]
        source, target = x.span, y.span
        if not self.strided:
            source, target = self._gather(x), Span(self.scattered, 0, y.span.words) if y.span.run else y.span
        before = self.work()
        count = self.layer(Span(self.net_header, a, b - a), source, target)
        self.trace.append((name, source.words, count, self.work() - before))
        if target.buffer is not y.buffer:
            self._scatter(y)

    def _gather(self, x):
        if not x.span.run:
            return x.span
        t = time.perf_counter()
        x.buffer.invalidate()
        self.lib.y8_copy(x.pointer, x.pitch, _ptr(self.gathered), x.channels, x.channels, x.n ** 2)
        self.gathered.flush()
        self.between_ms += 1e3 * (time.perf_counter() - t)
        return Span(self.gathered, 0, x.span.words)

    def _scatter(self, y):
        t = time.perf_counter()
        self.scattered.invalidate()
        y.buffer.invalidate()                                                     # its lines hold neighbours that the logic wrote
        self.lib.y8_copy(_ptr(self.scattered), y.channels, y.pointer, y.pitch, y.channels, y.n ** 2)
        y.buffer.flush()
        self.between_ms += 1e3 * (time.perf_counter() - t)

    def _between(self, kind, a, y):
        """An operation on the processor. The logic wrote the source, and maybe neighbours in the lines that the result goes into."""
        t = time.perf_counter()
        a.buffer.invalidate()
        if y.buffer is not a.buffer and not y.whole_lines:
            y.buffer.invalidate()
        if kind == POOL:
            self.lib.y8_pool5(a.pointer, y.pointer, y.pitch, y.channels, y.n)
        else:
            self.lib.y8_upsample(a.pointer, a.pitch, y.pointer, y.pitch, y.channels, a.n)
        y.buffer.flush()
        self.between_ms += 1e3 * (time.perf_counter() - t)

    def run(self, probe=None):
        """The frame is loaded. Returns the candidate records [n, 2]. `probe(name, view)` sees every map, for tests."""
        self.trace, self.between_ms = [], 0.0
        self.clear_clocks()
        for (kind, header, a, y), name in zip(self.steps, self.step_names):
            if kind == CONV:
                self._convolution(name, header, a, y)
            else:
                self._between(kind, a, y)
            if probe:
                probe(name, y)
        records = self.head()
        self.read_clocks()
        return records
