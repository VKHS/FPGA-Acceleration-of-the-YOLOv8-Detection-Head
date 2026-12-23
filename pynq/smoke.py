"""Smoke test of the board, from one register to a photograph.

    python3 pynq/smoke.py                       # on the PYNQ-Z2: half a minute, writes a report
    python3 pynq/smoke.py --frames 2000         # the same with a long endurance run at the end
    python3 pynq/smoke.py --hardware            # only the steps that need no weights: works before setup_board.py
    python3 pynq/smoke.py --simulate            # on a PC, against the Verilog of the overlay

Every step uses only what the steps before it have shown to work. So the first one that fails names the part that is broken,
and the line below it says where to look. The report (pynq/files/smoke_report.md and .json) holds every result, the versions
of the software and the measured times; it is the file to send when you ask for help, or when you have numbers of a real board.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]
from y8pynq import FILES, Accelerator, Span, letterbox, open_board, read_program

from y8head.program import layer_packet
from y8head.quant import IntConv

STEPS = []


def step(name, hint, hardware=False):
    """Register a function as the next step. It returns what it has found, or raises AssertionError."""
    def add(function):
        STEPS.append((name, hint, hardware, function))
        return function
    return add


# ---------------------------------------------------------------- two layers that need no trained weights
CLIP = np.clip(np.arange(-1024, 1024), 0, 255).astype(np.uint8)          # in place of the SiLU table: limits to 0..255


def copy_layer(channels):
    """A 1 x 1 convolution that returns its input: weight 64, multiplier 2^15, shift 21."""
    weight = np.zeros((channels, 1, 1, channels), np.int8)
    weight[np.arange(channels), 0, 0, np.arange(channels)] = 64
    same = lambda v: np.full(channels, v, np.int32)
    return IntConv(weight, same(0), same(1 << 15), same(21), 0, CLIP, 11, 8)


KERNELS = {                                                              # 3 x 3 weights, divisor, offset of the result
    "identity": ([[0, 0, 0], [0, 64, 0], [0, 0, 0]], 64, 0), "blur": ([[14] * 3] * 3, 126, 0),
    "sharpen": ([[0, -25, 0], [-25, 125, -25], [0, -25, 0]], 25, 0), "horizontal": ([[-32] * 3, [0] * 3, [32] * 3], 96, 128),
    "vertical": ([[-32, 0, 32]] * 3, 96, 128), "diagonal": ([[0, 32, 32], [-32, 0, 32], [-32, -32, 0]], 96, 128),
    "Laplace": ([[-15] * 3, [-15, 120, -15], [-15] * 3], 60, 128), "negative": ([[0, 0, 0], [0, -64, 0], [0, 0, 0]], 64, 255)}


def filter_layer():
    """Eight 3 x 3 filters on channel 0, as in the first notebook."""
    weight = np.zeros((8, 3, 3, 8), np.int8)
    bias, mul, shift = (np.zeros(8, np.int32) for _ in range(3))
    for i, (k, divisor, offset) in enumerate(KERNELS.values()):
        weight[i, :, :, 0] = k
        bias[i] = offset * divisor
        shift[i] = 15 + int(np.ceil(np.log2(divisor)))
        mul[i] = min(round(2.0 ** shift[i] / divisor), 65535)
    return IntConv(weight, bias, mul, shift, 0, CLIP, 11, 8)


def drawing(n=128):
    """A picture with edges in all directions, drawn and not photographed."""
    y, x = np.mgrid[0:n, 0:n]
    p = 60 + 40 * y // n
    p[(x - 38) ** 2 + (y - 38) ** 2 < 24 ** 2] = 220
    p[20:58, 76:114] = 180
    p[30:48, 86:104] = 20
    p[(y > 74) & (y < 112) & (2 * abs(x - 38) < y - 72)] = 240
    stripes = (y > 72) & (y < 114) & (x > 74) & (x < 118)
    p[stripes] = np.where((x + y) % 8 < 4, 30, 200)[stripes]
    return p.astype(np.uint8)


def filtered(picture, layer):
    """What the eight filters have to return, in twelve lines of NumPy: another way to the same numbers."""
    n = len(picture)
    p = np.pad(picture.astype(np.int64), 1)
    out = np.zeros((n, n, 8), np.uint8)
    for i in range(8):
        total = sum(int(layer.weight[i, r, c, 0]) * p[r:r + n, c:c + n] for r in range(3) for c in range(3)) + int(layer.bias[i])
        value = (total * int(layer.mul[i]) + (1 << int(layer.shift[i]) - 1)) >> int(layer.shift[i])
        out[:, :, i] = layer.lut[np.clip(value, -1024, 1023) + 1024]
    return out


# ---------------------------------------------------------------- the steps
@step("files", "overlay/ is not complete: get it again with git, or run python3 pynq/setup_board.py", hardware=True)
def files(s):
    for line in (ROOT / "overlay" / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        path = ROOT / "overlay" / name
        assert path.exists(), f"{path} is missing"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"{name} is not the file that was tested"
    if not s.hardware:
        for name in ("liby8ps.so", "head_program.npz", "network_program.npz"):
            assert (FILES / name).exists(), f"pynq/files/{name} is missing: run setup_board.py"
            if name.endswith(".npz"):
                read_program(FILES / name)                               # says so if the file is from another version
    return "y8head.bit and y8head.hwh are the tested ones"


@step("bitstream", "no answer: is this PYNQ's Python (docs/12-board.md, Section 12.2)? A wrong name: another overlay is in the chip", hardware=True)
def bitstream(s):
    t = time.perf_counter()
    s.board = s.board or open_board()
    s.loading = time.perf_counter() - t
    name = s.board.mmio.read(0x60)
    assert name == 0x59384844, f"the identification reads {name:#010x} and not 0x59384844"
    s.version = s.board.mmio.read(0x7C)
    return f"\"{name.to_bytes(4, 'big').decode()}\", version {s.version}" + ("" if s.board.simulated else f", loaded in {s.loading:.1f} s")


@step("clock", "the logic runs at another frequency than the program thinks: Clocks.fclk0_mhz, or another program has changed it", hardware=True)
def clock(s):
    read = lambda: s.board.mmio.read(0x64)
    if s.board.simulated:                                                # time means nothing here, clocks do
        a = read()
        s.board.run(10000)
        n = read() - a
        assert 10000 <= n < 10100, f"the counter moved by {n} in 10000 clocks"
        return "the counter follows the clock"
    for _ in range(3):                                                   # another program may step in between the two readings
        a, t = read(), time.perf_counter()
        time.sleep(0.3)
        b, t = read(), time.perf_counter() - t
        mhz = ((b - a) & 0xFFFFFFFF) / t / 1e6
        if abs(mhz / s.board.mhz - 1) < 0.01:
            return f"{mhz:.2f} MHz measured"
    raise AssertionError(f"{mhz:.2f} MHz measured, {s.board.mhz:g} expected")


@step("registers", "port GP0 between processor and logic: single bits do not get through", hardware=True)
def registers(s):
    patterns = [1 << i for i in range(32)] + [~(1 << i) & 0xFFFFFFFF for i in range(32)] + [0, 0xFFFFFFFF, 0x55555555, 0xAAAAAAAA]
    if s.version < 2:
        return "skipped, this overlay has no spare register"
    for v in patterns:
        s.board.mmio.write(0x80, v)
        got = s.board.mmio.read(0x80)
        assert got == v, f"wrote {v:#010x}, read {got:#010x}"
    return f"{len(patterns)} patterns written and read back"


@step("reset", "the DMA does not come to rest: load the overlay again; LD3 shows an error", hardware=True)
def reset(s):
    s.engine = Accelerator(s.board)
    m = s.board.mmio
    assert m.read(0x04) & 0x71 == 0 and m.read(0x34) & 0x71 == 0, f"status {m.read(0x04):#x} and {m.read(0x34):#x} after a reset"
    state = s.engine.status()
    assert state["phase"] == "idle" and not state["sending"] and not state["receiving"], f"state after a reset: {state}"
    return "both channels run, the accelerator waits"


def random_words(n, seed):
    return np.frombuffer(np.random.RandomState(seed).bytes(8 * n), np.uint64)


@step("memory", "wrong words: the width of port HP0 (64 bits, open_board sets it), or a buffer that pynq.allocate did not make", hardware=True)
def memory(s):
    n = s.area
    data, p = random_words(n * n, 1), layer_packet(copy_layer(8), n, n)
    packet, a, b = s.engine.buffer(len(p), p), s.engine.buffer(n * n, data), s.engine.buffer(n * n)
    s.engine.clear_clocks()
    t = time.perf_counter()
    count = s.engine.layer(Span(packet, 0, len(p)), Span(a, 0, n * n), Span(b, 0, n * n))
    t = time.perf_counter() - t
    s.engine.read_clocks()
    b.invalidate()
    wrong = int((np.asarray(b) != data).sum())
    assert count == n * n and wrong == 0, f"{wrong} of {n * n} words differ, {count} have come"
    seconds = s.engine.clocks / s.board.mhz / 1e6 if s.board.simulated else t
    s.rate = 16 * n * n / seconds / 1e6
    return f"{8 * n * n / 1e6:.2f} MB from DRAM through the logic and back, {s.rate:.0f} MB/s"


@step("strides", "transfers with gaps: this bitstream is older than the driver (version 1), or port HP0", hardware=True)
def strides(s):
    if s.version < 2:
        return "skipped, this overlay moves contiguous maps only"
    n, (run, wide, first), (out, room, place) = 40, (2, 6, 3), (2, 5, 1)          # words per pixel: read, in the map, from
    data, before = random_words(n * n * wide, 2), random_words(n * n * room, 3)
    p = layer_packet(copy_layer(16), n, n)
    packet, a, b = s.engine.buffer(len(p), p), s.engine.buffer(len(data), data), s.engine.buffer(len(before), before)
    s.engine.layer(Span(packet, 0, len(p)), Span(a, first, run * n * n, run, wide - run), Span(b, place, out * n * n, out, room - out))
    b.invalidate()
    want = before.reshape(-1, room).copy()
    want[:, place:place + out] = data.reshape(-1, wide)[:, first:first + run]
    wrong = int((np.asarray(b).reshape(-1, room) != want).sum())
    assert wrong == 0, f"{wrong} words differ"
    return f"channels 24 to 39 of {n * n} pixels into another map, its other channels untouched"


@step("one layer", "the memory is right but the arithmetic is not: timing; go back to 100 MHz, check supply and temperature", hardware=True)
def one_layer(s):
    layer, picture = filter_layer(), drawing()
    want, n = filtered(picture, layer), len(picture)
    p = layer_packet(layer, n, n)
    s.packet, s.picture, s.result = s.engine.buffer(len(p), p), s.engine.buffer(n * n, picture.reshape(-1)), s.engine.buffer(n * n)
    s.want = want
    s.engine.clear_clocks()
    s.engine.layer(Span(s.packet, 0, len(p)), Span(s.picture, 0, n * n), Span(s.result, 0, n * n))
    s.engine.read_clocks()
    s.result.invalidate()
    got = np.frombuffer(s.result.tobytes(), np.uint8).reshape(want.shape)
    wrong = {k: int((got[:, :, i] != want[:, :, i]).sum()) for i, k in enumerate(KERNELS)}
    assert not any(wrong.values()), f"wrong pixels: { {k: v for k, v in wrong.items() if v} }"
    s.clocks = s.engine.clocks
    assert 33000 < s.clocks < 50000, f"{s.clocks} clocks, about 34,000 expected: the memory answers too slowly"
    return f"eight 3 x 3 filters, {want.size:,} pixels equal to NumPy, {s.clocks:,} clocks"


@step("errors", "an error of the DMA is not reported, or a reset does not clear it", hardware=True)
def errors(s):
    n = len(s.picture)
    e = s.engine
    e.recv.start(s.result, 0, 100)                                       # room for 100 words, the layer returns 16,384
    e.send.start(s.packet, 0, len(s.packet))
    e.send.wait()
    e.send.start(s.picture, 0, n)
    try:
        e.recv.wait(2.0)
    except RuntimeError as problem:
        assert "longer than the buffer" in str(problem), str(problem)
    else:
        raise AssertionError("a result that is too long was not noticed")
    e.reset()
    assert e.status()["phase"] == "idle" and s.board.mmio.read(0x34) & 0x70 == 0, "the error is still there after a reset"
    s.result[:] = 0
    s.result.flush()
    e.layer(Span(s.packet, 0, len(s.packet)), Span(s.picture, 0, n), Span(s.result, 0, n))
    s.result.invalidate()
    assert np.array_equal(np.frombuffer(s.result.tobytes(), np.uint8), s.want.reshape(-1)), "the layer after the reset is wrong"
    return "a result that is too long is reported, a reset clears it, the next layer is right"


def photographs(s):
    """Frames of the photographs in demos/photos and what has to be found in them; in the simulation only the first."""
    from measure import read_rgb

    if not s.frames:
        golden = json.loads((HERE / "golden.json").read_text())[str(s.size)]
        for name in ("desk.jpg", "street.jpg", "room.jpg", "cats.jpg", "airport.jpg")[: 1 if s.board.simulated else 5]:
            frame = np.ascontiguousarray(letterbox(read_rgb(ROOT / "demos" / "photos" / name), s.size)[0])
            same = hashlib.sha256(frame.tobytes()).hexdigest()[:16] == golden[name]["frame"]
            s.frames.append((name, frame, golden[name] if same else None))
    return s.frames


def compare(det, name, frame, expected, found):
    """What the detector found against the stored result, or against the processor alone where the image library decodes differently."""
    boxes, scores, classes = found
    if expected is None:
        want = det.processor_only(frame)
        assert all(np.array_equal(a, b) for a, b in zip((boxes, scores, classes), want)), f"{name}: other boxes than the processor alone"
        return len(boxes)
    want = np.array(expected["detections"], float).reshape(-1, 6)
    assert det.candidates == expected["candidates"], f"{name}: {det.candidates} candidates, {expected['candidates']} expected"
    assert len(boxes) == len(want) and np.array_equal(classes, want[:, 0]), f"{name}: other objects than expected"
    assert np.abs(boxes - want[:, 2:]).max(initial=0) < 0.06 and np.abs(scores - want[:, 1]).max(initial=0) < 0.001, f"{name}: other boxes than expected"
    return len(boxes)


def photograph(s, logic):
    from y8pynq import Detector

    frames = photographs(s)
    det = Detector(s.board, logic=logic, size=s.size)
    times, clocks, boxes = [], [], 0
    for name, frame, expected in frames:
        found = det(frame)
        boxes += compare(det, name, frame, expected, found)
        s.found[name] = found
        times.append(dict(det.ms))
        clocks.append(det.head.ms)
    mean = {k: float(np.mean([t[k] for t in times])) for k in times[0]}
    s.times[logic] = dict(steps=mean, frame=sum(mean.values()), logic=float(np.mean(clocks)))
    known = "expected" if all(f[2] for f in frames) else "the processor alone finds them (this image library decodes the photographs a little differently)"
    text = f"{len(frames)} photograph{'s' * (len(frames) > 1)}, {boxes} boxes as {known}, {s.times[logic]['logic']:.1f} ms in the logic"
    return det, text if s.board.simulated else text + f", {s.times[logic]['frame']:.0f} ms per frame"


@step("head", "right layers, wrong boxes: pynq/files/ is from another version, run setup_board.py again")
def head(s):
    return photograph(s, "head")[1]


@step("network", "the head is right, the layers before it are not: a missing cache operation in pynq/y8network.py, or CMA memory is short")
def network(s):
    s.detector, text = photograph(s, "all")
    return text


@step("processor", "the C++ engine differs from the logic: compile it again (rm pynq/files/liby8ps.so, setup_board.py)")
def processor(s):
    times = []
    for name, frame, _ in photographs(s):
        alone = s.detector.processor_only(frame)
        assert all(np.array_equal(x, y) for x, y in zip(s.found[name], alone)), f"{name}: the processor alone finds other boxes"
        times.append(s.detector.ms["everything, PS"])
    s.times["none"] = dict(steps={"everything, PS": float(np.mean(times))}, frame=float(np.mean(times)), logic=0.0)
    return "the same boxes, bit for bit, without the logic" + ("" if s.board.simulated else f", {np.mean(times):.0f} ms per frame")


@step("endurance", "right at first, wrong later: temperature, supply, or a clock that is too high")
def endurance(s):
    det, warm = s.detector, temperature()
    name, frame, _ = photographs(s)[0]
    n, first, times = s.count, None, []
    for i in range(n):
        t = time.perf_counter()
        det.head.load(frame)
        records = det.head.run()
        times.append(1e3 * (time.perf_counter() - t))
        first = records if first is None else first
        assert np.array_equal(records, first), f"repetition {i + 1} of {n} returned other candidates"
    assert all(np.array_equal(x, y) for x, y in zip(det.nms(first, 0.7, 300), s.found[name])), "other boxes than at the beginning"
    s.endurance = dict(frames=n, mean=float(np.mean(times)), worst=float(np.max(times)), celsius=[warm, temperature()])
    text = f"the same frame {'once more' if n == 1 else f'{n} times'}, every candidate word equal"
    if s.board.simulated:
        return text
    heat = f", {warm:.0f} to {s.endurance['celsius'][1]:.0f} degrees Celsius" if warm is not None else ""
    return text + f", {s.endurance['mean']:.0f} ms on average, {s.endurance['worst']:.0f} ms at worst{heat}"


# ---------------------------------------------------------------- running and reporting
def temperature():
    """Degrees Celsius from the sensor in the chip, if this kernel shows it."""
    for d in Path("/sys/bus/iio/devices").glob("iio:device*"):
        try:
            raw, offset, scale = (float((d / f"in_temp0_{n}").read_text()) for n in ("raw", "offset", "scale"))
            return (raw + offset) * scale / 1000
        except (OSError, ValueError):
            continue
    return None


def surroundings(s):
    """Versions of everything that could matter when two boards disagree."""
    out = dict(date=datetime.datetime.now().isoformat(timespec="seconds"), simulated=bool(s.board and s.board.simulated), machine=platform.machine(),
               system=platform.platform(), python=platform.python_version(), numpy=np.__version__, size=s.size)
    for name in ("pynq", "cv2", "PIL"):
        try:
            out[name] = __import__(name).__version__
        except (ImportError, AttributeError):                            # without PYNQ, "pynq" is only this folder
            pass
    head = ROOT / ".git" / "HEAD"
    if head.exists():
        ref = head.read_text().strip().replace("ref: ", "")
        commit = ROOT / ".git" / ref
        out["commit"] = commit.read_text().strip()[:12] if commit.exists() else ref[:12]
    return out


class Session:
    """What the steps share."""

    def __init__(self, board=None, hardware=False, size=None, frames=None):
        simulated = bool(os.environ.get("Y8_SIMULATE"))
        self.board, self.hardware = board, hardware
        self.size = size or (320 if simulated else 640)
        self.count = frames or (1 if simulated else 50)
        self.area = 64 if simulated or (board and board.simulated) else 512
        self.version, self.frames, self.found, self.times, self.rate, self.endurance, self.clocks = 0, [], {}, {}, None, None, None


def run(session, show=print):
    """All steps up to the first failure. Returns [(name, passed, text, seconds)]."""
    results, steps = [], [x for x in STEPS if x[2] or not session.hardware]
    for number, (name, hint, _, function) in enumerate(steps, 1):
        t = time.perf_counter()
        try:
            text, ok = function(session), True
        except Exception as problem:                                     # a smoke test reports every kind of failure
            text, ok = f"{problem}" if isinstance(problem, AssertionError) else f"{type(problem).__name__}: {problem}", False
        seconds = time.perf_counter() - t
        results.append((name, ok, text, round(seconds, 2)))
        show(f"{number:2d}/{len(steps)}  {'ok  ' if ok else 'FAIL'}  {name:10s} {text}")
        if not ok:
            show(f"             look at: {hint}")
            break
    return results


ARRANGEMENTS = (("none", "processor only"), ("head", "head in the logic"), ("all", "all convolutions in the logic"))


def report(session, results, folder=FILES):
    """Two files with everything: one for programs, one for people."""
    record = dict(surroundings=surroundings(session), steps=[dict(zip(("name", "passed", "text", "seconds"), r)) for r in results],
                  memory_mb_per_s=session.rate, clocks_of_one_layer=session.clocks, times_ms=session.times, endurance=session.endurance)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "smoke_report.json").write_text(json.dumps(record, indent=1) + "\n")
    lines = [f"# Smoke test, {'simulated overlay' if record['surroundings']['simulated'] else 'PYNQ-Z2'}, {record['surroundings']['date']}", "",
             "| step | result | |", "|---|---|---|", *(f"| {n} | {'ok' if ok else '**FAILED**'} | {t} |" for n, ok, t, _ in results), ""]
    if session.times and not record["surroundings"]["simulated"]:
        base = session.times.get("none", {}).get("frame")
        lines += ["| arrangement | steps, ms | frame, ms | faster by |", "|---|---|---:|---:|"]
        lines += [f"| {text} | {', '.join(f'{k} {v:.1f}' for k, v in session.times[key]['steps'].items())} | {session.times[key]['frame']:.0f} | "
                  f"{base / session.times[key]['frame']:.1f} |" for key, text in ARRANGEMENTS if key in session.times and base]
        lines.append("")
    lines += [f"{k}: {v}  " for k, v in record["surroundings"].items()]
    (folder / "smoke_report.md").write_text("\n".join(lines) + "\n")
    return folder / "smoke_report.md"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hardware", action="store_true", help="only the steps that need no weights and no photographs")
    ap.add_argument("--frames", type=int, help="repetitions of the endurance step (default 50)")
    ap.add_argument("--size", type=int, choices=[640, 320], help="width and height of the frame (default 640, in the simulation 320)")
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()
    if a.simulate:
        os.environ["Y8_SIMULATE"] = "1"
    session = Session(hardware=a.hardware, size=a.size, frames=a.frames)
    results = run(session)
    path = report(session, results)
    failed = sum(not r[1] for r in results)
    print(f"{len(results) - failed} steps passed, {failed} failed -> {path.relative_to(ROOT)}")
    if not failed and not session.board.simulated:
        print("on the board: LD0 blinks every 1.3 seconds, LD3 is off")
    return failed


if __name__ == "__main__":
    sys.exit(main())
