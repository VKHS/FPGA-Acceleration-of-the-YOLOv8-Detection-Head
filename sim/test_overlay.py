"""The overlay as the processor sees it: the board driver, the registers, the DMA, the bus to the DRAM and the accelerator.

    python sim/test_overlay.py                                      # Verilog sources, small frame and one photograph
    python sim/test_overlay.py --bitstream overlay/y8head.bit --database prjxray-db      # the gates inside the .bit file

pynq/y8pynq.py runs unchanged. Behind its register accesses is the Verilator model of the overlay, behind its buffers a file that
both programs map into memory. tb/tb_overlay.cpp plays the processing system on the pins of the PS7 block and checks the bus
protocol in every clock.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from board import Board, compile_overlay
from vectors import BOX_BITS, CLS_BITS, DECODE, ROOT, FloatReference, branches, data, golden_head, np, pixels, record_words

sys.path[:0] = [str(ROOT / "pynq"), str(ROOT / "overlay")]
from export_program import export
from y8pynq import HeadAccelerator, Span


def window(maps, cells):
    """The busiest square of `cells` x `cells` cells of P5 and the same region of P4 and P3."""
    n = maps[2].shape[0]
    energy = np.add.reduceat(np.add.reduceat(maps[2].astype(np.int64).std(2), np.arange(n), 0), np.arange(n), 1)
    best = max(((energy[y:y + cells, x:x + cells].sum(), y, x) for y in range(n - cells + 1) for x in range(n - cells + 1)))
    return [np.ascontiguousarray(m[best[1] * s:(best[1] + cells) * s, best[2] * s:(best[2] + cells) * s]) for m, s in zip(maps, (4, 2, 1))]


def check(board, program, maps, expected, conf, text, head=None):
    """One frame through the driver; returns the accelerator object and the counters."""
    head = head or HeadAccelerator(board, program)
    head.set_confidence(conf)
    for b, m in zip(head.features, maps):
        b[:] = pixels(m).reshape(-1)
    before, t = board.counters(), time.time()
    got = head.run()
    after = board.counters()
    same = np.array_equal(got.reshape(-1), expected)
    bus = {k: after[k] - before[k] for k in after}
    print(f"{text:44s} {len(got):4d} candidates {'equal' if same else 'DIFFER'}  {head.clocks:9,d} clocks in work, {bus['clocks']:9,d} in all, "
          f"{8 * (bus['read'] + bus['written']) / 1e6:5.2f} MB on the bus, {after['errors']} protocol errors, {time.time() - t:.0f} s", flush=True)
    return head, dict(test=text, equal=bool(same), candidates=len(got), work=head.clocks, clocks=bus["clocks"], words_read=bus["read"], words_written=bus["written"], errors=after["errors"])


def registers(board):
    """Register map, reset, and the two ways in which a transfer can go wrong."""
    m = board.mmio
    assert m.read(0x60) == 0x59384844
    m.write(0x00, 4)
    while m.read(0x00) & 4:
        pass
    assert (m.read(0x04), m.read(0x34)) == (1, 1)                  # both channels halted
    assert m.read(0x18) == m.read(0x48) == m.read(0xFC) == 0      # write-only and unused addresses read as zero
    a = m.read(0x64)
    board.run(1000)
    assert 1000 < m.read(0x64) - a < 1100                          # clock counter


def board_smoke(board, about):
    """The nine hardware steps of the smoke test that a user runs on the board (pynq/smoke.py)."""
    import smoke

    steps = smoke.run(smoke.Session(board, hardware=True), show=lambda line: None)
    passed = sum(ok for _, ok, *_ in steps)
    print(f"{about + ', smoke test of the board':44s} {passed} of 9 steps" + ("" if passed == 9 else f": {steps[-1][0]}, {steps[-1][2]}"), flush=True)
    return dict(test=f"{about}, smoke test of the board", equal=passed == 9, steps=passed, errors=board.counters()["errors"] + board.close())


def recovery(board, head):
    """A receiver that is too short reports an error, a reset clears it."""
    head.recv.start(head.maps[0], 0, 100)
    head.send.start(head.header, int(head.start[0]), int(head.layers[0, 0]))          # first layer: returns a full map
    head.send.wait()
    head.send.start(head.features[0], 0, 400)
    try:
        head.recv.wait()
    except RuntimeError as e:
        assert "longer than the buffer" in str(e)
    else:
        raise AssertionError("no error reported")
    assert head.status()["phase"] != "idle"
    head.reset()
    assert head.status()["phase"] == "idle" and head.mmio.read(0x34) & 0x70 == 0


def resets(board, head, times, seed):
    """A reset at a random moment of the first layer must leave nothing behind: the layer then runs as if it were the first."""
    words, out = len(head.features[0]), head.maps[0]
    first = lambda: head.layer(Span(head.header, 0, int(head.layers[0, 0])), Span(head.features[0], 0, words), Span(out, 0, len(out)))
    n = first()
    out.invalidate()
    expected = np.array(out[:n])
    rng = np.random.default_rng(seed)
    for _ in range(times):
        head.recv.start(out, 0, len(out))
        head.send.start(head.header, int(head.start[0]), int(head.layers[0, 0]))
        if rng.random() < 0.8:                                     # among the pixels, otherwise among the weights
            head.send.wait()
            head.send.start(head.features[0], 0, words)
        board.run(int(rng.integers(1, 12000)))
        head.reset()
        out[:] = 0
        out.flush()
        m = first()
        out.invalidate()
        assert m == n and np.array_equal(out[:n], expected), "a reset left something behind"


def gates(bitstream, database):
    """The bits of the file as gates, compiled: (program, what was found). Kept until the file or the reader changes."""
    note, exe = ROOT / "build" / "readback.json", ROOT / "build" / "rtl" / "readback" / "tb_overlay"
    parts = [Path(bitstream), ROOT / "overlay" / "readback.py", ROOT / "tb" / "readback_cells.v", ROOT / "tb" / "ps7_model.v", ROOT / "tb" / "tb_overlay.cpp"]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in parts)).hexdigest()
    if exe.exists() and note.exists() and (old := json.loads(note.read_text()))["digest"] == digest:
        return exe, old["info"]
    from readback import LEDS, readback

    t = time.time()
    note.parent.mkdir(exist_ok=True)
    info = readback(bitstream, database, ROOT / "build" / "readback.v", LEDS)
    print(f"read back in {time.time() - t:.0f} s: {info['switches']:,} closed switches, {info['bits_without_meaning']} bits without meaning, "
          + ", ".join(f"{v:,} {k}" for k, v in sorted(info["cells"].items(), key=lambda c: -c[1])), flush=True)
    t = time.time()
    exe = compile_overlay([ROOT / "build" / "readback.v", ROOT / "tb" / "readback_cells.v"], "readback", force=True)
    print(f"compiled in {time.time() - t:.0f} s", flush=True)
    note.write_text(json.dumps(dict(digest=digest, info=info)))
    return exe, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="coco8")
    ap.add_argument("--images", type=int, default=1, help="complete photographs")
    ap.add_argument("--bitstream")
    ap.add_argument("--database")
    a = ap.parse_args()
    rows, exe, about = [], None, "Verilog"
    if a.bitstream:
        exe, info = gates(a.bitstream, a.database)
        about = "bitstream"
        rows.append(dict(test="read back", **info))
    exe = exe or compile_overlay()
    rows.append(board_smoke(Board(exe=exe), about))
    ref = FloatReference(ROOT / "data" / "yolov8n.pt")
    box, cls = branches(BOX_BITS, CLS_BITS)
    ds = data.load(a.dataset, ROOT / "data", max(a.images, 1))
    quantised = lambda p: [box.quantise_input(f, s) for s, f in enumerate(ref.features(data.to_input(data.read_image(p)[0])))]
    folder = ROOT / "build"
    cells, conf = 4, 0.02
    small = window(quantised(ds.images[0]), cells)
    size = 32 * cells
    export(folder / "program_small.npz", conf, size=size)
    _, rec = golden_head(small, box, cls, DECODE, conf, size)
    for name, options in (("prompt memory", {}), ("slow, irregular memory", dict(latency=150, duty=0.5, poll=41, seed=7))):
        board = Board(exe=exe, **options)
        registers(board)
        head, row = check(board, folder / "program_small.npz", small, record_words(rec), conf, f"{about}, {size} x {size}, {name}")
        rows.append(row)
        recovery(board, head)
        resets(board, head, 3, 1)                                  # as many for the gates as for the Verilog: then the clocks can be compared
        _, row = check(board, None, small, record_words(rec), conf, f"{about}, after an error and a reset", head)
        rows.append(row)
        if not a.bitstream:                                        # the gates are fifteen times slower
            resets(board, head, 22, 2)
        row["errors"] += board.close()
    if a.images:
        export(folder / "program_full.npz")
        board = Board(exe=exe)
        head = None
        for p in ds.images[:a.images]:
            q = quantised(p)
            _, rec = golden_head(q, box, cls, DECODE, 0.25)
            head, row = check(board, folder / "program_full.npz", q, record_words(rec), 0.25, f"{about}, {p.name}, 640 x 640", head)
            rows.append(row)
        rows[-1]["errors"] += board.close()
    bad = sum(not r.get("equal", True) or r.get("errors", 0) > 0 for r in rows)
    (ROOT / "results" / f"overlay_{'bitstream' if a.bitstream else 'verilog'}.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"{len(rows)} results, {bad} failures")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
