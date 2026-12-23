"""All 63 convolutions through the overlay: the board driver, strided transfers, and every map in the DRAM compared.

    python sim/test_network.py --sizes 320 480 640                  # Verilog, about 10, 20 and 35 seconds
    python sim/test_network.py --sizes 320 --slow                   # slow memory, and PYNQ 4.0's cache operations on whole buffers
    python sim/test_network.py --sizes 320 640 --bitstream overlay/y8head.bit --database prjxray-db      # the gates: 3 and 9 minutes

After each step of pynq/y8network.py the map that it has written is compared with the integer reference, in the DRAM and not as
the processor's cache shows it. The records at the end are compared as well.
"""
import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from board import Board, compile_overlay
from test_overlay import gates
from vectors import BOX_BITS, CLS_BITS, DECODE, ROOT, branches, data, golden_head, np, record_words

PHOTOS = ROOT / "demos" / "photos"

sys.path.insert(0, str(ROOT / "pynq"))
from export_program import export, export_network
from setup_board import compile_engine
from y8network import NetworkAccelerator


class Network:
    """The program files of the real network, and frames through them."""

    def __init__(self, folder=ROOT / "build" / "network"):
        folder.mkdir(parents=True, exist_ok=True)
        export(folder / "head_program.npz")
        self.net, self.folder, self.lib = export_network(folder / "network_program.npz"), folder, ctypes.CDLL(str(compile_engine(folder)))
        self.box, self.cls = branches(BOX_BITS, CLS_BITS)

    def check(self, board, path, size, text, strided=None):
        frame, want, wrong = data.read_image(path, size)[0], {}, []
        maps = self.net.run(frame, want)
        records = record_words(golden_head(maps, self.box, self.cls, DECODE, 0.25, size)[1])
        head = NetworkAccelerator(board, self.lib, self.folder, size, strided)

        def compare(name, view):
            channels = want[name].shape[2]
            seen = np.lib.stride_tricks.as_strided(view.buffer.in_memory()[view.offset:], (view.n ** 2, channels), (view.pitch, 1))
            if not np.array_equal(seen, want[name].reshape(-1, channels)):
                wrong.append(name)

        before, t = board.counters(), time.time()
        head.load(frame)
        got = head.run(compare)
        after = board.counters()
        same = not wrong and np.array_equal(got.reshape(-1), records)
        bus = {k: after[k] - before[k] for k in after}
        print(f"{text:44s} {len(head.steps)} maps, {len(got)} candidates {'equal' if same else 'DIFFER ' + ', '.join(wrong[:3])}  {head.clocks:9,d} clocks in work, "
              f"{8 * (bus['read'] + bus['written']) / 1e6:5.2f} MB on the bus, {after['errors']} protocol errors, {time.time() - t:.0f} s", flush=True)
        part, clocks = {n["name"]: n["part"] for n in self.net.g.nodes}, {t[0]: t[3] for t in head.trace}
        steps = [dict(name=n, part=part[n], clocks=clocks.pop(n, 0)) for n in head.step_names]          # 0: on the processor
        steps += [dict(name=n, part="box" if ".box" in n else "cls", clocks=c) for n, c in clocks.items()]
        return dict(test=text, size=size, steps=steps, equal=bool(same), maps=len(head.steps), candidates=len(got), work=head.clocks, clocks=bus["clocks"], words_read=bus["read"],
                    words_written=bus["written"], errors=after["errors"], memory=sum(len(m.cpu) for m in board.memories))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photo", type=Path, default=PHOTOS / "desk.jpg")
    ap.add_argument("--sizes", type=int, nargs="+", default=[320])
    ap.add_argument("--slow", action="store_true", help="once more with a slow memory, and once with a DMA that has no strides")
    ap.add_argument("--bitstream")
    ap.add_argument("--database")
    a = ap.parse_args()
    exe, about = (gates(a.bitstream, a.database)[0], "bitstream") if a.bitstream else (compile_overlay(), "Verilog")
    network, rows = Network(), []
    runs = [(size, f"{about}, {size} x {size}", {}, None) for size in a.sizes]
    if a.slow:
        runs += [(a.sizes[0], f"{about}, {a.sizes[0]} x {a.sizes[0]}, slow memory, whole buffers", dict(latency=150, duty=0.5, poll=41, seed=7, whole_buffers=True), None),
                 (a.sizes[0], f"{about}, {a.sizes[0]} x {a.sizes[0]}, without strided transfers", {}, False)]
    for size, text, options, strided in runs:
        board = Board(exe=exe, **options)
        rows.append(network.check(board, a.photo, size, text, strided))
        rows[-1]["errors"] += board.close()
    bad = sum(not r["equal"] or r["errors"] > 0 for r in rows)
    (ROOT / "results" / f"network_{'bitstream' if a.bitstream else 'verilog'}.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"{len(rows)} frames, {bad} failures")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
