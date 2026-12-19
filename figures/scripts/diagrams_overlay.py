"""The overlay and its bitstream: block diagram, the way from Verilog to bits and back, the cells on the chip."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *


def block_design():
    c = Canvas(11, 6.55)
    c.text(0.3, 6.33, "The overlay: two ports of the processing system, a DMA, and the accelerator", size=BASE + 1, ha="left")
    c.frame(0.25, 0.3, 3.1, 5.75, "Processing system", kind="ps", fill="#f7f5fe")
    c.frame(4.15, 0.3, 6.6, 5.75, "Programmable logic, one clock: FCLK0, 100 MHz", kind="pl", fill="#f7fcfa")
    c.block(0.45, 4.5, 2.7, 1.12, "Cortex-A9 × 2", "backbone and neck with NEON;\nthree transfers per layer;\nNMS on the candidates", kind="ps")
    c.block(0.45, 3.2, 2.7, 0.62, "DDR3 controller", "512 MB, 16 bit, 1,050 Mb/s per pin", kind="mem")
    c.arrow([(1.0, 4.5), (1.0, 3.82)], both=True, color=PS)
    c.lines(0.45, 2.83, ["contiguous buffers (CMA)"], ha="left", color=SOFT)
    b = [("18 layer headers", "0.97 MB, fixed"), ("P3, P4, P5", "0.72 MB"), ("two working maps", "0.51 MB each"), ("records", "16 bytes each")]
    for i, (t, s) in enumerate(b):
        c.block(0.45, 2.2 - i * 0.53, 2.7, 0.46, "", kind="mem", radius=0.03)
        c.text(0.55, 2.43 - i * 0.53, t, ha="left", bold=True, size=TICK)
        c.text(3.05, 2.43 - i * 0.53, s, ha="right", color=SOFT)
    # control
    c.block(4.4, 4.55, 1.85, 1.02, "Registers", "AXI3 slave at 0x4040 0000\nwith the register map of\nAMD's AXI DMA", kind="none")
    c.arrow([(3.15, 5.06), (4.4, 5.06)], color=PS)
    c.lines(3.75, 5.36, ["GP0", "32 bit"], color=SOFT)
    # DMA
    c.frame(4.4, 1.25, 3.55, 2.95, "DMA", kind="none")
    c.arrow([(5.0, 4.55), (5.0, 4.2)], color=SOFT)
    c.block(4.6, 2.75, 1.45, 0.95, "Read bursts", "up to 16 words,\n64 words ahead", kind="none")
    c.block(6.35, 2.75, 1.4, 0.95, "FIFO", "64 words\nof 64 bits", kind="mem")
    c.block(4.6, 1.45, 1.45, 0.95, "Write bursts", "up to 16 words,\nthe rest at TLAST", kind="none")
    c.block(6.35, 1.45, 1.4, 0.95, "FIFO", "64 words\nof 64 bits", kind="mem")
    for y, way in ((3.22, 1), (1.92, -1)):
        p = [(3.8, y), (4.6, y)] if way > 0 else [(4.6, y), (3.8, y)]
        c.arrow(p, color=PL, lw=2)
        p = [(6.05, y), (6.35, y)]
        c.arrow(p[::way], color=PL, lw=2)
        p = [(7.75, y), (8.2, y)]
        c.arrow(p[::way], color=PL, lw=2)
        p = [(8.5, y), (8.85, y)]
        c.arrow(p[::way], color=PL, lw=2)
        c.block(8.2, y - 0.33, 0.3, 0.66, "", kind="none", radius=0.03)
    c.lines(8.35, 2.72, ["register", "slices"], color=SOFT)
    c.ax.plot([3.8, 3.8], [1.92, 3.5], color=PL, lw=2, zorder=2)
    c.arrow([(3.8, 3.5), (3.15, 3.5)], both=True, color=PL, lw=2)
    c.lines(3.78, 4.02, ["HP0", "64 bit"], color=SOFT)
    c.block(8.85, 1.25, 1.65, 2.95, "Accelerator", "18 layers per frame\non one engine;\n\nno registers:\nthe header of a layer\ncarries weights and\nconfiguration", kind="pl", lw=2)
    c.arrow([(9.67, 4.2), (9.67, 4.55)], color=SOFT)
    c.arrow([(7.6, 4.2), (7.6, 4.88), (8.85, 4.88)], color=SOFT)
    c.block(8.85, 4.55, 1.65, 1.02, "LEDs LD0 to LD3", "clock runs, layer in work,\ntransfer runs, error", kind="none")
    c.lines(4.4, 0.95, ["For every layer the driver starts the receiver, sends the header, sends the pixels from where they already lie,",
                        "and waits for the end of the packet. Without candidates on a scale it skips the three box layers."], ha="left", color=SOFT, gap=0.2)
    return c.save("block_design")


def bitstream():
    """From the sources to the file, and from the file back to a netlist that runs in the same test bench."""
    rows = load("overlay_bitstream")
    info, frames = rows[0], [r for r in rows if "words_read" in r]
    b = load("overlay_build")
    assert all(r["equal"] and not r["errors"] for r in frames) and not info["bits_without_meaning"]
    c = Canvas(11, 5.1)
    c.text(0.3, 4.88, "From Verilog to the bitstream, and back as a test", size=BASE + 1, ha="left")
    w, h, y0, y1 = 1.86, 1.16, 3.1, 0.9
    xs = [0.3 + i * 2.125 for i in range(5)]
    up = [("Verilog sources", "rtl/ and overlay/rtl/", "none"), ("Netlist", f"Yosys: {b['lut']:,} LUT,\n{b['ff']:,} flip-flops,\n{b['dsp']} DSP, {b['bram36']:.0f} BRAM36", "none"),
          ("Placed and routed", f"nextpnr: {b['mhz']:.0f} MHz,\n{b['wires'] / 1000:.0f} thousand wires", "none"),
          ("Features", f"{b['features'] / 1000:.0f} thousand settings\nof switches and cells,\nas text", "none"), ("y8head.bit", "9,996 frames of 101 words,\nerror codes, checksum:\n4.0 MB", "pl")]
    down = [("Same test bench", "driver, registers, DMA,\nwhole frames: equal words\nin equal clocks", "pl"), ("Verilog of gates", "look-up tables, flip-flops,\nblock RAMs, DSP slices", "none"),
            ("Wires", f"{info['switches'] / 1000:.0f} thousand closed\nswitches; no wire has\ntwo drivers", "none"), ("Features", "no bit without meaning,\nnone missing", "none"), ("Frames", "checksum and error codes\ncompared", "none")]
    for x, (t, s, k) in zip(xs, up):
        c.block(x, y0, w, h, t, s, kind=k, lw=2 if k == "pl" else 1.1)
    for x, (t, s, k) in zip(xs, down):
        c.block(x, y1, w, h, t, s, kind=k, lw=2 if k == "pl" else 1.1)
    for a, bb in zip(xs[:-1], xs[1:]):
        c.arrow([(a + w, y0 + h / 2), (bb, y0 + h / 2)])
        c.arrow([(bb, y1 + h / 2), (a + w, y1 + h / 2)])
    c.arrow([(xs[4] + w / 2, y0), (xs[4] + w / 2, y1 + h)], color=PL, lw=2)
    c.arrow([(xs[0] + w / 2, y0), (xs[0] + w / 2, y1 + h)], color=PL, lw=2, both=True)
    c.text(xs[0] + w / 2 + 0.1, 2.58, "compared", ha="left", color=SOFT)
    c.text(xs[4] + w / 2 - 0.1, 2.58, "only this file is read", ha="right", color=SOFT)
    c.text((xs[0] + xs[4] + w) / 2, 4.5, "overlay/build.sh", color=SOFT)
    c.text((xs[0] + xs[4] + w) / 2, 0.62, "overlay/readback.py, sim/test_overlay.py", color=SOFT)
    c.text(0.3, 0.25, "The way back uses no file of synthesis, placement or routing, so an error in any of the steps above would show up as a wrong word.", ha="left", color=SOFT)
    return c.save("bitstream")


def floorplan():
    """Every cell of the overlay at its place on the chip, coloured by the part of the design it belongs to."""
    z, b = np.load(RESULTS / "overlay_cells.npz"), load("overlay_build")
    cells, chip, parts = z["cells"], z["chip"], [str(p) for p in z["parts"]]
    colours = ["#6a4ce2", "#e9a100", "#8d8d8d", "#00b894", "#d6246e", "#257de0", "#5c5c5c"]
    c = Canvas(11, 6.5)
    c.text(0.3, 6.28, f"The overlay on the XC7Z020: {len(cells):,} cells where the bitstream puts them", size=BASE + 1, ha="left")
    ax = c.fig.add_axes([0.025, 0.04, 0.615, 0.88])
    top, bottom = chip[:, 2].min(), chip[:, 3].max()
    ax.set_xlim(chip[:, 0].min() - 2, chip[:, 0].max() + 3)
    ax.set_ylim(bottom + 2, top - 2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set(visible=True, color="#a5a5a5")
    ps = chip[chip[:, 1] == 9]
    first = chip[(chip[:, 1] == 0) & (chip[:, 2] < 10)][:, 0].min()
    ax.add_patch(Rectangle((chip[:, 0].min() - 1, top - 1), first - chip[:, 0].min() - 1.5, ps[:, 3].max() - top + 8, fc=TINT["ps"], ec=PS, lw=1))
    ax.text((chip[:, 0].min() + first) / 2, 45, "processing\nsystem", ha="center", va="center", fontsize=NOTE, fontweight="bold", color="#4a30b8")
    for x, k, y0, y1 in chip:
        if k in (0, 3, 4):
            ax.add_patch(Rectangle((x - 0.5, y0 - 0.5), 1.6 if k else 1, y1 - y0 + (5 if k else 1), fc={0: "#f4f4f4", 3: "#e3efe9", 4: "#ece6da"}[k], ec="none"))
    tiles = {}
    for x, y, k, p in cells:
        tiles.setdefault((x, y, {3: 3, 4: 4, 6: 4}.get(int(k), 0)), []).append(p)
    for (x, y, k), v in tiles.items():
        p = max(set(v), key=v.count)
        if k:
            ax.add_patch(Rectangle((x - 0.6, y - 4.4), 1.8, 4.6, fc=colours[p], ec=PAPER, lw=0.3))
        else:
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fc=colours[p], ec="none", alpha=min(1, 0.35 + len(v) / 24)))
    x0 = 7.3
    c.text(x0, 5.72, "part of the design", size=TICK, ha="left", color=SOFT)
    for i, h in enumerate(("LUT", "FF", "DSP", "BRAM")):
        c.text(9.22 + i * 0.46, 5.72, h, size=TICK, ha="right", color=SOFT)
    for j, n in enumerate(parts):
        y = 5.42 - j * 0.31
        c.rect(x0, y - 0.07, 0.14, 0.14, colours[j])
        c.text(x0 + 0.22, y, n.replace("multipliers, adder trees", "multipliers, adders").replace("class filter, box decoder", "class filter, decoder").replace("requantisation, table", "requantisation"), size=TICK, ha="left")
        q = b["parts"][n]
        for i, k in enumerate(("lut", "ff", "dsp", "bram36")):
            c.text(9.22 + i * 0.46, y, f"{q[k]:,g}" if q[k] else "", size=TICK, ha="right")
    c.lines(x0, 3.08, ["LUT: halves of look-up tables, as the router counts them"], ha="left", color=SOFT)
    c.lines(x0, 2.62, ["The stripes are the columns of the chip: logic, DSP slices,", "block RAM. The darker a tile, the more of it is in use.", "", "Port GP0 enters in the middle of the processing system's", "right edge, HP0 at its lower end. Next to them lie registers",
                       "and DMA; the memories and DSP slices of the accelerator", "keep clear of these columns."], ha="left", color=SOFT, gap=0.2)
    c.text(x0, 0.95, f"{b['mhz']:.0f} MHz after routing, 100 MHz in use", size=NOTE, ha="left", bold=True)
    return c.save("floorplan")


if __name__ == "__main__":
    fs = dict(block_design=block_design, bitstream=bitstream, floorplan=floorplan)
    pick = sys.argv[1:] or list(fs)
    sys.exit(not all([fs[n]() for n in pick]))
