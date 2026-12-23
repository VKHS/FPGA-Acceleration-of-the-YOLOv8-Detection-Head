"""Hardware handoff file of the overlay: what PYNQ has to know about the logic, in the format of Vivado's .hwh.

    python overlay/hwh.py y8head.hwh [--mhz 100]

PYNQ reads from it the clock of the logic, the names and addresses of the blocks, and their registers. Vivado writes such a file from
a block design; this overlay is described in Verilog (overlay/rtl), so the file comes from the tables below.
"""
import argparse
import time
from pathlib import Path
from xml.sax.saxutils import quoteattr

DMA_BASE, DMA_RANGE, IO_PLL = 0x40400000, 0x10000, 1000.0
CONTROL = [("RS", 0, 1, "read-write", "run"), ("Reset", 2, 1, "read-write", "clears both channels and the accelerator, returns to 0")]
STATUS = [("Halted", 0, 1, "read-only", "not running"), ("Idle", 1, 1, "read-only", "the last transfer is complete"),
          ("DMAIntErr", 4, 1, "read-only", "packet longer than the buffer"), ("DMASlvErr", 5, 1, "read-only", "memory system: slave error"),
          ("DMADecErr", 6, 1, "read-only", "memory system: no such address")]
SHAPE = [("RUN", 0, 12, "read-write", "words in a row, 0: no gaps"), ("SKIP", 16, 12, "read-write", "words to leave out after each run")]
REGISTERS = [
    ("MM2S_DMACR", 0x00, "read-write", "memory to stream: control", CONTROL), ("MM2S_DMASR", 0x04, "read-only", "memory to stream: status", STATUS),
    ("MM2S_SA", 0x18, "read-write", "memory to stream: physical address", []),
    ("MM2S_LENGTH", 0x28, "read-write", "memory to stream: bytes; writing starts the transfer", []),
    ("S2MM_DMACR", 0x30, "read-write", "stream to memory: control", CONTROL), ("S2MM_DMASR", 0x34, "read-only", "stream to memory: status", STATUS),
    ("S2MM_DA", 0x48, "read-write", "stream to memory: physical address", []),
    ("S2MM_LENGTH", 0x58, "read-write", "stream to memory: bytes; writing starts the transfer, afterwards the bytes that came", []),
    ("IDENT", 0x60, "read-only", "0x59384844", []), ("CLOCKS", 0x64, "read-only", "clocks since the start", []),
    ("WORK", 0x68, "read-write", "clocks with a layer in work; a write clears it", []),
    ("STATE", 0x6C, "read-only", "phase of the accelerator, channels at work, FIFO levels", []), ("WAITING", 0x70, "read-only", "bytes still to hand over", []),
    ("MM2S_SHAPE", 0x74, "read-write", "memory to stream: shape of the next transfer, used up by its start", SHAPE),
    ("S2MM_SHAPE", 0x78, "read-write", "stream to memory: shape of the next transfer, used up by its start", SHAPE),
    ("VERSION", 0x7C, "read-only", "2: transfers with a shape", []), ("SPARE", 0x80, "read-write", "keeps what is written, for tests of the bus", []),
]


def divisors(mhz):
    """Two integer dividers of at most 63 from the 1 GHz PLL, the second as small as possible."""
    total = round(IO_PLL / mhz)
    return next((total // b, b) for b in range(1, 64) if total % b == 0 and total // b < 64)


def tag(name, attributes, *children, indent=0):
    pad = "  " * indent
    head = f"{pad}<{name}" + "".join(f" {k}={quoteattr(str(v))}" for k, v in sorted(attributes.items()))
    return head + "/>" if not children else head + ">\n" + "\n".join(children) + f"\n{pad}</{name}>"


def parameters(values, indent):
    return tag("PARAMETERS", {}, *(tag("PARAMETER", dict(NAME=k, VALUE=v), indent=indent + 1) for k, v in values.items()), indent=indent)


def registers(indent):
    prop = lambda k, v, n: tag("PROPERTY", dict(NAME=k, VALUE=v), indent=n)
    out = []
    for name, offset, access, text, fields in REGISTERS:
        f = [tag("FIELD", dict(NAME=n), prop("DESCRIPTION", d, indent + 4), prop("ADDRESS_OFFSET", bit, indent + 4), prop("ACCESS", a, indent + 4),
                 prop("MODIFIED_READ_VALUES", "", indent + 4), prop("WRITE_CONSTRAINT", 0, indent + 4), prop("READ_ACTION", "", indent + 4),
                 prop("BIT_OFFSET", bit, indent + 4), prop("BIT_WIDTH", w, indent + 4), indent=indent + 3) for n, bit, w, a, d in fields]
        out.append(tag("REGISTER", dict(NAME=name), prop("DESCRIPTION", text, indent + 2), prop("ADDRESS_OFFSET", offset, indent + 2),
                       prop("SIZE", 32, indent + 2), prop("ACCESS", access, indent + 2), prop("IS_ENABLED", "true", indent + 2), prop("RESET_VALUE", 0, indent + 2),
                       tag("FIELDS", {}, *f, indent=indent + 2), indent=indent + 1))
    return tag("REGISTERS", {}, *out, indent=indent)


def hwh(mhz=100.0, stamp=None):
    d0, d1 = divisors(mhz)
    real = IO_PLL / d0 / d1
    port = lambda direction, name, net, *ends, **more: tag("PORT", dict(DIR=direction, NAME=name, SIGIS=more.pop("kind", "undef"), SIGNAME=net, **more), *(
        [tag("CONNECTIONS", {}, *(tag("CONNECTION", dict(INSTANCE=i, PORT=p), indent=6) for i, p in ends), indent=5)] if ends else []), indent=4)
    bus = lambda name, kind, net, width, vlnv="xilinx.com:interface:aximm:1.0": tag("BUSINTERFACE", dict(BUSNAME=net, DATAWIDTH=width, NAME=name, TYPE=kind, VLNV=vlnv), indent=4)
    stream = "xilinx.com:interface:axis:1.0"
    ps = {"PCW_USE_M_AXI_GP0": 1, "PCW_USE_S_AXI_HP0": 1, "PCW_S_AXI_HP0_DATA_WIDTH": 64, "C_S_AXI_HP0_DATA_WIDTH": 64, "PCW_FPGA0_PERIPHERAL_FREQMHZ": f"{mhz:g}",
          "PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ": f"{real:.6f}", "PCW_CRYSTAL_PERIPHERAL_FREQMHZ": 50, "PCW_IO_IO_PLL_FREQMHZ": f"{IO_PLL:.3f}"}
    for i in range(4):
        ps.update({f"PCW_FPGA_FCLK{i}_ENABLE": int(i == 0), f"PCW_FCLK{i}_PERIPHERAL_CLKSRC": "IO PLL", f"PCW_FCLK{i}_PERIPHERAL_DIVISOR0": d0 if i == 0 else 1,
                   f"PCW_FCLK{i}_PERIPHERAL_DIVISOR1": d1 if i == 0 else 1})
    gp = dict(ADDRESSBLOCK="Reg", BASENAME="C_BASEADDR", BASEVALUE=f"0x{DMA_BASE:08X}", HIGHNAME="C_HIGHADDR", HIGHVALUE=f"0x{DMA_BASE + DMA_RANGE - 1:08X}", INSTANCE="dma",
              IS_DATA="TRUE", IS_INSTRUCTION="TRUE", MASTERBUSINTERFACE="M_AXI_GP0", MEMTYPE="REGISTER", SLAVEBUSINTERFACE="S_AXI")
    hp = dict(ADDRESSBLOCK="HP0_DDR_LOWOCM", BASENAME="C_BASEADDR", BASEVALUE="0x00000000", HIGHNAME="C_HIGHADDR", HIGHVALUE="0x1FFFFFFF", INSTANCE="ps",
              IS_DATA="TRUE", IS_INSTRUCTION="TRUE", MASTERBUSINTERFACE="M_AXI", MEMTYPE="MEMORY", SLAVEBUSINTERFACE="S_AXI_HP0")
    module = lambda name, vlnv, kind, *children, **more: tag("MODULE", dict(COREREVISION=1, FULLNAME=f"/{name}", HWVERSION=vlnv.split(":")[-1], INSTANCE=name, IPTYPE="PERIPHERAL",
        IS_ENABLE=1, MODCLASS="PERIPHERAL", MODTYPE=kind, VLNV=vlnv, **more), *children, indent=2)
    modules = [
        module("dma", "vkhs:overlay:y8_dma:2.0", "y8_dma",
               tag("ADDRESSBLOCKS", {}, tag("ADDRESSBLOCK", dict(ACCESS="read-write", INTERFACE="S_AXI", NAME="Reg", RANGE=DMA_RANGE, USAGE="register"), registers(5), indent=4), indent=3),
               parameters({"C_BASEADDR": f"0x{DMA_BASE:08X}", "C_HIGHADDR": f"0x{DMA_BASE + DMA_RANGE - 1:08X}", "LENGTH_WIDTH": 23, "BURST_WORDS": 16}, 3),
               tag("PORTS", {}, port("I", "clk", "ps_FCLK_CLK0", ("ps", "FCLK_CLK0"), kind="clk", CLKFREQUENCY=f"{real * 1e6:.0f}"),
                   port("O", "led", "dma_led", ("External_Ports", "led"), LEFT=3, RIGHT=0), indent=3),
               tag("BUSINTERFACES", {}, bus("S_AXI", "SLAVE", "ps_M_AXI_GP0", 32), bus("M_AXI", "MASTER", "dma_M_AXI", 64),
                   bus("M_AXIS", "INITIATOR", "dma_M_AXIS", 64, stream), bus("S_AXIS", "TARGET", "head_M_AXIS", 64, stream), indent=3),
               tag("MEMORYMAP", {}, tag("MEMRANGE", hp, indent=4), indent=3), tag("PERIPHERALS", {}, tag("PERIPHERAL", dict(INSTANCE="ps"), indent=4), indent=3)),
        module("head", "vkhs:overlay:y8_head:1.0", "y8_head_core", parameters({"NO": 4, "WAW": 10, "LAW": 9, "DECODE": 1}, 3),
               tag("PORTS", {}, port("I", "clk", "ps_FCLK_CLK0", ("ps", "FCLK_CLK0"), kind="clk", CLKFREQUENCY=f"{real * 1e6:.0f}"), indent=3),
               tag("BUSINTERFACES", {}, bus("S_AXIS", "TARGET", "dma_M_AXIS", 64, stream), bus("M_AXIS", "INITIATOR", "head_M_AXIS", 64, stream), indent=3)),
        module("ps", "xilinx.com:ip:processing_system7:5.5", "processing_system7",
               tag("ADDRESSBLOCKS", {}, tag("ADDRESSBLOCK", dict(ACCESS="", INTERFACE="S_AXI_HP0", NAME="HP0_DDR_LOWOCM", RANGE=1 << 29, USAGE="memory"), indent=4), indent=3),
               parameters(ps, 3),
               tag("PORTS", {}, port("O", "FCLK_CLK0", "ps_FCLK_CLK0", ("dma", "clk"), ("head", "clk"), kind="clk", CLKFREQUENCY=f"{real * 1e6:.0f}"), indent=3),
               tag("BUSINTERFACES", {}, bus("M_AXI_GP0", "MASTER", "ps_M_AXI_GP0", 32), bus("S_AXI_HP0", "SLAVE", "dma_M_AXI", 64), indent=3),
               tag("MEMORYMAP", {}, tag("MEMRANGE", gp, indent=4), indent=3), tag("PERIPHERALS", {}, tag("PERIPHERAL", dict(INSTANCE="dma"), indent=4), indent=3),
               CONFIGURABLE="TRUE", IS_PL="FALSE"),
    ]
    led = tag("PORT", dict(DIR="O", LEFT=3, NAME="led", RIGHT=0, SIGIS="undef", SIGNAME="dma_led"),
              tag("CONNECTIONS", {}, tag("CONNECTION", dict(INSTANCE="dma", PORT="led"), indent=4), indent=3), indent=2)
    root = tag("EDKSYSTEM", dict(EDWVERSION="1.2", TIMESTAMP=stamp or time.strftime("%a %b %d %H:%M:%S %Y"), VIVADOVERSION="none"),
               tag("SYSTEMINFO", dict(ARCH="zynq", BOARD="tul.com.tw:pynq-z2:part0:1.0", DEVICE="7z020", NAME="y8head", PACKAGE="clg400", SPEEDGRADE="-1"), indent=1),
               tag("EXTERNALPORTS", {}, led, indent=1), "  <EXTERNALINTERFACES/>", tag("MODULES", {}, *modules, indent=1))
    return ('<?xml version="1.0" encoding="UTF-8" standalone="no" ?>\n'
            "<!-- Written by overlay/hwh.py for the overlay that overlay/build.sh makes with Yosys and nextpnr. Vivado was not involved. -->\n" + root + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--mhz", type=float, default=100)
    a = ap.parse_args()
    Path(a.out).write_text(hwh(a.mhz))
