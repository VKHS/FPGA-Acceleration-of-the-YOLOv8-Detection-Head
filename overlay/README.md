# overlay · bitstream and hardware description for the PYNQ-Z2

| file | content |
|---|---|
| **`y8head.bit`** | complete configuration of the XC7Z020-1CLG400C |
| **`y8head.hwh`** | what PYNQ needs to know: registers at `0x4040_0000`, their names, FCLK0 at 100 MHz |
| `rtl/` | the overlay around the accelerator: `y8_overlay.v` (processing system, clock, reset), `y8_pl.v` (everything between the ports), `y8_regs.v` (register port), `y8_dma.v` (two DMA channels) |
| `pynq_z2.xdc` | the four LEDs, the only pins |
| `build.sh`, `nextpnr.patch` | Verilog to bitstream with open-source tools |
| `bitstream.py` | features of the routed design ↔ configuration frames ↔ `.bit` file |
| `hwh.py` | writes `y8head.hwh` |
| `readback.py` | `.bit` file → switches and cells → Verilog of gates, for `sim/test_overlay.py --bitstream` |

How to use the two files: [chapter 12](../docs/12-board.md). What is inside: [Section 11.1](../docs/11-system.md#111-the-overlay). How the bits were checked: [Section 9.6](../docs/09-verification.md#96-the-bits-themselves).

<!-- table:overlay -->
| the overlay, after place and route |  | share of the XC7Z020 |
|---|---|---|
| look-up tables | 16,419 of 106,400 halves | 15 % |
| flip-flops | 13,387 of 106,400 | 13 % |
| DSP48E1 | 148 of 220 | 67 % |
| block RAM, 36 Kb | 79 of 140 | 56 % |
| clock | 127 MHz possible, **100 MHz used** |  |
<!-- end -->

## Build it again

```bash
NEXTPNR=/path/to/nextpnr-himbaechel PRJXRAY_DB=/path/to/prjxray-db overlay/build.sh 125 1          # target MHz, seed
python sim/test_overlay.py --bitstream overlay/y8head.bit --database /path/to/prjxray-db            # simulate what is in the file
```

| tool | version | what for |
|---|---|---|
| [Yosys](https://github.com/YosysHQ/yosys) | 0.33 | synthesis |
| [nextpnr](https://github.com/YosysHQ/nextpnr), himbaechel architecture, Xilinx back end | commit `0989c9d` and `nextpnr.patch` | place and route |
| [Project X-Ray database](https://github.com/openXC7/prjxray-db) | commit `8d6875c`, part `xc7z020clg400-1` | meaning of every configuration bit, wires, delays |

[`impl/README.md`](../impl/README.md) shows how to compile nextpnr. The patch adds two things: the timing of the processing system's ports GP0 and HP0, taken from the same database, so that paths to and from the processor are
optimised and reported like all others; and an option that keeps the memories and DSP slices of the accelerator away from the edge of the processing system, where the logic of the DMA has to be. `bitstream.py` is written for this repository from the file format in AMD's configuration guide
[UG470](https://docs.amd.com/r/en-US/ug470_7Series_Config).
