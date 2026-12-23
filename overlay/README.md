# overlay · bitstream and hardware description for the PYNQ-Z2

| file | content |
|---|---|
| **`y8head.bit`** | complete configuration of the XC7Z020-1CLG400C |
| **`y8head.hwh`** | what PYNQ needs to know: registers at `0x4040_0000`, their names, FCLK0 at 100 MHz |
| `SHA256SUMS` | digests of the two files; the smoke tests compare them |
| `rtl/` | the overlay around the accelerator: `y8_overlay.v` (processing system, clock, reset), `y8_pl.v` (everything between the ports), `y8_regs.v` (register port), `y8_dma.v` (two DMA channels) |
| `pynq_z2.xdc` | the four LEDs, the only pins |
| `build.sh`, `nextpnr.patch` | Verilog to bitstream with open-source tools |
| `summary.py` | resources, clock and cell positions of a run; the digest of the Verilog that it was made from |
| `bitstream.py` | features of the routed design ↔ configuration frames ↔ `.bit` file |
| `hwh.py` | writes `y8head.hwh` |
| `readback.py` | `.bit` file → switches and cells → Verilog of gates, for `sim/test_overlay.py --bitstream` |

How to use the two files: [chapter 12](../docs/12-board.md). What is inside: [Section 11.1](../docs/11-system.md#111-the-overlay). How the bits were checked: [Section 9.6](../docs/09-verification.md#96-the-bits-themselves).

<!-- table:overlay -->
| the overlay, after place and route |  | share of the XC7Z020 |
|---|---|---|
| look-up tables | 16,613 of 106,400 halves | 16 % |
| flip-flops | 13,606 of 106,400 | 13 % |
| DSP48E1 | 148 of 220 | 67 % |
| block RAM, 36 Kb | 79 of 140 | 56 % |
| clock | 122 MHz possible, **100 MHz used** |  |
<!-- end -->

## Registers

| offset | first channel, DRAM to accelerator | offset | second channel, accelerator to DRAM |
|---|---|---|---|
| `00h` | control: bit 0 run, bit 2 reset | `30h` | the same |
| `04h` | status: bit 0 halted, bit 1 idle, bits 4 to 6 errors | `34h` | the same |
| `18h` | physical address, a multiple of 8 | `48h` | the same |
| `74h` | shape of the next transfer: words in a row [11:0], words to leave out [27:16]; 0 for a transfer without gaps | `78h` | the same |
| `28h` | length in bytes; writing it starts the transfer and uses the shape up | `58h` | the same; afterwards the bytes that have come |

Up to `58h`, with the exception of the shapes, these are the registers of AMD's AXI DMA in direct mode. Beyond them: `60h` the name "Y8HD", `64h` clocks since the start, `68h` clocks with a layer in work (a write clears it), `6Ch` state, `70h` bytes still to
hand over, `7Ch` version (2), `80h` a register that keeps what is written, for tests.

## Build it again

```bash
NEXTPNR=/path/to/nextpnr-himbaechel PRJXRAY_DB=/path/to/prjxray-db overlay/build.sh 125 1          # target MHz, seed
cp build/overlay/f125_s1/{y8head.bit,y8head.hwh,SHA256SUMS} overlay/
python overlay/summary.py build/overlay/f125_s1 --database /path/to/prjxray-db                      # numbers and sources, for the documents
python sim/test_overlay.py --bitstream overlay/y8head.bit --database /path/to/prjxray-db            # simulate what is in the file
```

After a change of the Verilog, `python scripts/smoke.py --only bitstream` says that the file no longer belongs to it.

| tool | version | what for |
|---|---|---|
| [Yosys](https://github.com/YosysHQ/yosys) | 0.33 | synthesis |
| [nextpnr](https://github.com/YosysHQ/nextpnr), himbaechel architecture, Xilinx back end | commit `0989c9d` and `nextpnr.patch` | place and route |
| [Project X-Ray database](https://github.com/openXC7/prjxray-db) | commit `8d6875c`, part `xc7z020clg400-1` | meaning of every configuration bit, wires, delays |

[`impl/README.md`](../impl/README.md) shows how to compile nextpnr. The patch adds two things: the timing of the processing system's ports GP0 and HP0, taken from the same database, so that paths to and from the processor are
optimised and reported like all others; and an option that keeps the memories and DSP slices of the accelerator away from the edge of the processing system, where the logic of the DMA has to be. `bitstream.py` is written for this repository from the file format in AMD's configuration guide
[UG470](https://docs.amd.com/r/en-US/ug470_7Series_Config).
