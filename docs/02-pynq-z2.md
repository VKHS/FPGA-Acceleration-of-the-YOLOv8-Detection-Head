# 2 · The PYNQ-Z2

A small board with two worlds on one chip: two ARM cores that run Linux and Python, and programmable logic beside them.
This chapter collects the numbers that limit every design in this repository and turns them into budgets.

<p align="center"><img src="../figures/diagrams/zynq.png" width="100%"></p>

## 2.1 The device

| | | |
|---|---|---|
| chip | Zynq XC7Z020-1CLG400C | processing system (PS) and programmable logic (PL) on one die |
| **PS** cores | 2 × ARM Cortex-A9, 650 MHz | 32-bit ARMv7, in each core one 128-bit NEON unit |
| PS caches | 32 KB data + 32 KB instructions per core, 512 KB shared | lines of 32 bytes |
| memory | 512 MB DDR3, 16 bit wide, 1,050 Mb/s per pin | 2.1 GB/s at most, shared by PS and PL |
| **PL** logic | 53,200 LUT, 106,400 flip-flops | 13,300 slices |
| PL multipliers | 220 DSP48E1 slices | each $25\times18$ bit with a pre-adder and a 48-bit accumulator |
| PL memory | 140 block RAMs of 36 Kb | 630 KB in all |
| PS ↔ PL | 4 high-performance ports (HP), 64 bit; 2 general-purpose ports (GP), 32 bit; 1 coherent port (ACP) | at 125 MHz one HP port moves 1 GB/s in each direction |

## 2.2 Budgets

### Arithmetic

The network needs 4,371 million MAC per frame, the head 1,811 million.

* **NEON.** The Cortex-A9 executes one NEON instruction per clock. The widest useful one, `vmlal.s8`, multiplies eight pairs of
  bytes, but the products must also be loaded and folded into 32-bit sums. Chapter 3 reaches 4 MAC per clock and core in the inner
  loop, the limit of this instruction set for 8-bit data. Two cores at 650 MHz then give at most 5.2 GMAC/s: **0.84 s per frame**
  for the convolutions, if nothing else took time.
* **Logic.** 220 DSP slices with two products each at 125 MHz give 55 GMAC/s, ten times as much. The accelerator of Chapter 6 uses
  144 slices for 288 products: 36 GMAC/s.

### Memory on the chip

| what | size at 8 bits | fits into 630 KB of block RAM? |
|---|---|---|
| all weights of YOLOv8n | 3,146 KB | no |
| weights of the head | 895 KB | no (6 bits: 672 KB, no; 4 bits: 448 KB, yes) |
| weights of the largest head layer ($256\times80\times3\times3$) | 184 KB | yes |
| largest feature map of the head (80 × 80 × 80) | 512 KB | yes, alone |
| three rows of the largest map | 19 KB | yes |

The weights therefore live in DRAM and visit the chip layer by layer, the maps are processed row by row, and the machine has to
be one engine that is used eighteen times rather than eighteen engines. Chapter 5 works out the alternative.

### Bandwidth

One HP port carries one 64-bit word per clock and direction. In a $3\times3$ layer with 64 input and 64 output channels a pixel
arrives in 8 clocks and, with 288 products per clock, is worked on for $8\times16=128$ clocks. The array therefore waits for data
only at the start of a layer. This holds for the whole head. With weights and intermediate maps a frame of the head moves 5 to
8 MB (Chapter 11), 2 to 4 ms of the DRAM's time at its peak rate.

### Time

<!-- table:budget -->
| one frame, 640 × 640 | two Cortex-A9 cores (model) | accelerator of Chapter 6, 125 MHz |
|---|---:|---:|
| the head, 1,811 M MAC | 449 to 497 ms | 52.6 ms |
| all 63 convolutions, 4,371 M MAC | 1,225 to 1,378 ms | 136 ms |
<!-- end -->

## 2.3 What the numbers decide

1. 8-bit integers are the natural word: four times as many fit in a NEON register as floating-point values, and two products fit
   in one DSP slice.
2. The head's weights do not fit on the chip at 8 bits, so the design streams them.
3. One 64-bit port is enough; a second one would be idle.
4. The processor can compute backbone and neck or assist the logic, but every part that stays on it runs at about 3 MAC per
   clock and core, against 275 per clock in the logic. How the parts are divided matters more than any detail of the accelerator
   (Chapter 11).

Sources: the board's product page and the data sheets and user guides of the Zynq-7000 family,
[references 2 to 6](references.md#hardware).

---
[Contents](README.md) · previous: [1 · YOLOv8n and its head](01-yolov8.md) · next: [3 · Processor only](03-processor-only.md)
