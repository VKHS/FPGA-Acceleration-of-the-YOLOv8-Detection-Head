# 5 · Strategies: from a loop nest to parallel hardware

The same 18 convolutions can take 14 seconds or 32 milliseconds in the same chip at the same clock. This chapter goes through the
techniques one at a time, says what each one costs, and compares the alternatives that this project did not take.

## 5.1 The starting point

A convolution is six nested loops:

```c
for (y = 0; y < H; y++)               // rows
  for (x = 0; x < W; x++)             // columns
    for (o = 0; o < C2; o++)          // output channels
      for (i = 0; i < C1; i++)        // input channels
        for (ky = 0; ky < 3; ky++)    // kernel
          for (kx = 0; kx < 3; kx++)
            acc[o] += w[o][i][ky][kx] * x[y+ky-1][x+kx-1][i];
```

Copied into HLS and pipelined, the innermost statement runs once per clock. The head has 1,810,636,800 of them: **14.5 seconds** at
125 MHz, thirty times slower than the processor. Programmable logic is not fast; it is parallel. Every technique below answers one of
two questions: *which loops run in parallel?* and *how do the operands get there in time?*

<p align="center"><img src="../figures/results/ladder.png" width="100%"></p>

<!-- table:ladder -->
| design | technique added | products per clock | DSP | clocks of the head | ms at 125 MHz |
|---|---|---:|---:|---:|---:|
| innermost loop pipelined | one product per clock | 1 | 1 | 1,810,636,800 | 14,485 |
| + unroll 8 inputs × 4 outputs | loop unrolling, memories split to match | 32 | 32 | 56,695,596 | 453.6 |
| + all 9 kernel positions | line buffer and window; half the outputs, because 288 slices do not exist | 144 | 144 | 17,585,196 | 140.7 |
| + two products per DSP slice | packing; four outputs again | 288 | 144 | 8,849,196 | 70.8 |
| + 1 × 1 layers on nine words | the window carries 72 channels | 288 | 144 | 6,580,712 | 52.6 |
| + boxes only at candidates | class branch first; mean over COCO val2017 at a threshold of 0.25 | 288 | 144 | 4,014,000 | 32.1 |

The last two rows are the accelerator of this repository: its clock model equals the RTL simulation. The rows above use the same formulas with one technique after the other taken away.
<!-- end -->

## 5.2 Which loops to unroll

| loop | size in the head | unrolled | consequence |
|---|---|---|---|
| input channels `i` | 64 to 256 | 8 | one 64-bit word holds 8 activations: one memory word per position and clock |
| output channels `o` | 64 or 80 | 4 | all outputs use the *same* activations; only the weights multiply |
| kernel `ky`, `kx` | 9 or 1 | 9 | nine activations from three rows per clock: needs a line buffer |
| columns `x`, rows `y` | 20 to 80 | no | neighbouring pixels would need separate windows and accumulators |

Input and output channels are always multiples of 8 and 4 in YOLOv8n, so no lane ever idles. The order of the remaining loops
matters as well. For each pixel the machine finishes all output channels before it moves on:

```text
for each pixel (y, x)
  for each group of 4 output channels
    for each group of 8 input channels          <- one clock: 9 x 8 x 4 = 288 products
```

With this order the accumulators are only four registers, results come out pixel by pixel in exactly the order in which the next layer wants
to read them, and no partial sum ever goes to memory. The price is that the weights of a layer are read again for every pixel, so
they have to be on the chip: 184 KB for the largest layer of the head.

## 5.3 A window in every clock: banks

Nine positions of a window have to be read at once, but a block RAM has two ports. The classic solution keeps the
window in shift registers. With 64 to 256 channels per pixel these would be 4,608 to 18,432 flip-flops that move in every step. Here the pixels stay where they are and the *addressing* does the work:

<p align="center"><img src="../figures/diagrams/line_buffer.png" width="100%"></p>

Row modulo 4 and column modulo 3 select one of twelve banks. Any $3\times3$ window touches nine different banks, whatever its position, so it can be read in one
clock. The fourth row is where new pixels arrive while the other three are in use: reading and writing never meet.

## 5.4 One array for two kernel sizes

A $1\times1$ convolution needs one kernel position. On an array built for nine, eight ninths of the multipliers would idle, and although
these layers are only 5 % of the operations they would take almost a third of the time. The remedy is a second way to fill the same banks: the
words of one pixel are dealt to nine banks, so that the "window" carries **nine words of the same pixel**, 72 channels instead of $9\times8$.
Nothing changes behind the line buffer, and the whole head uses the array at 96 %.

## 5.5 Two products per DSP slice

Section 4.5 explains the packing. It decides between 144 and 288 products per clock on the same 144 slices, which is the
difference between using two thirds of the chip's multipliers and needing more than it has.

## 5.6 Multipliers made of logic

DSP slices are scarce (220), LUTs are not (53,200, of which the accelerator uses a sixth). A product with a 4-bit weight can be built from LUTs.

<p align="center"><img src="../figures/results/multiplier_cost.png" width="100%"></p>

An array of 288 products with 4-bit weights costs about 20,000 LUT, and the weight memory can already feed it: its 2,304 bits per clock are 288 weights of 8 bits or 576 of 4 bits. Placed beside the DSP array it would double the arithmetic of the class branch,
and the gated frame of the next section would shrink from 32 to about 17 ms. What it costs in accuracy is the subject of Chapter 8. The array exists as a synthesised
block ([`rtl/alt/y8_mac_lut.v`](../rtl/alt/y8_mac_lut.v)); the accelerator of Chapter 6 uses DSP slices only.

## 5.7 Compute only what is needed

The techniques so far speed up all operations. The largest remaining gain comes from leaving operations out. The box branch is needed only where the class branch has found something,
and this is known after three class layers. With a threshold of 0.25 a frame has a few dozen candidates in 8,400 cells. The box branch then works on
their neighbourhoods only and takes a few percent of its dense time. Chapter 7 is about this.

The order of the branches thus becomes an optimisation of its own: computing boxes first, or both branches in parallel, makes the saving impossible.

## 5.8 The road not taken: one engine per layer

The other classic architecture gives every layer its own small engine and connects the engines by FIFOs (*streaming dataflow*, as in FINN [11]). Feature maps never go to DRAM and all
layers work at once. For this head on this chip:

* **Weights.** All weights must be on the chip at the same time: 895 KB at 8 bits against 630 KB of block RAM. With 4 bits they fit, if every memory had
  the ideal shape, and the AP falls by 2.0 points, by 2.7 at an IoU of 0.90 (Chapter 8).
* **Balance.** Perfectly balanced engines on all 220 DSP slices would need 4.1 M clocks per frame. This is no better than the single engine with candidate gating
  (4.0 M clocks on 148 slices), which the streaming design cannot copy easily: its box engines would have to wait for the class engines of the same scale and buffer the feature map meanwhile.
* **Flexibility.** The single engine runs any $3\times3$ or $1\times1$ layer. It computes all 63 convolutions of YOLOv8n without a change (Chapter 10).

Streaming wins when the network is small enough for the chip, when the precision is very low, or when latency must be below a frame time.

## 5.9 Other ideas, and what they are worth here

| idea | gain | obstacle on this device |
|---|---|---|
| Winograd $F(2\times2,3\times3)$ [12] | 2.25 times fewer products in $3\times3$ layers | transformed operands need 10 bits or more, so only one product fits in a DSP slice: 2.25 / 2 = 1.1 times at best, and additional adders |
| DSP slices at twice the clock of the logic | up to 2 times | needs 250 MHz through the DSP columns and block RAMs of the slowest speed grade, and two clock domains |
| larger array, 8 outputs per clock | 26.8 instead of 52.6 ms, dense | 296 DSP slices; the chip has 220 |
| pruning, smaller head | proportional | changes the network and needs training; this repository keeps the published weights |
| lower input resolution | quadratic | loses small objects (Section 3.5) |

## 5.10 Where to cut between processor and logic

The last strategic choice is not inside the accelerator at all. The same engine can take over the head, or all convolutions:

<p align="center"><img src="../figures/diagrams/partitions.png" width="100%"></p>

Accelerating the head alone, the goal of this project, brings the head from 450 to 40 ms at the 100 MHz of the supplied bitstream, but the frame only from 1.22 to 0.82 s, because the processor still computes
the other two parts. The same hardware, used for every convolution, brings the frame to about 0.16 s. Chapter 11 goes through the numbers.

---
[Contents](README.md) · previous: [4 · Fixed point](04-fixed-point.md) · next: [6 · The accelerator](06-accelerator.md)
