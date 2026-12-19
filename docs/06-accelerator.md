# 6 · The accelerator

One engine computes every layer. It receives a layer as a packet of 64-bit words, returns feature maps, a candidate count or finished
boxes, and keeps nothing between layers except the list of candidates. It is written twice, in Verilog
([`rtl/`](../rtl/README.md)) and in HLS C++ ([`hls/`](../hls/README.md)); both return the same words.

<p align="center"><img src="../figures/diagrams/datapath.png" width="100%"></p>

## 6.1 The path of the data

| unit | file | what happens in a clock | cost |
|---|---|---|---|
| line buffer | `y8_linebuf.v` | writes one word of 8 channels, reads the nine words of a window (Section 5.3) | 12 BRAM36, 1,200 LUT |
| weight memory | `y8_weights.v` | reads 32 words of 72 bits: one $3\times3$ kernel for each of 8 inputs × 4 outputs | 64 BRAM36 |
| MAC array | `y8_mac_array.v` | 288 products in 72 cascaded DSP pairs, four sums of 72 | 144 DSP, 2,700 LUT |
| accumulators | `y8_head_core.v` | adds the sums of the input groups | 100 flip-flops |
| requantiser | `y8_requant.v` | bias, multiplier, rounding shift, saturation, SiLU table (Section 4.3) | per lane 1 DSP, ½ BRAM36, 210 LUT |
| class filter | `y8_class_filter.v` | best class of a cell, comparison with the threshold, candidate list | 1 BRAM36, 80 LUT |
| marks | `y8_marks.v` | two bit planes that tell the controller which cells matter (Section 7.3) | 1,260 LUT |
| box decoder | `y8_box_decoder.v` | softmax mean, division, corners (Section 7.1) | 1,200 LUT, no DSP |

The staggering in the figure's time line follows the DSP cascade: the second slice of a pair adds the result of the first, so its operands must
arrive one clock later. Instead of delaying 1,152 weight bits in registers, the memory banks of the odd channels are simply *read* one clock later.

## 6.2 Two counters instead of a handshake

Two small machines run side by side. The **loader** writes arriving pixels into the line buffer. The **controller** sends window and weight
addresses to the array, one group of 72 × 4 products per clock. They must not outrun each other: the controller may start a pixel only when
its right lower neighbour has arrived, and the loader may overwrite a pixel only when no window needs it any more. Both conditions are kept in
two signed counters:

* `slack` counts the pixels that have arrived beyond the first one that the current window needs. Arrival adds one, progress of the window subtracts one; the
  controller runs while it is not negative;
* `free` counts the pixels that may still be written before the oldest row in use would be overwritten. Arrival subtracts one, a finished row gives
  back a whole row.

The sign bit of a counter is the decision, so a decision takes one clock however large the map is. The input stream may pause at any time without stopping the
arithmetic, as long as enough pixels are in the buffer.

**The output never stalls the pipeline either.** 23 clocks lie between an address and its result. Stopping such a pipeline needs an enable signal on
thousands of registers, usually the slowest net of a design. Here the controller looks at the filling level of the output FIFO instead and stops issuing
while there is still room for everything under way.

## 6.3 One layer is one packet

<p align="center"><img src="../figures/diagrams/packet.png" width="100%"></p>

| state | clocks | |
|---|---|---|
| configuration | 2 | sizes, kernel, sink, gate, threshold |
| parameters | $`C_2`$ | bias, multiplier and shift of every output channel |
| SiLU table | 512 | hidden layers only; 2 KB into all four lanes |
| weights | 36 per address | one address holds $4\times8$ kernels of 9 bytes |
| run | pixels × groups × steps, plus the lead-in | the pixels arrive meanwhile |
| drain, trailer | 65 | the pipeline empties, the last word carries TLAST |

The accelerator has no registers to set and no addresses to know. The processor prepares the 18 headers once and lets the DMA replay them in every
frame. Reloading the weights each time costs 2 % of the clocks, the price of not storing 895 KB on the chip.

<p align="center"><img src="../figures/diagrams/timeline.png" width="100%"></p>

The number of clocks does not depend on chance. [`y8head/perf.py`](../y8head/perf.py) computes it from the shapes and the candidate masks, and the result equals the
RTL simulation in every layer of every test frame. All frame times on thousands of images in this repository come from this model.

## 6.4 Getting to 125 MHz

A design for 8 ns has to look at wires: in the slowest speed grade of the Zynq-7020 a signal that crosses half the chip needs 3 ns. The paths that
limited the clock during development, and what replaced them:

| path | remedy |
|---|---|
| maximum of 16 box logits in one chain | two levels, bins travel along |
| 4:1 and 3:1 window multiplexers with decoding | the selection is decoded one clock ahead; a multiplexer bit is then one LUT6 |
| "is this the last input group and the last output group?" | both answers kept in registers, computed one step ahead |
| `free` and `slack` with the row length added in the same clock | the gain is registered; the loader learns of a freed row one clock later |
| enables of the weight registers, derived from the state machine across the chip | beat number decoded and registered next to them |
| adder trees that synthesis merges into compressors, which need so many wires that the overlay could not be routed | sign extension written out by hand, so every addition stays one carry chain |
| "does the next burst still fit into the buffer?" in the DMA of the overlay | the comparison has a clock of its own |

Placed and routed on the PYNQ-Z2's XC7Z020-1 with the open-source flow (Yosys, nextpnr):

<!-- table:implementation -->
| after place and route |  |  |
|---|---|---|
| LUT | 14,920 of 106,400 half-LUTs | 14 % |
| flip-flops | 12,253 of 106,400 | 12 % |
| block RAM | 65 of 36 Kb + 28 of 18 Kb, of 140 | 56 % |
| DSP48E1 | 148 of 220 | 67 % |
| **clock, target 125 MHz** | **130, 135, 126 MHz** (seeds 1, 2, 3) | met |
| clock, target 150 MHz | 130 MHz (seed 1) | not met |
<!-- end -->

<p align="center"><img src="../figures/results/resources.png" width="100%"></p>

## 6.5 The HLS version

The C++ code in [`hls/src/head.cpp`](../hls/src/head.cpp) describes the same machine at the level of loops:

```text
y8_head:  read configuration, parameters, table, weights
          dataflow { feed -> post -> sink }       three processes connected by FIFOs
          mark                                    after a class-filter layer
```

* `feed` is **one** loop with an initiation interval of one clock. Each iteration does at most one line-buffer write and one step of the array. The loop nest of
  Section 5.1 is gone; its indices are counters that the loop body advances. This form keeps the input and the arithmetic independent of each other, which two
  nested loops cannot express.
* `post` is the requantiser with the SiLU table, `sink` the choice between feature packing, class filter and box decoder.

| pragma | where | why |
|---|---|---|
| `PIPELINE II=1` | all loops that see pixels or groups | one window, one group, one word per clock |
| `UNROLL` | kernel positions, inputs, outputs | 288 products side by side |
| `ARRAY_PARTITION` / `ARRAY_RESHAPE` | line buffer into $4\times3$ banks of 64 bits, weights into $4\times8$ banks of 72 bits | nine plus 32 memory words per clock |
| `DEPENDENCE ... false` | line buffer | the pixel counts guarantee that a window never reads a word that is being written; a four-clock history of the loader's counter covers the write latency |
| `BIND_OP ... impl=dsp` | `mul2` | the packed product of Section 4.5 in one DSP48E1 |
| `DATAFLOW` | `run` | the three processes overlap |
| `BIND_STORAGE` | weights, tables, marks | block RAM or distributed RAM |

The number types have an extra purpose. With a plain C++ compiler `sN<25>` is a native integer and a whole frame simulates in a second. With
`-DY8_CHECK_WIDTHS` every assignment checks its width and stops at the first value that does not fit, so the declared widths are tested on real
data. Under Vitis HLS the same names become `ap_int`.

### Verilog and HLS side by side

| | HLS C++ | Verilog |
|---|---|---|
| lines | 500 + headers | 950 |
| line buffer, weights, array, requantiser | inferred from arrays and pragmas | instantiated structure |
| loader and controller | one loop body | two machines, two counters |
| DSP cascade, borrow count | left to the tool | explicit: 72 pairs, one popcount per output |
| box decoder | one cell after the other | sides overlap: one box every 16 clocks |
| checked by | C simulation, native and width-checked | cycle-accurate simulation, synthesis, place and route |
| results | the same words | the same words |

The HLS version is the place to start reading and changing things; the Verilog version is the one whose clock counts, resources and timing this repository reports.

## 6.6 Other sizes of the same machine

`NO` (output channels per clock) is a parameter of the Verilog. The single line buffer serves any number of outputs:

<!-- table:scaling -->
| outputs per clock | products per clock | LUT | FF | DSP | BRAM36 | dense head, ms at 125 MHz | fits the XC7Z020 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | 144 | 4,290 | 6,809 | 74 | 45 | 104.3 | yes |
| 4 | 288 | 6,263 | 10,600 | 148 | 78 | 52.6 | yes |
| 8 | 576 | 10,197 | 18,183 | 296 | 144 | 26.8 | no |

Synthesis without class filter, marks and box decoder. With them the 4-output machine, the one that this repository uses, has 8,970 LUT, 12,162 flip-flops, 148 DSP and 79 BRAM36.
<!-- end -->

---
[Contents](README.md) · previous: [5 · Strategies](05-strategies.md) · next: [7 · Boxes only where needed](07-decoding-and-gating.md)
