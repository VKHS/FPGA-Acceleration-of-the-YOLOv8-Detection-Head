# 9 · Verification

The accelerator has no tolerance: each word it returns is either the word of the integer reference or a bug. This chapter lists the chain of
comparisons that leads from the published network to the bits in the configuration file, with the number of words behind every link.

<p align="center"><img src="../figures/diagrams/verification.png" width="100%"></p>

## 9.1 The links

| link | compared | how | result |
|---|---|---|---|
| published network → floating-point reference | feature maps, boxes, scores | official package on 8 photographs | <!-- v:official -->largest differences 3e-5, 0.0022 pixels, 4e-6<!-- /v --> |
| evaluation code → `pycocotools` | AP, AP50, AP75, three object sizes | identical detections of 3 datasets | equal to six digits |
| floating point → integer reference | AP, box errors | 4 datasets | Chapters 8 and 10: a change of accuracy, by design |
| integer reference → HLS C++ | every output word | C simulation of whole frames | <!-- v:hls -->12.7 million words in 48 simulations, **equal**<!-- /v --> |
| integer reference → Verilog, head | every output word | Verilator, 8 photographs, gated and dense, ideal and irregular memory | <!-- v:rtl -->10.0 million words in 32 simulations, **equal**<!-- /v --> |
| integer reference → Verilog, all 63 convolutions | every output word | Verilator, one photograph | <!-- v:net -->1.9 million words, **equal**<!-- /v --> |
| integer reference → ARM code | every logit | Cortex-A9 binary in QEMU | <!-- v:arm -->9.7 million logits of 8 photographs, **equal**<!-- /v --> |
| clock model → Verilog | clocks of every layer | counted in the simulation | <!-- v:clocks -->318 layer runs, **equal**<!-- /v --> |
| ARM code + driver + overlay | feature maps, records, detections | all three in one loop | <!-- v:system -->8 photographs, **equal**<!-- /v --> |
| Verilog of the overlay → integer reference | candidate records | driver, registers, DMA, two memories, errors and resets | <!-- v:overlay -->12 frames, 174 records, **equal**<!-- /v --> |
| **bitstream** → integer reference | candidate records | gates read back from `y8head.bit`, same test | <!-- v:bitstream -->12 frames, 174 records, **equal**<!-- /v --> |

## 9.2 One test vector for everybody

[`sim/vectors.py`](../sim/vectors.py) turns a photograph into a file: for each layer the packet, the input pixels (for the first layer of a branch) and every word that the
accelerator must return. The C simulation and the Verilog test bench read the same file. Intermediate maps are not in the file: a layer receives what the previous layer
*returned*, as on the board, so an error could not hide behind correct inputs.

Two kinds of frames are used. A **gated** frame runs the class branch first, marks candidates and computes boxes only there. A **dense** frame returns all 3.6 MB of
feature maps and logits, so each output of each multiplier is looked at.

## 9.3 Hostile memory

An ideal memory delivers a word in every clock. A real one refreshes, arbitrates and bursts. The Verilog bench repeats every frame with

* transfers that start 150 clocks late,
* an input that has a word in 70 % of the clocks only,
* a receiver that is not ready in 30 % of the clocks.

The words are identical, and a gated frame takes 1 to 2 % longer: the line buffer absorbs nearly everything, because the array needs the pixels much more slowly than
the bus can deliver them.

## 9.4 Widths that check themselves

In the HLS code every variable has a declared width. A special build (`-DY8_CHECK_WIDTHS`) stops at the first value that does not fit. Eight photographs in three modes
pass, so no assignment ever truncates on this data. For the accumulator there is a proof for all inputs instead of a test (Section 4.4).

## 9.5 The whole system without the board

[`sim/test_system.py`](../sim/test_system.py) runs the complete detector as the board would:

```text
photograph
  -> backbone and neck        the ARM binary, instruction by instruction in QEMU
  -> pynq/y8pynq.py           the driver, unchanged
  -> overlay                  registers, DMA, bus and accelerator, clock by clock in Verilator
  -> candidate records
  -> NMS                      the ARM binary again
  -> boxes
```

[`sim/board.py`](../sim/board.py) stands in for the board. It offers the members of PYNQ that the driver uses, `mmio` and `allocate`; behind the first are the pins of general-purpose port 0, behind the second a file that the
processor program and the simulator both map into their memory. The test bench plays the processing system on the pins of the PS7 block and checks the AXI rules in every clock: addresses inside the buffers, no burst across a
boundary, signals that stay until they are accepted, the right number of words.

[`sim/test_overlay.py`](../sim/test_overlay.py) uses the same board for what can go wrong: a memory that answers after 150 clocks and then in half of the clocks, a receiver with too little room, and resets at 25 random moments of
a layer, after each of which the layer must run as if it were the first. The random resets were worth the effort: with a reset of a single clock, a word of the accelerator could slip into a register slice that was already empty, and the
next map came out one word too long. The overlay now clears everything for 24 clocks.

Not exercised are the DRAM controller, the caches, and the physical clock; the place-and-route result covers the timing of the logic.

## 9.6 The bits themselves

<p align="center"><img src="../figures/diagrams/bitstream.png" width="100%"></p>

Between the Verilog and the chip lie synthesis, placement, routing, and a file of four million bytes. The file of this repository was written by open-source tools, so it deserves a test of its own.

**The format** was checked on a file that Vivado had made for the same chip: taken apart into its 9,996 frames and built again, all 1,011,391 words come out as they were, checksums and error codes included, and none of its two
million set bits is unknown to the database that gives the bits their meaning.

**The content** is checked by going all the way back. [`overlay/readback.py`](../overlay/readback.py) sees nothing but `y8head.bit`:

1. *Frames to features.* Every set bit must belong to a switch, a look-up table, a flip-flop setting, … of the Project X-Ray database. No bit may be left over.
2. *Features to wires.* The closed switches connect 3.2 million pieces of metal. No wire may have two drivers.
3. *Wires to cells.* Starting at the input pins of the processor block and at the LEDs, every wire is followed to the output that drives it. The cells found on the way become Verilog: look-up tables with their contents, flip-flops,
   carry chains, memories, DSP slices.
4. *The same test.* The result has the ports of the original overlay and runs in the same test bench with the same driver. It must deliver the same words, **in the same clocks**.

<!-- table:readback -->
| read back from `y8head.bit` |  |
|---|---|
| bits without a meaning | 0 |
| closed switches | 256,675 |
| cells | 11,527 look-up tables, 1,220 as memory or shift register, 13,387 flip-flops, 1,206 carry chains, 148 DSP slices, 158 block RAM halves |
| inputs of the processor block | 200 driven by the logic, 1,553 at zero, 21 at one |

| simulation of the gates | candidates | records | clocks in work | clocks of the Verilog | bus errors |
|---|---:|---|---:|---:|---:|
| 128 × 128, prompt memory | 9 | equal | 282,105 | 282,105 | 0 |
| 128 × 128, slow, irregular memory | 9 | equal | 488,488 | 488,488 | 0 |
| 000000000009.jpg, 640 × 640 | 29 | equal | 4,015,681 | 4,015,681 | 0 |
| 000000000025.jpg, 640 × 640 | 10 | equal | 3,937,008 | 3,937,008 | 0 |
| 000000000030.jpg, 640 × 640 | 13 | equal | 3,941,196 | 3,941,196 | 0 |
| 000000000034.jpg, 640 × 640 | 10 | equal | 3,936,845 | 3,936,845 | 0 |
| 000000000036.jpg, 640 × 640 | 17 | equal | 3,947,042 | 3,947,042 | 0 |
| 000000000042.jpg, 640 × 640 | 11 | equal | 3,943,595 | 3,943,595 | 0 |
| 000000000049.jpg, 640 × 640 | 39 | equal | 4,082,254 | 4,082,254 | 0 |
| 000000000061.jpg, 640 × 640 | 9 | equal | 4,054,661 | 4,054,661 | 0 |
<!-- end -->

**What the test found.** The first file that met its timing failed here: registers, DMA and clock counts were right, the pixels were wrong. Following all 13,640 flip-flops of that file and their namesakes in the Verilog clock by clock
led to two faults of the synthesis program, Yosys 0.33. Neither shows in a resource or a timing report.

| construction in the Verilog | what Yosys 0.33 makes of it | effect | now |
|---|---|---|---|
| memory of 512 × 64 bits, mapped to one 72-bit block | the parity inputs of the upper half are connected to the data of the lower half | bits 44, 53 and 62 of every line buffer word were wrong | two halves of 32 bits, the same number of blocks |
| 43-bit register behind a 42-bit product, moved into the DSP slice | the second copy of the sign bit is left open | the requantiser computed with an undefined sign | the register has exactly 42 bits |

The Verilog means the same before and after, and the HLS flow is not concerned. A simulation of the sources cannot find such faults, because it ends where the tools begin.

The unused inputs of the processor block deserve a look as well: an interrupt or a fault signal that floats would be seen by the processor. In the file all of them are tied to the level that Vivado gives them.

## 9.7 Unit tests

[`tests/`](../tests) needs no download. It checks the packed multiplication exhaustively, the requantiser, the decoder against the exact softmax, the memory layout of the
weights, NMS and average precision on cases that can be worked out by hand, and runs a complete head with random weights on a 128 × 128 input through the Verilog and
the HLS C++, with clock counts.

```bash
python -m pytest -q tests                 # 1 minute
python sim/test_hls.py                    # C simulation, all of COCO8
python sim/test_rtl.py                    # Verilog, all of COCO8, two memories
python sim/test_clocks.py                 # clock model against the counts of the previous run
python sim/test_rtl_network.py            # 63 convolutions
python sim/test_ps.py                     # ARM engine in QEMU
python sim/test_overlay.py                # registers, DMA, errors, a photograph
python sim/test_system.py                 # everything together
python sim/test_overlay.py --bitstream overlay/y8head.bit --database prjxray-db      # the gates in the file
```

The same commands run on GitHub's machines on every push ([`ci.yml`](../.github/workflows/ci.yml)) and keep their result files as artifacts.

---
[Contents](README.md) · previous: [8 · Precision](08-precision.md) · next: [10 · Results](10-results.md)
