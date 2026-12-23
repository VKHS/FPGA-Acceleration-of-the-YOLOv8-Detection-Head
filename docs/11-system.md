# 11 · The system: processor and logic together

An accelerator is as fast as the system around it. This chapter connects the engine to the processor, follows the data, and asks how much faster the whole detector becomes.

## 11.1 The overlay

<p align="center"><img src="../figures/diagrams/block_design.png" width="100%"></p>

The overlay in [`overlay/`](../overlay/README.md) uses two ports of the processing system. Over **GP0** the processor reads and writes registers, 32 bits at a time; over **HP0** the logic reads and writes the DRAM, 64 bits per clock in
each direction, without the processor.

* **One DMA** moves everything. One channel reads headers and pixels from DRAM, the other writes results back. It asks for up to 64 words in advance, in bursts of at most 16, so that a slow answer of the memory does not stop the accelerator.
* **It moves channel ranges.** A transfer can have a shape: so many words, then so many places further. A layer can therefore read or write some channels of a wider map where they lie (Section 11.4).
* **It has the registers of AMD's AXI DMA** in direct mode (control, status, address, length), plus the shapes, a version number, and counters for the clocks in which a layer is in work. The same driver runs with the block design of
  [`vivado/`](../vivado/README.md), where AMD's DMA and interconnect take this place.
* **The accelerator has no registers.** Its configuration travels in front of the data, so configuration and data cannot get out of step.
* **The end of a result is unknown in advance** (compact maps, candidates). The receiver is started with room for the largest map, and TLAST ends the transfer; the length register then tells how many bytes have come.

<!-- table:overlay -->
| the overlay, after place and route |  | share of the XC7Z020 |
|---|---|---|
| look-up tables | 16,613 of 106,400 halves | 16 % |
| flip-flops | 13,606 of 106,400 | 13 % |
| DSP48E1 | 148 of 220 | 67 % |
| block RAM, 36 Kb | 79 of 140 | 56 % |
| clock | 122 MHz possible, **100 MHz used** |  |
<!-- end -->

<p align="center"><img src="../figures/diagrams/floorplan.png" width="100%"></p>

The map shows where the cells lie on the chip. The processing system fills the upper left corner; the two ports enter the logic at its right edge. Block RAMs and DSP slices sit in fixed columns, and the adders, the
requantisers and the control spread between them.

### A layer is three transfers

```text
receiver:  start with buffer B
send:      header of layer i          weights, multipliers, table: prepared once
send:      pixels from buffer A       where the previous layer left them
wait for the end of the result;  swap A and B
```

## 11.2 Who owns which memory

The logic works in the DRAM and knows nothing of the processor's caches. What the processor has written must be *flushed* before the logic reads it, and what the logic has written must be *invalidated* before the processor reads it. The fewer maps both
sides touch, the less of this there is.

**With the head in the logic:**

| buffer | size | written by | read by | cache operation |
|---|---|---|---|---|
| headers of 18 layers | 0.97 MB | processor, once | logic | flush once |
| P3, P4, P5 | 0.72 MB | processor, every frame | logic, twice (one read per branch) | flush once per frame |
| two working maps | 2 × 0.51 MB | logic | logic | none |
| last words of a class layer, records | some bytes | logic | processor | invalidate |

The engine keeps its feature maps in its own cached memory as signed bytes; a short loop copies them into the DMA buffers and flips the sign bit, which takes 3 to 8 ms on one core. The buffers of the 8-bit network and the
inputs of the accelerator use the same scales, so no other conversion is needed.

**With all convolutions in the logic,** at 640 × 640:

| buffer | size | written by | read by | cache operation |
|---|---|---|---|---|
| headers of 69 layers | 3.52 MB | processor, once | logic | flush once |
| the image, one word per pixel | 3.28 MB | processor, every frame | logic | flush |
| five maps next to a maximum or an upsampling | 2.51 MB | both | both | invalidate before the processor reads, flush after it has written |
| all other maps of backbone and neck | 2.46 MB | logic | logic | none |
| two working maps of the head, records | 1.05 MB | logic | logic, processor (records) | invalidate the records |

Maps that only the logic touches share memory when their lifetimes do not overlap; laid side by side they would need 10.3 MB. Together the driver allocates 13 MB of contiguous memory.

The driver writes the DMA registers itself ([`pynq/y8pynq.py`](../pynq/y8pynq.py)) instead of using PYNQ's DMA class, which flushes the whole buffer before every transfer. One more reason for buffers of their own is a change in PYNQ: up to version
3.0 `flush` and `invalidate` work on a slice of a buffer, in version 4.0 always on the buffer as a whole. The driver is right with both, and the simulated board checks it with both (Section 9.5).

## 11.3 What travels

<p align="center"><img src="../figures/results/volume.png" width="100%"></p>

Where the cut between logic and processor lies decides what the processor has to read. All logits are 1.21 MB, all decoded boxes 134 KB, the candidates of a typical frame about
1 KB. The traffic between DRAM and logic is larger, but it never passes through the processor, and at 5 to 8 MB per frame it uses a few milliseconds of the bus. With all convolutions in the logic it is 40 MB per frame, or 270 MB/s, an eighth of the peak
rate of the DDR3 memory.

## 11.4 The frame time

<p align="center"><img src="../figures/diagrams/partitions.png" width="100%"></p>

<!-- table:system -->
| arrangement, 640 × 640 | processor, ms | logic, ms | frame latency, ms | faster by | frames per second, overlapped |
|---|---:|---:|---:|---:|---:|
| processor only | 1,219 to 1,371 |  | **1,219 to 1,371** | 1.0 × | 0.7 to 0.8 |
| head in logic, all logits returned | 774 to 885 | 65.8 | **840 to 951** | 1.5 × | 1.1 to 1.3 |
| gated head in logic, candidates returned | 772 to 878 | 40.1 | **812 to 918** | 1.5 × | 1.1 to 1.3 |
| all convolutions in logic, all logits returned | 13 to 38 | 175.9 | **188 to 214** | 6.5 × | 5.7 |
| all convolutions in logic, gated head | 10 to 31 | 150.2 | **160 to 181** | 7.6 × | 6.7 |
<!-- end -->

Processor times are those of the model in Section 3.4 (two cores for the network, one for what lies between the layers; low and high memory latency). Logic times are clock counts of the Verilog at 100 MHz, the clock of the file in
[`overlay/`](../overlay/README.md). Register accesses and cache maintenance of the driver come on top and can only be measured on a board. In the simulation of the overlay, DMA, bus and registers add 0.2 to 0.3 % to the clocks of the head. For the layers in
front of it the table has the counts of the overlay, which are 2 % above those of the accelerator alone: where only two or four words of a pixel are written, the DMA needs more clocks for addresses than for data.

### Amdahl's law, twice

The head takes about 36 % of the time of the processor-only version. Even an infinitely fast accelerator for the head would speed the detector up by a factor of 1.6 at most. The gated head reaches
almost all of this: what remains is the backbone and the neck.

The same engine can compute those as well, without a change in its Verilog: all 63 convolutions of YOLOv8n run on it, and the six additions of the backbone too. The processor hands over the pixels and keeps three maxima and two upsamplings, 10 to 31 ms of
work. The frame becomes **seven to eight times** faster than on the processor alone.

<p align="center"><img src="../figures/diagrams/frame.png" width="100%"></p>

### Two frames at once

Processor and logic can also work at the same time: while the logic computes the head of frame $n$, the processor is busy with the backbone of frame $n+1$. The latency of a frame stays, but the rate is set by the slower of the two.
With the head in logic this is the processor (1.1 to 1.3 frames per second); the logic is idle 95 % of the time, another way of saying that it should do more of the work.

### What the whole network needs beyond the head

**Channel ranges.** The modules of the backbone and the neck split maps and put them together again. In the processor engine such tensors are ranges of one buffer, so nothing is copied (Section 3.1), and the logic does the same. A range is not contiguous in
memory: some words of a pixel, then a gap up to the next one. The DMA takes the two numbers in a register of its own, 74h for reading and 78h for writing, and a layer still is three transfers.

<p align="center"><img src="../figures/diagrams/strides.png" width="100%"></p>

**Additions.** $`y = a + b - z`$, limited to 0…255, is a $`1\times1`$ convolution whose input holds both summands: two identity matrices side by side as weights, the zero point $`z`$ in the bias, and a table that limits instead of the SiLU. The two summands
always lie next to each other in one buffer, so one range holds both, and the sum goes back into the place of the second. The six layers cost 5 ms; on the processor six more maps would have to go through its caches.

**A program.** [`y8head/network_program.py`](../y8head/network_program.py) turns the network into 51 headers, 78 ranges in 34 buffers, and the list of steps; [`pynq/y8network.py`](../pynq/y8network.py) walks through the list. Width and height are filled in
when the program is loaded, so one file serves every size.

A photograph through the whole chain, in the simulation of the overlay. After every step the map in the DRAM is compared with the integer reference:

<!-- table:whole -->
| photograph `desk` | maps | candidates | against the reference | clocks, Verilog | clocks, gates of `y8head.bit` | ms at 100 MHz | MB on the bus |
|---|---:|---:|---|---:|---:|---:|---:|
| 320 × 320 | 56 | 27 | **equal** | 4,147,026 | 4,147,026 | 41.5 | 12.8 |
| 480 × 480 | 56 | 43 | **equal** | 8,715,793 |  | 87.2 | 24.3 |
| 640 × 640 | 56 | 63 | **equal** | 15,102,539 | 15,102,539 | 151.0 | 40.5 |
| 320 × 320, slow memory, whole buffers | 56 | 27 | **equal** | 5,576,805 |  | 55.8 | 12.8 |
| 320 × 320, without strided transfers | 56 | 27 | **equal** | 4,097,990 |  | 41.0 | 12.8 |
<!-- end -->

Here the backbone and the neck compute with integers as well, and the photograph has 63 candidates. In the figures of the other chapters, where only the head does, it has 60.

```bash
python sim/test_network.py --sizes 320 480 640 --slow
```

With a DMA that has no shapes, such as AMD's in the block design for Vivado, the driver notices it and lets the processor gather and scatter the ranges. The boxes are the same; the copies cost time.

## 11.5 Input size

<!-- table:sizes -->
| input | AP on COCO val2017, integer throughout | small objects | processor only, ms | head in logic, ms | all convolutions in logic, ms |
|---|---:|---:|---:|---:|---:|
| 640 × 640 | 36.1 | 17.4 | 1,219 to 1,371 | 812 to 918 | 160 to 181 |
| 480 × 480 | 33.7 | 13.3 | 694 to 785 | 464 to 527 | 92 to 103 |
| 320 × 320 | 27.6 | 6.2 | 308 to 353 | 205 to 236 | 43 to 48 |
<!-- end -->

From 640 to 480 pixels the detector loses 2.4 points of AP and needs 57 % of the time. At 320 it needs a quarter of the time and loses 8.5 points; the AP of small objects falls to about a third. The hardware is the same in all
rows, because the size of a map is a field in the header of a layer.

---
[Contents](README.md) · previous: [10 · Results](10-results.md) · next: [12 · On the board](12-board.md)
