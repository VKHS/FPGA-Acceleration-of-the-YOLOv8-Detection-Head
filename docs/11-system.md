# 11 · The system: processor and logic together

An accelerator is as fast as the system around it. This chapter connects the engine to the processor, follows the data, and asks how much faster the whole detector becomes.

## 11.1 The overlay

<p align="center"><img src="../figures/diagrams/block_design.png" width="100%"></p>

The overlay in [`overlay/`](../overlay/README.md) uses two ports of the processing system. Over **GP0** the processor reads and writes registers, 32 bits at a time; over **HP0** the logic reads and writes the DRAM, 64 bits per clock in
each direction, without the processor.

* **One DMA** moves everything. One channel reads headers and pixels from DRAM, the other writes results back. It asks for up to 64 words in advance, in bursts of at most 16, so that a slow answer of the memory does not stop the accelerator.
* **It has the registers of AMD's AXI DMA** in direct mode (control, status, address, length), plus counters for the clocks in which a layer is in work. The same driver runs with the block design of [`vivado/`](../vivado/README.md), where AMD's DMA and
  interconnect take this place.
* **The accelerator has no registers.** Its configuration travels in front of the data, so configuration and data cannot get out of step.
* **The end of a result is unknown in advance** (compact maps, candidates). The receiver is started with room for the largest map, and TLAST ends the transfer; the length register then tells how many bytes have come.

<!-- table:overlay -->
| the overlay, after place and route |  | share of the XC7Z020 |
|---|---|---|
| look-up tables | 16,419 of 106,400 halves | 15 % |
| flip-flops | 13,387 of 106,400 | 13 % |
| DSP48E1 | 148 of 220 | 67 % |
| block RAM, 36 Kb | 79 of 140 | 56 % |
| clock | 127 MHz possible, **100 MHz used** |  |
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

| buffer | size | written by | read by | cache operation |
|---|---|---|---|---|
| headers of 18 layers | 0.97 MB | processor, once | logic | flush once |
| P3, P4, P5 | 0.72 MB | processor, every frame | logic, twice (one read per branch) | flush once per frame |
| two working maps | 2 × 0.51 MB | logic | logic | none |
| last words of a class layer, records | some bytes | logic | processor | invalidate |

The working maps never touch the processor's caches. This is the reason why the driver writes the DMA registers itself
([`pynq/y8pynq.py`](../pynq/y8pynq.py)) instead of using PYNQ's DMA class, which flushes the whole buffer before every transfer.

The engine keeps its feature maps in its own cached memory as signed bytes; a short loop copies them into the DMA buffers and flips the sign bit, which takes 3 to 8 ms on one core. The buffers of the 8-bit network and the
inputs of the accelerator use the same scales, so no other conversion is needed.

## 11.3 What travels

<p align="center"><img src="../figures/results/volume.png" width="100%"></p>

Where the cut between logic and processor lies decides what the processor has to read. All logits are 1.21 MB, all decoded boxes 134 KB, the candidates of a typical frame about
1 KB. The traffic between DRAM and logic is larger, but it never passes through the processor, and at 5 to 8 MB per frame it uses a few milliseconds of the bus.

## 11.4 The frame time

<p align="center"><img src="../figures/diagrams/partitions.png" width="100%"></p>

<!-- table:system -->
| arrangement, 640 × 640 | processor, ms | logic, ms | frame latency, ms | faster by | frames per second, overlapped |
|---|---:|---:|---:|---:|---:|
| processor only | 1,219 to 1,371 |  | **1,219 to 1,371** | 1.0 × | 0.7 to 0.8 |
| head in logic, all logits returned | 774 to 885 | 52.6 | **827 to 938** | 1.5 × | 1.1 to 1.3 |
| gated head in logic, candidates returned | 772 to 878 | 32.1 | **804 to 910** | 1.5 × | 1.1 to 1.3 |
| all convolutions in logic | 13 to 26 | 136.1 | **149 to 162** | 8.2 × | 7.3 |
| all convolutions in logic, gated head | 10 to 19 | 115.5 | **126 to 134** | 9.7 × | 8.7 |
<!-- end -->

Processor times are those of the model in Section 3.4 (two cores, low and high memory latency), logic times are clock counts of the Verilog at 125 MHz. Register accesses and cache
maintenance of the driver come on top; in the simulation of the overlay, DMA, bus and registers add 0.2 to 0.3 % to the clocks of the head. The file in [`overlay/`](../overlay/README.md) runs its logic at 100 MHz, to leave a margin: the gated head then takes 40 ms instead of 32, and the frame one percent longer.

### Amdahl's law, twice

The head takes about 36 % of the time of the processor-only version. Even an infinitely fast accelerator for the head would speed the detector up by a factor of 1.6 at most. The gated head reaches
almost all of this: what remains is the backbone and the neck.

The same engine can compute those as well. All 63 convolutions of YOLOv8n run on it without a change in the hardware (Chapter 10). The processor then keeps the operations between the
convolutions (pooling, upsampling, additions), which take 10 to 20 ms. The frame becomes about **ten times** faster than on the processor alone.

### Two frames at once

Processor and logic can also work at the same time: while the logic computes the head of frame $n$, the processor is busy with the backbone of frame $n+1$. The latency of a frame stays, but the rate is set by the slower of the two.
With the head in logic this is the processor (1.1 to 1.3 frames per second); the logic is idle 96 % of the time, another way of saying that it should do more of the work.

### What the last version still needs

When all convolutions run in logic, many of them read or write a range of channels inside a shared buffer (Section 3.1). Such a view is not contiguous in memory: 2.2 MB of reads and 5.1 MB of writes per frame are strided. A DMA
with two-dimensional transfers handles this without copies; with a plain DMA the processor would have to gather and scatter the data. This is the one addition to the block design that the last row of the table assumes.

## 11.5 Input size

<!-- table:sizes -->
| input | AP on COCO val2017, integer throughout | small objects | processor only, ms | dense head in logic, ms | all convolutions in logic, ms |
|---|---:|---:|---:|---:|---:|
| 640 × 640 | 36.1 | 17.4 | 1,219 to 1,371 | 827 to 938 | 149 to 162 |
| 480 × 480 | 33.7 | 13.3 | 694 to 785 | 472 to 539 | 86 to 93 |
| 320 × 320 | 27.6 | 6.2 | 308 to 353 | 209 to 241 | 40 to 43 |
<!-- end -->

From 640 to 480 pixels the detector loses 2.4 points of AP and needs 57 % of the time. At 320 it needs a quarter of the time and loses 8.5 points; the AP of small objects falls to about a third. The hardware is the same in all
rows, because the size of a map is a field in the header of a layer.

---
[Contents](README.md) · previous: [10 · Results](10-results.md) · next: [12 · On the board](12-board.md)
