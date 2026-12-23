# 3 · YOLOv8n on the processor alone

Before anything moves into logic, the whole detector runs on the two Cortex-A9 cores. This version is the baseline of the
project, it produces the feature maps that the accelerator receives, and it shows which part of the work is worth moving.
A slow baseline would make any accelerator look good, so this one is written for the processor it runs on.

The code is in [`ps/`](../ps/README.md): about 700 lines of C++ without dependencies.

## 3.1 The plan of one frame

<p align="center"><img src="../figures/diagrams/ps_engine.png" width="100%"></p>

The engine reads one model file with a flat list of operations (63 convolutions, 6 additions, 3 maximum filters, 2 upsamplings)
and executes them in order. Two versions share the same structure: 32-bit floating point and 8-bit integers. Five decisions make it
fast.

**1. Integers of 8 bits.** A NEON register holds 16 weights instead of 4, and the caches hold four times as much. Chapter 4 explains
the number format; the integer layers are *the same* layers that the accelerator executes, with equal results bit for bit.

**2. No copies between operations.** C2f blocks and the neck concatenate feature maps all the time. If two tensors that meet
in a concatenation are stored in one buffer from the start, one behind the other within each pixel, the concatenation costs nothing. A
tensor is then a *view*: a range of channels in a buffer whose pixels are `pitch` channels apart. The split of a C2f block is a
view as well, and the addition of a bottleneck happens in place. This has a condition: all tensors of a buffer use the same
scale and zero point. The calibration chooses them jointly, and the accuracy does not suffer (Chapter 10).

**3. Buffers that share memory.** A buffer is alive from the first operation that writes it to the last one that reads it. A
first-fit plan puts buffers with disjoint lifetimes into the same memory. All feature maps of the 8-bit network then need 2.7 MB instead of
the sum of all maps.

**4. A window is three runs of bytes.** For a $3\times3$ convolution the three input rows are copied once into padded lines. Every
window is then three contiguous runs of $3C$ bytes, at the borders too, and the inner loop knows nothing about rows, columns and borders.

**5. Decide before decoding.** After the head, the naive way evaluates 672,000 sigmoids and 537,600 exponentials per frame. The
threshold on the logit (Section 1.2) needs only comparisons, and only the few surviving cells are decoded.

<!-- table:post -->
| from logits to boxes, 8-bit version, one core | milliseconds |
|---|---:|
| every sigmoid, every softmax, then the threshold | 97.3 to 131.3 |
| threshold on the logit, then 4 × 16 table lookups per survivor | 2.6 to 7.3 |
<!-- end -->

## 3.2 The inner loop, clock by clock

Nearly all time goes into sums of products. The Cortex-A9 has no dot-product instruction and no 8-bit multiply-accumulate that ends in
32 bits. The shortest way is:

1. `vmull.s8`: eight products of 16 bits from the lower halves of two registers;
2. `vmlal.s8`: eight more from the upper halves, added on top. The sum still fits: $2\cdot127\cdot128=32{,}512<2^{15}$;
3. `vpadal.s16`: neighbouring pairs are added into four 32-bit sums.

Three instructions for 16 products, and that is 5.3 MAC per clock if nothing else happened. Loads have to happen too. The
kernel therefore computes *two pixels and four filters at a time*: the weights of a filter are loaded once and used for two pixels, the
activations are loaded once and used for four filters. One pass of the loop does 128 products with 24 arithmetic instructions
and 6 loads.

The Cortex-A9 issues NEON instructions in order, and a result is available only several clocks later. The order decides:

<p align="center"><img src="../figures/diagrams/neon_schedule.png" width="100%"></p>

The compiler's version of the same loop folds each product sum right after it is formed and waits 19 of 55 clocks. The version in
[`kernels.h`](../ps/kernels.h) starts the products of the next filter first, and folds the last filter of a pass at the beginning of the next
one. It never waits: 32 clocks for 128 products, **4 MAC per clock**.

Accumulators then take the rounding shift of Chapter 4, four channels at a time with `vmull.s32` and `vrshl.s64`, and the SiLU
table of 2,048 bytes, which stays in the level-1 cache.

## 3.3 Two cores

Each convolution splits its output rows between two threads. Rows need no synchronisation apart from the end of the layer, and both threads read the
same weights. The shared level-2 cache and the memory are the limit: published measurements of 8-bit networks on the same chip show a
speed-up of 1.92 from the second core (mean over four networks [7]). The estimates below use this factor.

## 3.4 How long does it take?

The times come from a model of the processor that executes the real machine code:

1. the ARM program runs in QEMU, an emulator that executes the instructions but knows nothing of time. A plugin of 100 lines
   ([`tbcount.c`](../ps/profile/tbcount.c)) counts how often each block of instructions runs and follows every memory access through a model of the
   two data caches;
2. [`a9model.py`](../ps/profile/a9model.py) schedules every block on the pipeline of the Cortex-A9 with the timing tables of ARM's reference manual [5, 6].
   QEMU also ends a block where a page of 4 KB ends; such pieces are joined first, or the cost of a loop would depend on where the linker has put it;
3. cache misses are charged with latencies measured on Zynq-7000 boards. Two published measurements disagree by a factor of four, depending on how
   well the prefetcher does [8, 9]; both are used and give the range.

<p align="center"><img src="../figures/results/ps_time.png" width="100%"></p>

<!-- table:ps -->
| version | MAC | memory | MAC per clock, one core | one core, s | two cores, s | frames per second |
|---|---:|---:|---:|---:|---:|---:|
| float32, 640 × 640 | 4,371 M | 23.0 MB | 1.03 | 7.63 to 11.20 | **3.97 to 5.83** | 0.2 to 0.3 |
| int8, 640 × 640 | 4,371 M | 8.2 MB | 2.95 | 2.35 to 2.64 | **1.22 to 1.37** | 0.7 to 0.8 |
| int8, 480 × 480 | 2,459 M | 6.0 MB | 2.92 | 1.34 to 1.51 | **0.70 to 0.79** | 1.3 to 1.4 |
| int8, 320 × 320 | 1,093 M | 4.4 MB | 2.94 | 0.59 to 0.68 | **0.31 to 0.35** | 2.8 to 3.2 |
<!-- end -->

As a cross-check: TensorFlow Lite with 8-bit ResNet-18 on a PYNQ-Z1 is reported at 1.05 s with two threads for 1.8 GMAC [7]. Scaled to
the 4.4 GMAC of YOLOv8n this is 2.5 s, twice the time of this engine.

## 3.5 What the baseline says

* **Integers are worth a factor of three to four** and cost a fraction of a point of AP.
* **The head takes 36 % of the time**, a little less than its 41 % share of the operations, because its maps are small enough
  for the caches. If the head took no time at all, a frame would still need two thirds of the time: this is Amdahl's law, and Chapter 11 meets it again.
* **Post-processing is free** when the threshold comes first.
* **Resolution is the strongest knob.** At 320 × 320 the detector runs at about 3 frames per second, and loses small objects. The other two lines are the splits of Chapter 5, which keep the same accuracy:

<p align="center"><img src="../figures/results/size_tradeoff.png" width="100%"></p>

## 3.6 Run it

On any machine with the ARM cross-compiler and QEMU:

```bash
sudo apt-get install g++-arm-linux-gnueabihf qemu-user
python sim/test_ps.py --images 2         # ARM binary in QEMU: 0 of 1,209,600 logits differ from the integer reference
```

On the board the same source compiles natively. The program prints wall-clock times for backbone, neck and head:

```bash
g++ -O3 -mcpu=cortex-a9 -mfpu=neon -std=c++17 -pthread ps/engine.cpp ps/glue.cpp ps/main.cpp -o y8ps
./y8ps yolov8n_int8.bin frame.rgb --threads 2 --repeat 5
```

---
[Contents](README.md) · previous: [2 · The PYNQ-Z2](02-pynq-z2.md) · next: [4 · Fixed point](04-fixed-point.md)
