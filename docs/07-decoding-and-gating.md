# 7 · Boxes only where they are needed

The second half of the accelerator turns logits into boxes, and it uses the result of one branch to skip most of the other. This chapter
explains the decoder, the candidate gating, and what the confidence threshold and the candidate limit do to accuracy and time.

## 7.1 The box decoder

<p align="center"><img src="../figures/diagrams/box_decoder.png" width="100%"></p>

The decoder receives the 64 box logits of a cell in 16 groups of four. While one side (four groups) is recorded and its maximum forms, the previous
side is replayed against the exponential table. Sums, division and corner follow in a pipeline, so a box leaves every 16 clocks without any pause between sides.

* **No multiplier.** $`\sum i\,e_i`$ has factors from 0 to 15. Four bins arrive together; with $i=4g+k$ the sum splits into
  $`4g\sum e+\left(e_1+2e_2+3e_3\right)`$, and $4g$ is 0, 4, 8 or 12: shifts and additions.
* **No divider core.** The quotient has ten bits. Ten stages each compare, subtract and shift, and every stage is one adder wide.
* **Rounding built in.** Adding $D$ to the dividend $2^{7}N$ and dividing by $2D$ rounds to the nearest 1/64 cell.

The complete unit takes 1,200 LUT and no DSP slice. The worst error against the exact softmax mean, over 16,000 random sides, is 0.012 cells;
on real logits the decoded boxes overlap the exact ones with a mean IoU of 0.996 (Chapter 8).

## 7.2 What the class branch knows

The class filter keeps the best class of each cell and compares its logit with the threshold. On the example photograph:

<p align="center"><img src="../figures/diagrams/gating.png" width="100%"></p>

60 of 8,400 cells are candidates. The 64 box logits of the other 8,340 cells would be computed, transferred and thrown away.

## 7.3 Skipping cells without touching the arithmetic

A box logit of one cell needs a $1\times1$ convolution of that cell, then a $3\times3$ convolution and another $3\times3$ convolution before it. Going backwards from a set
$M$ of candidates:

| layer | output needed at | input needed at |
|---|---|---|
| box layer 3 ($1\times1$) | $M$ | $M$ |
| box layer 2 ($3\times3$) | $M$ | $D$ = $M$ and its eight neighbours |
| box layer 1 ($3\times3$) | $D$ | the feature map from the neck (available anyway) |

Both sets are bit planes with one bit per cell. After the class layers the unit `marks` clears them and replays the candidate list. During a box layer the
controller looks at the bit of the current cell. If it is 0, the cell costs one clock instead of 64 to 512.

The results are exact, not approximate: each computed logit is the one that the dense network computes.

**Compact maps.** Box layer 1 returns only the cells in $D$, one after the other, so the map that goes to DRAM and back shrinks with the number of candidates. When the
next layer reads it, the loader knows from the same bit plane which cell the next word belongs to, and it writes it to the place where the cell would have been. The address
calculation of the windows does not change.

**Order of work.** Class branch, marks, box branch, scale by scale. If a scale has no candidate at all, the trailer of the class filter says so and the driver does not even
send the three box layers.

<p align="center"><img src="../figures/results/gating_clocks.png" width="100%"></p>

<!-- text:gating -->
On COCO val2017 a frame has 35 candidates on average at a threshold of 0.25, and the box branch computes 115 of 8,400 cells in its first layer. The mean frame takes 32.1 ms instead of 52.6 ms, and 99 % of the frames take less than 33.4 ms. Even at a threshold of 0.001, where 484 cells are candidates, the gated head is 35 % faster than the dense one. The class branch takes 31.1 ms in every case.
<!-- end -->

With gating the class branch takes over nine tenths of the time of a frame. Any further improvement of the head has to start there, for instance with the 4-bit
multipliers of Section 5.6.

## 7.4 The confidence threshold

The threshold appears in two roles. For *measuring* accuracy it is set very low (0.001), so that the precision-recall curve is complete. For *using* the detector it is set to
a value such as 0.25, so that false alarms stay rare. The hardware sees only a number in the logit domain, $16\ln\frac{\tau}{1-\tau}$ rounded down.

<p align="center"><img src="../figures/results/thresholds.png" width="100%"></p>

<!-- table:thresholds -->
COCO val2017, 5,000 images, hardware arithmetic, means per frame, NMS time on one Cortex-A9 core (model):

| threshold | AP | recall (AR) | candidates, mean | largest | NMS comparisons | NMS, ms | detections | head, ms, mean | 99 % of frames below |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 36.6 | 55.0 | 484 | 3,861 | 8,162 | 0.75 | 137 | 34.4 | 39.5 |
| 0.005 | 36.5 | 53.1 | 248 | 2,403 | 3,703 | 0.35 | 69 | 33.5 | 37.1 |
| 0.01 | 36.4 | 51.7 | 182 | 1,841 | 2,240 | 0.22 | 47 | 33.2 | 36.3 |
| 0.05 | 35.5 | 46.4 | 85 | 798 | 460 | 0.063 | 16 | 32.6 | 34.5 |
| 0.1 | 34.4 | 43.0 | 60 | 496 | 218 | 0.037 | 10 | 32.4 | 34.0 |
| 0.25 | 31.3 | 36.5 | 35 | 320 | 86 | 0.019 | 5 | 32.1 | 33.4 |
| 0.5 | 25.9 | 28.5 | 21 | 197 | 36 | 0.010 | 3 | 31.8 | 32.9 |
<!-- end -->

* **Up to 0.01 the threshold costs almost nothing.** AP falls from 36.6 to 36.4, although three fifths of the candidates and three quarters of the comparisons disappear. Recall falls earlier, from 55.0 to 51.7: what gets lost are unsure
  detections far down the ranking, which find an object now and then but add little area under the curve.
* **At 0.25 AP is five points lower.** This is the price of an operating point with few false alarms. Every detector pays it, in floating point as well; the hardware has no part in it.
* **NMS is cheap once the candidates are few.** On the Cortex-A9 a candidate costs 0.4 µs (sigmoid and sorting) and a comparison of two boxes 0.07 µs ([`experiments/post_profile.py`](../experiments/post_profile.py)). The comparisons grow faster
  than the candidates: 35 candidates need 86 comparisons, 484 need 8,162. At a threshold of 0.25 the processor is done after 0.02 ms, and even the measuring threshold of 0.001 costs less than a millisecond.
* **The time of the head hardly depends on the threshold.** It lies between 31.8 and 34.4 ms on average, because the class branch has to look at every cell in any case.

## 7.5 The candidate limit

Memory for candidates is finite. The list in the accelerator holds 1,024 entries per scale, and an overflow is reported in the trailer. How many are needed?

<!-- table:limits -->
COCO val2017, the best K candidates of a frame go into NMS:

| K | AP at threshold 0.001 | recall (AR) | NMS comparisons | NMS, ms | AP at threshold 0.01 | NMS comparisons |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 20.12 | 21.7 | 9 | 0.004 | 20.12 | 9 |
| 25 | 27.31 | 31.2 | 32 | 0.011 | 27.30 | 31 |
| 50 | 31.86 | 38.6 | 91 | 0.024 | 31.83 | 82 |
| 100 | 34.60 | 44.7 | 292 | 0.055 | 34.54 | 220 |
| 200 | 35.97 | 49.7 | 969 | 0.13 | 35.84 | 561 |
| 300 | 36.35 | 51.9 | 1,883 | 0.22 | 36.18 | 922 |
| 500 | 36.56 | 53.8 | 4,036 | 0.39 | 36.36 | 1,555 |
| 1,000 | 36.63 | 54.9 | 7,829 | 0.70 | 36.39 | 2,191 |
<!-- end -->

With the best 300 candidates the loss is 0.3 points, with 500 it is below 0.1. At a threshold of 0.25 the most crowded of the 5,000 photographs has 320 candidates on all scales together, so the list never fills.

Keeping the best $K$ needs a sort or a heap in hardware, a threshold needs one comparator. A threshold of 0.01 alone already brings the mean to 182 candidates, with a loss of 0.25 points. The accelerator therefore filters by threshold only,
and the limit remains what it is: a protection against overflow.

## 7.6 One class per cell

The usual evaluation protocol lets a cell report several classes. The filter keeps one, so that a cell gives one record and a scale one list. Four candidates in ten disappear, and it costs

<!-- table:single -->
| floating point | COCO8 | COCO128 | VOC2007 test | COCO val2017 |
|---|---:|---:|---:|---:|
| several classes per cell | 72.44 | 45.60 | 60.99 | 37.33 |
| best class per cell | 72.67 | 44.45 | 60.36 | 36.71 |
| difference | +0.23 | −1.15 | −0.63 | −0.63 |
<!-- end -->

in AP on the datasets of this repository. If several classes per cell are wanted, the dense mode returns all logits.

---
[Contents](README.md) · previous: [6 · The accelerator](06-accelerator.md) · next: [8 · Precision of the two branches](08-precision.md)
