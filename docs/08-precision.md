# 8 · Precision of the two branches

The class branch says *what*, the box branch says *where*. A class score only has to land on the right side of the others; a coordinate has to be right. Do the two branches need the same arithmetic? This chapter varies weights, activations and
coordinates separately, branch by branch, and reads the answer off at loose and at strict IoU.

## 8.1 The experiment

* **Saved features.** P3, P4 and P5 of every image come from the floating-point network and go into all versions of the head. Every difference is therefore caused by the head's arithmetic.
* **One cause at a time.** In the *sweeps* a single word loses bits. All other words of that branch keep 12 bits or more, and the other branch stays in floating point.
* **Then together.** The *combined* settings use 8-bit activations and the integer decoder, as the hardware does, and vary the weights of both branches.
* **The same images for all.** 143 pairs of settings run in one pass over the dataset. Scales come from other photographs (Section 4.2), no weight is retrained.
* **The usual protocol**: several classes per cell, threshold 0.001, NMS at an IoU of 0.7, up to 300 detections, AP averaged over IoU limits from 0.50 to 0.95.

```bash
python experiments/precision_study.py coco8 coco128 coco2017val
```

The settings that matter, side by side:

<!-- table:precision -->
COCO128, 128 images, floating-point features:

| head | AP | AP50 | AP75 | AP90 | mean IoU with float boxes | mean corner error, pixels |
|---|---:|---:|---:|---:|---:|---:|
| floating point | 45.60 | 61.07 | 48.52 | 27.23 |  |  |
| **8-bit baseline: every word 8 bits** | 45.45 | 61.02 | 48.16 | 27.41 | 0.9805 | 0.42 |
| **hardware: 10-bit box logits, 1/64 cell** | 45.42 | 60.98 | 48.68 | 26.27 | 0.9912 | 0.21 |
| 6-bit weights in both branches | 44.95 | 60.94 | 48.28 | 26.80 | 0.9803 | 0.49 |
| 4-bit class weights, box as in hardware | 44.55 | 59.33 | 48.15 | 25.51 | 0.9912 | 0.21 |
| the same, last class layer 8 bits | 44.84 | 59.76 | 48.89 | 25.39 | 0.9912 | 0.21 |
| 4-bit box weights, class as in hardware | 44.16 | 60.43 | 47.52 | 24.29 | 0.9459 | 1.41 |
| 4-bit weights in both branches | 43.51 | 59.06 | 46.47 | 23.82 | 0.9459 | 1.41 |
<!-- end -->

**Eight bits are enough.** With every word at 8 bits the loss is 0.15 points of 45.6, and the boxes overlap the floating-point ones with a mean IoU of 0.98. The hardware spends two more bits on each box logit and on each distance: AP hardly changes,
but the corners move half as far. With 4-bit weights in one branch the loss is one to one and a half points, and the two branches lose them in different places.

## 8.2 Weights

<p align="center"><img src="../figures/results/precision_bits.png" width="100%"></p>

<!-- table:weights -->
Change in points, COCO128:

| weight bits | box: AP | AP50 | AP75 | AP90 | class: AP | AP50 | AP75 | AP90 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | −4.52 | −1.73 | −4.88 | −6.78 | −3.14 | −4.48 | −2.08 | −1.78 |
| 4 | −1.20 | −0.55 | −0.72 | −1.61 | −1.08 | −1.76 | −0.83 | −1.27 |
| 5 | −0.49 | +0.05 | −0.86 | −0.74 | −0.56 | −0.62 | −0.19 | −1.32 |
| 6 | −0.13 | +0.17 | −0.49 | +0.03 | −0.14 | −0.32 | +0.78 | −0.48 |
| 7 | +0.03 | +0.15 | +0.26 | −0.40 | −0.24 | −0.24 | −0.28 | −0.27 |
| 8 | −0.07 | −0.07 | −0.08 | +0.08 | −0.04 | −0.06 | −0.06 | −0.06 |
<!-- end -->

* Down to 6 bits neither branch loses more than a quarter of a point.
* At 4 bits both lose a little over one point. The class branch loses it at every IoU limit, most of it already at 0.50 (1.8 points). The box branch loses 0.6 points at 0.50 and 1.6 at 0.90.
* At 3 bits the difference is plain: the box branch loses 1.7 points at an IoU of 0.50 and 6.8 at 0.90, the class branch 4.5 and 1.8.

## 8.3 Activations

<!-- table:activations -->
Change in points, COCO128:

| activation bits | box: AP | AP50 | AP75 | AP90 | class: AP | AP50 | AP75 | AP90 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | −0.94 | −0.52 | −0.23 | −1.80 | −2.67 | −3.42 | −2.57 | −2.69 |
| 5 | −0.72 | −0.35 | −0.08 | −0.83 | −1.78 | −2.36 | −1.82 | −2.39 |
| 6 | −0.31 | +0.11 | +0.48 | −1.13 | 0.00 | −0.26 | +0.27 | −0.82 |
| 7 | −0.23 | +0.04 | +0.27 | −0.28 | 0.00 | −0.04 | −0.29 | −0.39 |
| 8 | −0.05 | −0.04 | −0.08 | +0.06 | −0.03 | +0.06 | −0.19 | −0.30 |
| 10 | −0.09 | −0.01 | −0.76 | +0.10 | −0.05 | −0.02 | −0.14 | +0.17 |
<!-- end -->

Here the branches change roles. The box branch gets along with 5 bits and loses less than a point even with 4. The class branch needs 6, and with 4 it loses 2.7 points. Its second hidden layer explains this: it reaches values of 94 to 133 on the three
scales, twice as far as the box branch (49 to 51). A step that covers such a range is too coarse for the many small values below it.

## 8.4 Coordinates

Between the last convolution and the corner of a box lie three more words: the box logit, the entry of the exponential table, and the distance.

<p align="center"><img src="../figures/results/coordinates.png" width="100%"></p>

* **Box logits.** Steps of 2 and 1 (5 and 6 bits at a range of ±32) are far too coarse, a step of ½ costs half a point, a step of ¼ (8 bits) nothing measurable. The hardware takes 10 bits with a step of 1/16, the step of the exponential table. Half the range, ±16,
  would save a bit, but clips the largest logits: one box in a hundred then loses more than a tenth of its IoU.
* **Exponential table.** 6 bits are enough, 4 cost 0.4 points. The hardware has 12, which cost little: the table has 256 entries and sits in LUTs.
* **Distance.** Half cells (1 fraction bit) lose 4.4 points of AP, and 9.7 at an IoU of 0.90. From 1/16 cell on nothing is lost. The hardware rounds to 1/64, which is one eighth of a pixel on P3.

## 8.5 What strict IoU reveals

<p align="center"><img src="../figures/results/iou_profile.png" width="100%"></p>

The figure shows the loss as a share of the floating-point AP at each limit. A wrong score is wrong at every limit, so the class branch loses a few percent everywhere. A box that is slightly off still counts at 0.50 and no longer at 0.95: with 4-bit weights in the box
branch a fifth of the AP at 0.95 is gone, with 3-bit weights three fifths. AP50, the number that is quoted most often, would hardly have shown it.

## 8.6 The error in pixels

<p align="center"><img src="../figures/results/box_error.png" width="100%"></p>

The error of a distance is made in cells and therefore grows with the stride (Section 1.2): on P5 the corners move about four times as many pixels as on P3. The objects found there are larger, too, so their IoU suffers least. Small objects pay most for a coarse box branch: with
4-bit weights the boxes on P3 overlap the exact ones by 0.92, those on P5 by 0.97.

## 8.7 Both branches together

<p align="center"><img src="../figures/results/branch_grid.png" width="100%"></p>

The losses of the two branches are nearly independent: a pair loses a little less than the sum of its parts. The precision of each branch can therefore be chosen on its own, and the choice can follow the cost.

## 8.8 Bias correction

<!-- table:bias -->
Change of AP in points, COCO128:

| weights | box branch, plain rounding | with bias correction | class branch, plain rounding | with bias correction |
|---|---:|---:|---:|---:|
| 8 bit | −0.05 | −0.07 | −0.04 | −0.04 |
| 4 bit | −1.44 | −1.20 | −1.08 | −1.08 |
<!-- end -->

With 8 bits the correction of Section 4.2 changes nothing. With 4 bits it gives the box branch a quarter of a point back, most of it at strict IoU, and leaves the class branch as it is. It costs nothing in hardware, because it only changes the bias words.

## 8.9 What the hardware uses

| word | width | why not fewer bits | why not more |
|---|---|---|---|
| weights | 8 | below 8 bits a DSP slice still holds only two products (Section 4.5) | a third bit field would not fit into the slice |
| activations | 8 | the class branch needs 6; a 64-bit bus carries eight of them | memory and bus double |
| class logit | 8, step 1/16 | 7 would do; one more bit keeps the threshold fine | no gain |
| box logit | 10, step 1/16 | range ±32 without clipping, the step of the table | no gain |
| exponential | 12 | 6 would do; the table is small either way | no gain |
| distance | 4 + 6 | 1/16 cell would do; two more stages of the divider make the rounding error four times smaller | no gain |

**Where different precisions would pay.** The study answers the question of the project in an unexpected way. Candidate gating has already made the box branch cheap: it takes 3 % of a frame (Section 7.3). Fewer bits there would save nothing and cost exactly what this branch
is for, accurate boxes. The class branch sets the frame time, and it loses a moderate, even share of the AP. Low precision belongs there: 4-bit weights in multipliers made of LUTs (Section 5.6) would nearly halve the time of the head for about one point of AP, and keeping the
last class layer at 8 bits returns a third of that. So the branches do want different arithmetic: **8 bits for *where*, 4 bits for *what*.**

---
[Contents](README.md) · previous: [7 · Boxes only where needed](07-decoding-and-gating.md) · next: [9 · Verification](09-verification.md)
