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
COCO val2017, 5,000 images, floating-point features:

| head | AP | AP50 | AP75 | AP90 | mean IoU with float boxes | mean corner error, pixels |
|---|---:|---:|---:|---:|---:|---:|
| floating point | 37.33 | 52.55 | 40.54 | 18.84 |  |  |
| **8-bit baseline: every word 8 bits** | 37.01 | 52.32 | 40.23 | 18.37 | 0.9790 | 0.40 |
| **hardware: 10-bit box logits, 1/64 cell** | 37.24 | 52.46 | 40.47 | 18.71 | 0.9907 | 0.20 |
| 6-bit weights in both branches | 37.07 | 52.37 | 40.32 | 18.43 | 0.9794 | 0.47 |
| 4-bit class weights, box as in hardware | 36.35 | 50.96 | 39.71 | 18.30 | 0.9907 | 0.20 |
| the same, last class layer 8 bits | 36.70 | 51.45 | 40.07 | 18.53 | 0.9907 | 0.20 |
| 4-bit box weights, class as in hardware | 36.23 | 52.01 | 39.66 | 16.65 | 0.9444 | 1.31 |
| 4-bit weights in both branches | 35.33 | 50.62 | 38.96 | 16.15 | 0.9444 | 1.31 |
<!-- end -->

**Eight bits are enough, but not for everything.** With every word at 8 bits the loss is 0.3 points of 37.3, and 0.5 at an IoU of 0.90. Two more bits for each box logit and for each distance bring both down to 0.1, and the corners move half as far
(0.20 instead of 0.40 pixels). A coordinate needs a finer grid than a score. With 4-bit weights in one branch the loss is about one point, and the two branches lose it in different places.

## 8.2 Weights

<p align="center"><img src="../figures/results/precision_bits.png" width="100%"></p>

<!-- table:weights -->
Change in points, COCO val2017:

| weight bits | box: AP | AP50 | AP75 | AP90 | class: AP | AP50 | AP75 | AP90 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | −2.96 | −1.59 | −2.49 | −6.22 | −2.59 | −4.03 | −2.65 | −0.84 |
| 4 | −1.10 | −0.49 | −0.82 | −2.38 | −0.96 | −1.58 | −0.86 | −0.47 |
| 5 | −0.39 | −0.14 | −0.18 | −0.86 | −0.16 | −0.41 | −0.13 | +0.10 |
| 6 | −0.16 | −0.01 | −0.08 | −0.52 | −0.04 | −0.15 | −0.02 | +0.10 |
| 7 | −0.03 | +0.01 | −0.04 | −0.06 | −0.01 | −0.03 | +0.02 | +0.02 |
| 8 | 0.00 | −0.01 | +0.01 | +0.02 | −0.01 | −0.03 | +0.01 | +0.05 |
<!-- end -->

* Down to 6 bits hardly anything happens: 0.16 points for the box branch, 0.04 for the class branch. At 5 bits it is 0.4 and 0.2.
* At 4 bits both lose about a point, in different places: the box branch 0.5 points at an IoU of 0.50 and 2.4 at 0.90, the class branch 1.6 at 0.50 and 0.5 at 0.90.
* At 3 bits the difference is plain: 1.6 and 6.2 points for the box branch, 4.0 and 0.8 for the class branch.

## 8.3 Activations

<!-- table:activations -->
Change in points, COCO val2017:

| activation bits | box: AP | AP50 | AP75 | AP90 | class: AP | AP50 | AP75 | AP90 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | −0.59 | −0.31 | −0.35 | −1.35 | −2.09 | −3.31 | −2.23 | −0.69 |
| 5 | −0.24 | −0.15 | +0.01 | −0.68 | −1.06 | −1.78 | −1.13 | −0.20 |
| 6 | −0.14 | −0.04 | −0.05 | −0.46 | −0.28 | −0.45 | −0.29 | −0.04 |
| 7 | −0.05 | −0.01 | +0.01 | −0.19 | −0.07 | −0.13 | −0.06 | +0.06 |
| 8 | −0.03 | −0.01 | 0.00 | −0.17 | −0.03 | −0.08 | 0.00 | +0.07 |
| 10 | +0.01 | 0.00 | +0.01 | −0.04 | −0.01 | −0.02 | −0.01 | +0.02 |
<!-- end -->

Here the branches change roles. The box branch gets along with few bits and loses only 0.6 points with 4-bit activations. The class branch loses 2.1, and 1.1 with 5 bits; it needs at least 6. Its second hidden layer explains this: it reaches values of 94 to 133 on the
three scales, twice as far as the box branch (49 to 51). With few bits a step that covers such a range erases the small values, and a finer one clips the large ones.

## 8.4 Coordinates

Between the last convolution and the corner of a box lie three more words: the box logit, the entry of the exponential table, and the distance.

<p align="center"><img src="../figures/results/coordinates.png" width="100%"></p>

* **Box logits.** With a range of ±32, steps of 2, 1 and ½ (5, 6 and 7 bits) cost 4.1, 1.2 and 0.4 points, and 9.2, 3.1 and 1.1 at an IoU of 0.90. A step of ¼ (8 bits) costs 0.1. With the hardware's 10 bits and a step of 1/16, the step of the exponential table,
  nothing is lost. Half the range, ±16, would save a bit, but it clips the largest logits, and one box in a hundred then loses more than a tenth of its IoU.
* **Exponential table.** 6 bits are enough, 4 cost 0.1 points. The hardware has 12, which cost little: the table has 256 entries and sits in LUTs.
* **Distance.** Half cells (1 fraction bit) lose 4.1 points of AP, and 10.0 at an IoU of 0.90. Steps of 1/8 still cost 0.4 and 1.0, from 1/16 on hardly anything is lost. The hardware rounds to 1/64, which is one eighth of a pixel on P3.

## 8.5 What strict IoU reveals

<p align="center"><img src="../figures/results/iou_profile.png" width="100%"></p>

The figure shows the loss as a share of the floating-point AP at each limit. A wrong score is wrong at every limit, so the class branch loses a similar share at all of them: 1 to 4 % with 4-bit weights, 4 to 8 % with 3-bit weights. A box that is slightly off counts at
0.50 and no longer at 0.95: the loss of the box branch grows from 1 to 34 % with 4-bit weights and from 3 to 70 % with 3-bit weights. AP50, the number that is quoted most often, would hardly have shown it.

## 8.6 The error in pixels

<p align="center"><img src="../figures/results/box_error.png" width="100%"></p>

The error of a distance is made in cells and therefore grows with the stride (Section 1.2): on P5 the corners move about three times as many pixels as on P3. The objects found there are larger, too, so their IoU suffers least. Small objects pay most for a coarse box branch: with
4-bit weights the boxes on P3 overlap the exact ones by 0.91, those on P5 by 0.97.

## 8.7 Both branches together

<p align="center"><img src="../figures/results/branch_grid.png" width="100%"></p>

The losses of the two branches are nearly independent. With 4-bit weights the box branch alone loses 1.09 points of AP, the class branch 0.93, both together 2.01. The precision of each branch can therefore be chosen on its own, and the choice can follow the cost.

## 8.8 Bias correction

<!-- table:bias -->
Change of AP in points, COCO val2017:

| weights | box branch, plain rounding | with bias correction | class branch, plain rounding | with bias correction |
|---|---:|---:|---:|---:|
| 8 bit | 0.00 | 0.00 | −0.01 | −0.01 |
| 4 bit | −1.42 | −1.10 | −1.14 | −0.96 |
<!-- end -->

With 8 bits the correction of Section 4.2 changes nothing. With 4 bits it gives the box branch 0.3 points back (0.9 at an IoU of 0.90) and the class branch 0.2. It costs nothing in hardware, because it only changes the bias words.

## 8.9 What the hardware uses

| word | width | why not fewer bits | why not more |
|---|---|---|---|
| weights | 8 | below 8 bits a DSP slice still holds only two products (Section 4.5) | a third bit field would not fit into the slice |
| activations | 8 | the class branch needs 6 or 7; a 64-bit bus carries eight of them | memory and bus double |
| class logit | 8, step 1/16 | 6 would do for the AP; two more keep the threshold fine | no gain |
| box logit | 10, step 1/16 | range ±32 without clipping, the step of the table | no gain |
| exponential | 12 | 6 would do; the table is small either way | no gain |
| distance | 4 + 6 | 1/16 cell would do; two more stages of the divider make the rounding error four times smaller | no gain |

**Where different precisions would pay.** The study answers the question of the project in an unexpected way. Candidate gating has already made the box branch cheap: it takes 3 % of a frame (Section 7.3). Fewer bits there would save nothing and cost exactly what this branch
is for, accurate boxes. The class branch sets the frame time, and it loses a moderate, even share of the AP. Low precision belongs there: 4-bit weights in multipliers made of LUTs (Section 5.6) would nearly halve the time of the head for about one point of AP, and keeping the
last class layer at 8 bits returns a third of that. So the branches do want different arithmetic: **8 bits for *where*, 4 bits for *what*.**

---
[Contents](README.md) · previous: [7 · Boxes only where needed](07-decoding-and-gating.md) · next: [9 · Verification](09-verification.md)
