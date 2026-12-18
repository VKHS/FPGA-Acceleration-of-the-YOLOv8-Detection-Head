# 1 · YOLOv8n and its detection head

This chapter takes the detector apart until every number that the hardware has to produce is defined. It ends with the
reference implementation that all later chapters are measured against.

## 1.1 The network in one picture

<p align="center"><img src="../figures/diagrams/network.png" width="100%"></p>

YOLOv8n is the smallest member of the YOLOv8 family. A photograph is scaled so that its longer side has 640 pixels and is
centred on a grey 640 × 640 square ("letterbox"). Three parts follow:

| part | task | convolutions | weights | multiply-accumulates (MAC) |
|---|---|---|---|---|
| backbone | five halvings of the resolution, features from edges to objects | 27 | 1.27 M | 1,578 M |
| neck | mixes coarse and fine maps, down and up again | 18 | 0.98 M | 983 M |
| head | two small networks on each of three maps: *what* and *where* | 18 | 0.90 M | 1,811 M |
| **sum** | | **63** | **3.15 M** | **4,371 M** |

The building blocks are few, and that is good news for hardware:

* **Conv**: convolution, batch normalisation, SiLU. After training the normalisation is a factor and an offset per channel,
  so it is folded into weights and bias and disappears. Only $3\times3$ kernels (stride 1 or 2) and $1\times1$ kernels occur.
* **C2f**: a $1\times1$ convolution, a split of the channels into two halves, one or two *bottlenecks* (two $3\times3$
  convolutions each, in the backbone with a residual addition), a concatenation of **all** intermediate results and a final
  $1\times1$ convolution.
* **SPPF**: three $5\times5$ maximum filters in a row, concatenated with their input.
* **Neck**: nearest-neighbour upsampling by two, concatenation, C2f.

The activation function is $\mathrm{SiLU}(x)=x/(1+e^{-x})$. Its smallest value is −0.278, so activations are almost, but not
quite, non-negative. Chapter 4 uses this.

## 1.2 The head: two questions for 8,400 cells

<p align="center"><img src="../figures/diagrams/head.png" width="100%"></p>

The neck delivers three feature maps. Each position of a map is a *cell* that may report one object:

| map | cells | one cell covers | channels | finds |
|---|---|---|---|---|
| P3 | 80 × 80 = 6,400 | 8 × 8 pixels | 64 | small objects |
| P4 | 40 × 40 = 1,600 | 16 × 16 pixels | 128 | medium objects |
| P5 | 20 × 20 = 400 | 32 × 32 pixels | 256 | large objects |
| | **8,400** | | | |

On every map two independent branches of three convolutions run side by side:

* the **class branch** (80 channels wide) ends in 80 *class logits* per cell, one for each COCO class;
* the **box branch** (64 channels wide) ends in 64 *box logits* per cell, sixteen for each side of the box.

The branches share no weights and no intermediate result. This is what makes the question of this project possible: give
each branch the arithmetic that it needs, and compute each branch only where it is needed.

### Class logits

The score of class $c$ is $`p_c=\sigma(z_c)=1/(1+e^{-z_c})`$. There is no separate "objectness"; a cell is a *candidate* if its
best score exceeds a threshold $\tau$. Because the sigmoid is monotonic, the test needs no sigmoid at all:

```math
p_c>\tau\quad\Longleftrightarrow\quad z_c>\ln\frac{\tau}{1-\tau}.
```

### Box logits: a distribution for every side

YOLOv8 does not predict a distance as one number. For each of the four sides (left, top, right, bottom) it predicts a
probability for each of sixteen distances $0,1,\dots,15$, measured in cells from the cell's centre, and takes the mean. This is
the *distribution focal loss* (DFL) representation [1]:

```math
d=\sum_{i=0}^{15} i\,\frac{e^{z_i}}{\sum_{j=0}^{15}e^{z_j}}.
```

With the cell centre $`(c_x+\tfrac12,\ c_y+\tfrac12)`$ and the stride $`S\in\{8,16,32\}`$ the corners in pixels are

```math
x_1=(c_x+\tfrac12-d_\text{left})\,S,\quad y_1=(c_y+\tfrac12-d_\text{top})\,S,\quad x_2=(c_x+\tfrac12+d_\text{right})\,S,\quad y_2=(c_y+\tfrac12+d_\text{bottom})\,S.
```

Two consequences for hardware: a side needs an exponential function and a division, and an error of $\varepsilon$ cells becomes
$\varepsilon S$ pixels, so the same arithmetic error is four times as large on P5 as on P3. Chapter 7 builds this unit without a
multiplier; Chapter 8 measures how exact it has to be.

### Non-maximum suppression

Neighbouring cells report the same object. Greedy non-maximum suppression (NMS) sorts the candidates by score, keeps the best
one and removes every other candidate of the same class whose overlap (intersection over union, IoU) with it exceeds 0.7, then
continues with the next survivor. The work depends on the image and is full of decisions, with few operations: it stays on the
processor in every version of this repository.

## 1.3 Where the operations are

<p align="center"><img src="../figures/results/operations.png" width="100%"></p>

Three facts shape the rest of the project:

1. **The head is the largest part**: 41 % of the operations with 28 % of the weights. Moving it into logic is worth more than
   moving any other single part.
2. **P3 is two thirds of the head.** A weight of the P3 branches is used 6,400 times per frame, a weight of P5 400 times.
   Bandwidth for weights is therefore no problem, arithmetic is.
3. **The class branch is heavier than the box branch** (1,054 M against 757 M), and its result decides whether the other branch
   is needed: a typical photograph has a few dozen candidates among 8,400 cells.

## 1.4 The reference

The project starts with a reference that every later version has to reproduce. It is built in the folder
[`y8head/`](../y8head/README.md), without PyTorch:

* [`weights.py`](../y8head/weights.py) reads the published checkpoint `yolov8n.pt` (its SHA-256 is checked) with a restricted
  unpickler that can create arrays and nothing else, and folds the batch normalisation;
* [`graph.py`](../y8head/graph.py) holds the network as one flat list of operations. The ONNX builder, the 8-bit network, the ARM
  engine, the clock model and the tables of this documentation all read this list;
* [`onnx_model.py`](../y8head/onnx_model.py) writes two ONNX graphs, *pixels → P3, P4, P5* and *P3, P4, P5 → logits*, so that feature
  maps can be saved, changed and fed into any version of the head;
* [`evaluate.py`](../y8head/evaluate.py) does NMS and average precision.

How close is it? The same photographs through the official package (`ultralytics` 8.4, PyTorch) and through this code:

<!-- table:official -->
| compared on 8 photographs | largest difference |
|---|---|
| feature maps P3, P4, P5 (values up to 12) | 2.6e-05 |
| box coordinates of all 8,400 cells | 0.0022 pixels |
| class scores | 3.9e-06 |
<!-- end -->

The evaluation code gives the same average precision as `pycocotools` to six digits on COCO8, COCO128 and COCO val2017
([`results/check_ap.json`](../results/check_ap.json)), and the floating-point network reaches the published accuracy of YOLOv8n on COCO
val2017, 37.3 % AP.

```bash
python experiments/float_reference.py coco8 coco128         # accuracy of the reference
python experiments/check_official.py dump                   # then "compare" in an environment with ultralytics
python sim/vectors.py --index 0 --out build/frame.bin       # feature maps and expected words of one photograph
```

### Average precision in two sentences

A detection is a hit if its class is right and its IoU with a still unmatched object reaches a limit; average precision (AP) is the
area under the precision-recall curve, averaged over classes. *AP* without a number averages over the limits 0.50, 0.55, …, 0.95;
AP50, AP75 and AP90 use a single limit. A wrong class hurts all of them alike, while a box that is slightly off hurts only
the strict ones. This difference is the measuring instrument of Chapter 8.

---
[Contents](README.md) · next: [2 · The PYNQ-Z2](02-pynq-z2.md)
