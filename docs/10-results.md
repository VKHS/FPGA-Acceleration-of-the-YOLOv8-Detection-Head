# 10 · Results: from simple to medium datasets

This chapter collects what the finished design does: first on eight images, where every number can be checked by hand, then on 128, then on
5,000. The same scripts run on all of them.

## 10.1 The datasets

| dataset | images | why it is here |
|---|---:|---|
| **COCO8** | 8 | the smoke test: seconds for an accuracy run, minutes for the simulation of every clock |
| **COCO128** | 128 | small enough to try many settings, large enough to see a trend; YOLOv8n has seen these images in training |
| **VOC2007 test** | 4,952 | photographs of another origin; 20 classes that COCO knows too |
| **COCO val2017** | 5,000 | the benchmark on which YOLOv8n is published |

On 8 or 128 images the AP of a single run says little about the detector, because a handful of objects decides about a class. What they show reliably is the *difference* between two versions on the same
images. Absolute numbers come from the last two rows.

## 10.2 Accuracy

Three versions of the detector, one class per cell as in the hardware:

* **floating point**: the reference of Section 1.4;
* **integer head**: feature maps from the floating-point backbone and neck, then the integer arithmetic of the accelerator, bit for bit. This isolates what the head costs;
* **integer throughout**: 8-bit integers from the pixels to the boxes, as on the board.

<p align="center"><img src="../figures/results/datasets.png" width="100%"></p>

<!-- table:datasets -->
| dataset | images | objects | float AP | AP50 | AP75 | integer head AP | AP75 | integer throughout AP | AP75 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COCO8 | 8 | 30 | 72.67 | 90.34 | 79.08 | 71.61 | 79.09 | 70.95 | 76.81 |
| COCO128 | 128 | 929 | 44.45 | 59.46 | 47.39 | 44.31 | 47.57 | 43.25 | 47.59 |
| VOC2007 test | 4,952 | 12,032 | 60.36 | 81.72 | 67.01 | 60.28 | 66.94 | 59.72 | 66.48 |
| COCO val2017 | 5,000 | 36,335 | 36.71 | 51.64 | 39.87 | 36.64 | 39.81 | 36.13 | 39.18 |
<!-- end -->

**The integer head costs almost nothing.** On COCO val2017 it is 0.07 points below floating point, and 0.1 at an IoU of 0.90; on VOC2007, photographs of another origin, 0.08 and 0.3. Integers in the backbone and the neck take half a
point more on both, because every one of the 45 layers before the head adds its rounding errors. On the small datasets the same steps look larger: on COCO8 a single object moves the AP by a point.

## 10.3 On photographs

<p align="center"><img src="../figures/results/qualitative.png" width="100%"></p>

Solid boxes come from the integer head and decoder, dashed ones from floating point. On these five photographs the integer head finds 27 of 29 objects; the two others, a second box on the airplane and a traffic light, had scores of 0.256 and 0.259
in floating point and end just below the threshold of 0.25. The corners of all other boxes differ by 0.26 pixels on average. The one difference that can be seen is the right edge of the large chair, which moves by 8 pixels.

## 10.4 Time of the head

<!-- table:clocks -->
Clocks of the RTL for the example photograph, 60 candidates:

| scale | branch | dense | gated |  |
|---|---|---:|---:|---:|
| P3 | class | 2,577,363 | 2,577,551 | 100 % |
| P3 | box | 1,753,341 | 77,702 | 4 % |
| P4 | class | 918,739 | 919,012 | 100 % |
| P4 | box | 656,845 | 67,446 | 10 % |
| P5 | class | 386,091 | 386,314 | 100 % |
| P5 | box | 288,333 | 60,923 | 21 % |
| **all** |  | **6,580,712** | **4,088,948** | **62 %** |
|  | milliseconds at 125 MHz | 52.6 | 32.7 |  |
<!-- end -->

The class branch costs the same in both modes. The box branch shrinks with the number of candidates, most of all on P3, the largest map. Across the datasets:

<!-- table:gated -->
| dataset, threshold 0.25 | images | candidates | cells of the box branch | clocks, mean | ms, mean | ms, 99 % | ms, slowest frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| COCO8 | 8 | 17 | 62 | 3.978 M | **31.8** | 32.6 | 32.6 |
| COCO128 | 128 | 34 | 109 | 4.006 M | **32.0** | 33.3 | 33.3 |
| COCO val2017 | 5,000 | 35 | 115 | 4.014 M | **32.1** | 33.4 | 34.5 |
<!-- end -->

The mean hardly changes from one dataset to the next, because the class branch sets the pace: it takes 31.1 of the 32 ms. Between an empty scene and the fullest one lie three and a half milliseconds. The slowest of 5,000 photographs needs 34.5 ms, so the head
can be planned with a fixed time although its work depends on the image.

## 10.5 All 63 convolutions on the same hardware

The engine was designed for the head, but nothing in it knows what a head is. Every convolution of YOLOv8n, sent as a packet, runs on the Verilog and returns the words of the integer reference:

<!-- table:network -->
| part | convolutions | MAC | clocks of the RTL | ms at 125 MHz | use of the array |
|---|---:|---:|---:|---:|---:|
| backbone | 27 | 1,578 M | 6,641,461 | 53.1 | 82 % |
| neck | 18 | 983 M | 3,786,346 | 30.3 | 90 % |
| head | 18 | 1,811 M | 6,580,712 | 52.6 | 96 % |
| **all** | 63 | 4,371 M | **17,008,519** | **136.1** | 89 % |
<!-- end -->

The head fills the array best, because the machine was built for it. Nearly half of the clocks that the backbone loses are those of the very first layer: its input has 3 channels for 8 lanes, and loading the 409,600 pixels takes as long as
computing with them. Most of the others come from $1\times1$ layers whose 32, 48 or 80 channels do not fill the 72 lanes of Section 5.4.

These are the clocks of the accelerator alone, with a memory that delivers a word in every clock. [Section 11.4](11-system.md#114-the-frame-time) follows the same layers through the driver, the DMA and the bus of the overlay, together with the six additions of
the backbone, which are layers there as well.

## 10.6 Resources

<!-- table:synthesis -->
| block | LUT | FF | CARRY4 | DSP | BRAM36 |
|---|---:|---:|---:|---:|---:|
| `y8_dsp_pair` | 0 | 16 | 0 | 2 | 0 |
| `y8_mac_array` | 2,706 | 2,290 | 782 | 144 | 0 |
| `y8_linebuf` | 1,171 | 1,977 | 1 | 0 | 12 |
| `y8_weights` | 46 | 4,729 | 0 | 0 | 64 |
| `y8_requant` | 211 | 107 | 9 | 1 | 0.5 |
| `y8_class_filter` | 81 | 72 | 9 | 0 | 1 |
| `y8_marks` | 1,256 | 358 | 14 | 0 | 0 |
| `y8_box_decoder` | 1,191 | 1,099 | 117 | 0 | 0 |
| `y8_fifo` | 103 | 25 | 6 | 0 | 0 |
| **accelerator** | **8,970** | **12,162** | **1,088** | **148** | **79** |
| share of the XC7Z020 | 17 % | 11 % |  | 67 % | 56 % |
<!-- end -->

The multiplications take two thirds of the DSP slices and hardly any logic. Nearly half of the chip's block RAM is weight memory. What is special about a *detection head* (class filter, marks, box decoder) costs 2,500 LUT, one block RAM and no DSP slice, and it
saves 2.6 million of 6.6 million clocks. Clock frequency and placed resources are in [Section 6.4](06-accelerator.md#64-getting-to-125-mhz).

## 10.7 What kind of number is it?

| quantity | obtained by |
|---|---|
| accuracy, box errors, candidate counts | evaluation of the integer reference on the datasets; HLS C++, Verilog and ARM code return the same words (Chapter 9) |
| clocks of the head | counted in the simulation of the Verilog on 8 photographs; from the clock model, equal in every layer, on the other images |
| LUT, flip-flops, DSP, block RAM, clock frequency | synthesis, placement and routing with open-source tools for the XC7Z020-1 |
| time on the processor | model of the Cortex-A9 that executes the real machine code (Section 3.4) |
| frame time of the system | sum of the last two. For the head, DMA and bus are not included; in the simulation of the overlay they add 0.2 to 0.3 % to its clocks. For the other layers they are. The driver's register accesses and cache operations are not |
| anything on a real board | not measured yet; [Chapter 12](12-board.md) says how |

## 10.8 Repeat it

```bash
python experiments/float_reference.py coco8 coco128
python experiments/full_network.py coco8:640 coco128:640          # simple datasets: a few minutes
python experiments/full_network.py voc07test:640 coco2017val:640  # medium datasets: an hour on two cores, 1.3 GB of downloads
python experiments/candidate_study.py coco8 coco128 coco2017val   # thresholds, limits, clocks of every image
python sim/test_rtl_network.py                                    # 63 convolutions, clock by clock
python sim/test_network.py --sizes 320 480 640                    # the same through driver, DMA and bus of the overlay
python scripts/tables.py                                          # all tables of these chapters
```

---
[Contents](README.md) · previous: [9 · Verification](09-verification.md) · next: [11 · The system](11-system.md)
