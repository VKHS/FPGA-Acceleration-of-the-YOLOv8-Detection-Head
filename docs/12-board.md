# 12 · On the board: from one layer to COCO val2017

The repository contains everything that the PYNQ-Z2 needs: the bitstream, its hardware description, and the Python program of the processor side. This chapter starts as small as possible, with one register, and ends with five
thousand photographs.

| step | input | what it shows | where |
|---|---|---|---|
| 0 | patterns, then five photographs | every part of the system works, one after the other | [`pynq/smoke.py`](../pynq/smoke.py) |
| 1 | a picture drawn in NumPy, one layer, eight filters | the DMA works, the arithmetic is right, the clock count is known | [`1_first_layer.ipynb`](../pynq/notebooks/1_first_layer.ipynb) |
| 2 | **COCO8**, 8 photographs | the whole detector: processor, logic, processor | [`2_simple_coco8.ipynb`](../pynq/notebooks/2_simple_coco8.ipynb) |
| 3 | **COCO128**, 128 photographs | speed and accuracy on everyday scenes, in minutes | [`3_medium_datasets.ipynb`](../pynq/notebooks/3_medium_datasets.ipynb) |
| 4 | **PASCAL VOC2007**, 4,952 photographs, 20 classes | a medium dataset with few, large objects | the same |
| 5 | **COCO val2017**, 5,000 photographs, 80 classes | the dataset of the papers | the same |

**What has been tried.** No board was available for this repository. The bitstream has been read back into gates and simulated with the driver, on COCO8 and with the whole network (Section 9.6). The smoke test, the demos and the three
notebooks have been executed on the simulation of the overlay's Verilog, which gives the same words in the same clocks; the outputs that you see in them come from there. The programs also ran with Python 3.8 and 3.10, the versions of Ubuntu
20.04 and 22.04, on which the images of PYNQ 2.7 and 3 are based, and with packages of that time (NumPy 1.20 and 1.21). Where a program takes another way on a board, because there it can measure times, that way was tried with a simulated
overlay that claims to be a real one. What a simulation cannot show, the DDR3 controller, the time that PYNQ takes for its caches, the temperature of the chip, is open until somebody loads the file; the smoke test writes a report with
exactly these things. The four LEDs are the only pins that the design drives.

## 12.1 The files

| file | content |
|---|---|
| [`overlay/y8head.bit`](../overlay) | configuration of the XC7Z020: accelerator, DMA, registers, 100 MHz |
| [`overlay/y8head.hwh`](../overlay) | description for PYNQ: address of the registers, their names, clock |
| [`pynq/setup_board.py`](../pynq/setup_board.py) | prepares the board once |
| [`pynq/smoke.py`](../pynq/smoke.py) | checks the board step by step and writes a report |
| [`pynq/y8pynq.py`](../pynq/y8pynq.py), [`y8network.py`](../pynq/y8network.py) | the program of the processor: overlay, DMA, the 18 layers of the head, the 51 before them, a frame |
| [`pynq/run.py`](../pynq/run.py) | photographs or a dataset from the command line |
| [`pynq/measure.py`](../pynq/measure.py) | times and accuracy over a dataset |
| [`demos/`](../demos/README.md) | programs to watch, among them a live camera in the browser |
| [`ps/`](../ps) | backbone, neck and NMS in C++ with NEON, compiled on the board |

## 12.2 Prepare the board, once

A PYNQ image from 2.7 on and a network connection are enough. Open a terminal in the board's Jupyter page (*New → Terminal*); it runs as root and in PYNQ's own Python environment, and the overlay needs both:

```bash
cd /home/xilinx/jupyter_notebooks
git clone https://github.com/VKHS/FPGA-Acceleration-of-the-YOLOv8-Detection-Head yolov8
cd yolov8
python3 pynq/setup_board.py
```

Over ssh or the serial port, do the two things first by hand; a plain `sudo python3` would not find the `pynq` package:

```bash
sudo -i
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh
```

`setup_board.py` compiles the processor engine, downloads the weights of YOLOv8n (6.5 MB) and COCO8 (0.4 MB), and writes its files into `pynq/files/`: the headers of the accelerator for the head and for the rest of the network, and the model of the engine
for frames of 640 and 320 pixels. They are made from the weights on the spot and not stored in the repository because of the licence of Ultralytics. Afterwards the three notebooks appear in the browser under `yolov8/pynq/notebooks`.

## 12.3 Step 0: does the board work?

```bash
python3 pynq/smoke.py
```

Thirteen steps, half a minute. Each one relies only on what the steps before have shown to work, so the first failure names the part that is broken, and a line below it says where to look. `--hardware` stops after the ninth and needs nothing but the
repository, not even `setup_board.py`. The report, `pynq/files/smoke_report.md`, holds the versions of the software, the rate of the memory, and the times of all three arrangements. [Section 13.2](13-smoke-tests-and-demos.md#132-the-board-step-by-step) explains the steps.

## 12.4 Step 1: one layer

The first notebook sends one convolution with eight hand-made filters (edges, corners, blur, sharpening) and a drawn picture through the accelerator. The result is compared with twelve lines of NumPy, 131,072 pixels, and the
counter in the logic must show 33,984 clocks. If this works, the overlay, the DMA, the caches and the arithmetic work.

<p align="center"><img src="../figures/results/first_layer.png" width="100%"></p>

## 12.5 Step 2: the simplest dataset

```bash
python3 pynq/run.py --dataset coco8 --processor                 # the detection head in the logic
python3 pynq/run.py --dataset coco8 --processor --logic all     # all 63 convolutions
```

Every photograph goes through the logic and, with `--processor`, a second time through the processor alone. All versions use the same integers, so they have to find **the same boxes, scores and classes**; the command counts in how many images they do.
In the simulation it is 8 of 8, with 39.7 ms for the head and 150 ms for the whole network at 100 MHz. The average precision of eight images, 69.8, says nothing about a detector, but the board must show the same number: it computes with the same integers
as the reference.

## 12.6 Steps 3 to 5: medium datasets

```bash
python3 pynq/run.py --dataset coco128 --logic all
python3 pynq/run.py --dataset voc07test --logic all --images 500      # without --images: all 4,952
python3 pynq/run.py --dataset coco2017val --logic all --images 500    # without --images: all 5,000
```

The sets are downloaded on first use (7 MB, 438 MB, 867 MB). With the head in the logic a photograph takes about one second, most of it for the backbone and the neck on the processor, and a complete medium set an hour and a half; with all convolutions in the
logic it is a fraction of that, and reading the JPEG files becomes a good part of the time. These accuracies have to come out, whichever way is taken:

<!-- table:expected -->
| dataset | images | AP | AP50 | AP75 |
|---|---:|---:|---:|---:|
| COCO8 | 8 | 69.82 | 85.93 | 75.85 |
| COCO128 | 128 | 42.91 | 58.23 | 47.19 |
| VOC2007 test | 4,952 | 59.55 | 80.95 | 66.23 |
| COCO val2017 | 5,000 | 35.87 | 50.45 | 38.89 |
<!-- end -->

They are a little lower than in Section 10.2, because the board is evaluated at a confidence of 0.01 and not of 0.001. At 0.001 the list of 1,024 candidates per scale overflows in 158 of the 5,000 photographs of COCO val2017, at 0.01 in 8 (Section 7.5).

With `--size 320` the frames have a quarter of the pixels and take a quarter of the time. The accuracy falls (Section 11.5): on COCO8 it is then 60.87, 72.46 and 68.39.

## 12.7 Your own photographs, from Python

```bash
python3 pynq/run.py photo.jpg --logic all              # writes photo_boxes.jpg
```

```python
from y8pynq import Detector, letterbox, open_board

board = open_board()                                # loads overlay/y8head.bit
det = Detector(board, logic="all")                  # or logic="head"; size=320 for smaller frames
frame, scale, left, top = letterbox(image)          # any RGB array
boxes, scores, classes = det(frame)
print(det.ms)                                       # pixels, PS; all convolutions, PL; between them, PS; NMS, PS
print(det.head.clocks, det.head.trace)              # clocks in the logic; words and clocks of every layer
det.head.set_confidence(0.4)                        # another threshold, from the next frame on
boxes_ps, *_ = det.processor_only(frame, conf=0.4)  # the same detector without the logic
```

## 12.8 What to measure

| quantity | how | expected at 100 MHz |
|---|---|---|
| head, clocks in the logic | `det.head.clocks`, a counter in the overlay | 3.9 to 4.3 million clocks, as in simulation |
| all convolutions, clocks in the logic | the same with `logic="all"` | 14.9 to 15.3 million |
| the same, as the processor sees them | `det.ms`, the entries that end in "PL" | the clocks, and the driver's register accesses and cache operations |
| what lies between the layers | `det.ms["between them, PS"]`, `det.ms["pixels, PS"]` | Section 11.4: 10 to 33 ms together, without cache operations |
| backbone and neck | `det.ms["backbone and neck, PS"]` | Section 3.4: 0.77 to 0.88 s |
| processor-only frame | `det.processor_only` | 1.22 to 1.38 s |
| transfer volume | sum of `det.head.trace` × 8 bytes | Section 11.3 |
| accuracy | `pynq/run.py --dataset …` | the table in Section 12.6 |
| power | a USB power meter between supply and board, idle and running | not modelled here |

**Saved features or the complete pipeline?** They answer different questions and belong in separate rows of any table: a run on stored feature maps measures the accelerator, a run from the photograph measures the system. The
class `HeadAccelerator` runs alone for the first kind; `python sim/test_system.py` on a PC leaves the feature maps of a photograph and the expected records in `build/`:

```python
import numpy as np
from y8pynq import HeadAccelerator, open_board
head = HeadAccelerator(open_board())
for buf, data in zip(head.features, np.split(np.fromfile("system.features", np.uint64), [51200, 76800])):
    buf[:] = data
assert (head.run().reshape(-1) == np.fromfile("system.records", np.uint64)).all()
```

## 12.9 The same without a board

Every command and every notebook of this chapter also runs on a PC with Verilator. The driver then talks to the simulated overlay: registers, DMA, bus and accelerator, clock by clock, 10 seconds for a head and 40 for a whole network.

```bash
python pynq/setup_board.py
python pynq/smoke.py --simulate
python pynq/run.py --dataset coco8 --processor --simulate
Y8_SIMULATE=1 jupyter lab pynq/notebooks
```

## 12.10 Build the bitstream yourself

**With open-source tools**: [`overlay/build.sh`](../overlay/build.sh), a quarter of an hour on one core. [`overlay/README.md`](../overlay/README.md) lists the tools.

**With Vivado**: [`vivado/build.tcl`](../vivado/build.tcl) makes a block design with AMD's AXI DMA around [`rtl/y8_head_axis.v`](../rtl/y8_head_axis.v):

```bash
vivado -mode batch -source vivado/build.tcl -tclargs 125       # clock in MHz; writes overlay/vivado/y8head.bit and .hwh
```

The driver works with both, because the DMA of this repository has the register map of AMD's: `open_board(bitfile="overlay/vivado/y8head.bit")`. The counter of the clocks is missing there, and so are the transfers with a shape; with `logic="all"` the
processor then copies the channel ranges. To use the C++ version of the
accelerator, export it as an IP core (`vitis_hls -f hls/run_hls.tcl`) and connect it in place of the module `head`; its block-level control must be set to auto-restart once (bits 0 and 7 of its control register). The
scripts for Vivado and Vitis have not been run: AMD's tools were not available either.

## 12.11 If something is wrong

Run `python3 pynq/smoke.py` first; it finds most of these by itself.

| symptom | look at |
|---|---|
| `No module named 'pynq'` | the Python environment of PYNQ is not active (Section 12.2) |
| LD0 does not blink | the clock: `Clocks.fclk0_mhz`; or the bitstream was not loaded |
| the board hangs at the first register access | no overlay in the chip, or another one |
| `TimeoutError` | `head.status()` names the phase in which the accelerator waits and the words in both FIFOs; `head.reset()` clears everything |
| LD3 is on, `DMA error` | a buffer that does not come from `pynq.allocate`, or one that was allocated before the overlay was loaded |
| wrong words in the first layer | the width of port HP0: `open_board` sets it to 64 bits after loading; another program may have changed it |
| right results in step 1, wrong ones in step 2 | `pynq/files/` is from another version: run `setup_board.py` again |
| right at 100 MHz, wrong at a higher clock | timing; 100 MHz is the clock of the file |
| `TimeoutError: the reset does not end` | the memory system has not answered a request: load the overlay again |

---
[Contents](README.md) · previous: [11 · The system](11-system.md) · next: [13 · Smoke tests and demos](13-smoke-tests-and-demos.md)
