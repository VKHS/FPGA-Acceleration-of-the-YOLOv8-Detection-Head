# From Features to Bounding Boxes: FPGA Acceleration of the YOLOv8 Detection Head

[![verification](https://github.com/VKHS/FPGA-Acceleration-of-the-YOLOv8-Detection-Head/actions/workflows/ci.yml/badge.svg)](https://github.com/VKHS/FPGA-Acceleration-of-the-YOLOv8-Detection-Head/actions/workflows/ci.yml)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0003--4870--2768-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0003-4870-2768)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Abdolvahab Khalili Sadaghiani** · ORCID [0000-0003-4870-2768](https://orcid.org/0000-0003-4870-2768) ·
Department of Electrical Engineering, Linköping University

YOLOv8 on the PYNQ-Z2, explained and built twice: first **entirely on the processor**, then with the detection head **in programmable logic**. The head of the pretrained
YOLOv8n turns three feature maps into class scores and boxes. It is 41 % of the network, its two branches ask different questions (*what?* and *where?*), and they tolerate
different arithmetic. This repository shows what that is worth on a small FPGA:

* a **processor-only engine** for the two Cortex-A9 cores, with a NEON loop that never waits;
* a **feature-to-box accelerator** in HLS C++ and in Verilog: 288 multiply-accumulates per clock on 144 DSP slices, with threshold, box decoding and candidate packing in logic;
* the **whole network on the same engine**: all 63 convolutions and the six additions, layer after layer, for a frame seven times as fast as on the processor;
* a **finished overlay**: [`y8head.bit` and `y8head.hwh`](overlay/README.md) for the PYNQ-Z2, and the [Python program of the processor side](pynq/README.md), with three notebooks;
* **smoke tests and demos** that [check themselves](docs/13-smoke-tests-and-demos.md), on the board or on a PC, among them a live camera in the browser;
* a **precision study** that varies weights, activations and coordinates of the class branch and the box branch separately, measured at loose and at strict IoU;
* a **chain of checks** from the published network to the bits in the configuration file, in which every word of every implementation is compared. The tests were tested, too: <!-- v:mutants -->50 of 50 deliberate faults found<!-- /v -->.

<p align="center"><img src="figures/diagrams/overview.png" width="100%"></p>

## Step by step: from one layer to five thousand photographs

The project starts with the simplest input that can show an error and adds one difficulty at a time. Every step runs on the board and, without a board, on the simulated overlay of a PC.

| step | input | question | run it |
|---|---|---|---|
| 0 | patterns, eight filters, five photographs | does every part of the board work? | `pynq/smoke.py` |
| 1 | a drawn picture, one layer | do registers, DMA and arithmetic work? | [`1_first_layer.ipynb`](pynq/notebooks/1_first_layer.ipynb) |
| 2 | **COCO8**, 8 photographs | does the logic find the same boxes as the processor alone? | [`2_simple_coco8.ipynb`](pynq/notebooks/2_simple_coco8.ipynb), `pynq/run.py --dataset coco8 --processor` |
| 3 | **COCO128**, 128 photographs | how fast is it on everyday scenes? | [`3_medium_datasets.ipynb`](pynq/notebooks/3_medium_datasets.ipynb), `pynq/run.py --dataset coco128` |
| 4 | **PASCAL VOC2007**, 4,952 photographs | and on a medium dataset with 20 classes? | `pynq/run.py --dataset voc07test` |
| 5 | **COCO val2017**, 5,000 photographs | what does the detector lose to fixed point, at loose and strict IoU? | `pynq/run.py --dataset coco2017val` |

<p align="center"><a href="docs/12-board.md"><img src="figures/results/first_layer.png" width="100%"></a></p>

On a PYNQ-Z2, in a terminal of its Jupyter page ([over ssh](docs/12-board.md#122-prepare-the-board-once) there is one step more):

```bash
cd /home/xilinx/jupyter_notebooks
git clone https://github.com/VKHS/FPGA-Acceleration-of-the-YOLOv8-Detection-Head yolov8 && cd yolov8
python3 pynq/smoke.py --hardware                 # does the overlay work? ten seconds, no weights needed
python3 pynq/setup_board.py                      # once: compiles the engine, downloads weights and COCO8
python3 pynq/run.py --dataset coco8 --processor --logic all      # all convolutions in the logic, and again without it
python3 demos/live.py                            # USB camera; the page is at http://<address of the board>:8000
```

<p align="center"><a href="docs/13-smoke-tests-and-demos.md#live"><img src="figures/demos/live.gif" width="55%"></a></p>
<p align="center"><sub>The demo <code>live.py</code> with all convolutions in the logic, on the simulated overlay; time of the logic from counted clocks, time of the processor from the model</sub></p>

Accuracy of the integer detector, dataset by dataset:

<!-- table:steps -->
| dataset | images | AP, floating point | AP, integers | AP50 | AP75 | AP90 |
|---|---:|---:|---:|---:|---:|---:|
| COCO8 | 8 | 72.7 | 71.0 | 90.3 → 88.3 | 79.1 → 76.8 | 54.8 → 50.9 |
| COCO128 | 128 | 44.4 | 43.2 | 59.5 → 58.8 | 47.4 → 47.6 | 26.3 → 23.1 |
| VOC2007 test | 4,952 | 60.4 | 59.7 | 81.7 → 81.1 | 67.0 → 66.5 | 31.4 → 30.7 |
| COCO val2017 | 5,000 | 36.7 | 36.1 | 51.6 → 50.9 | 39.9 → 39.2 | 18.6 → 18.3 |
<!-- end -->

## Results at a glance

<!-- table:overview -->
|  | result | how it was obtained |
|---|---|---|
| **accuracy** of the integer head, COCO val2017 | 36.64 AP, floating point 36.71 | evaluated |
| the same with integer backbone and neck | 36.13 AP | evaluated |
| **head on two Cortex-A9 cores** | 447 to 495 ms | ARM code, processor model |
| **head in logic**, every cell | 52.6 ms | RTL simulation, 125 MHz |
| **head in logic**, boxes only at candidates | 32.1 ms on average over COCO val2017 | RTL clock model, 125 MHz |
| **head in logic**, the supplied `y8head.bit` | 40 ms on average over COCO8 | simulation of its gates, 100 MHz |
| **all 63 convolutions in logic**, the supplied `y8head.bit` | 151 ms | simulation of its gates, 100 MHz |
| complete frame: processor only | 1,219 to 1,371 ms | model |
| complete frame: head in logic | 812 to 918 ms | model + RTL, 100 MHz |
| complete frame: all convolutions in logic | 160 to 181 ms | model + RTL, 100 MHz |
| resources of the XC7Z020 | 8,970 LUT (17 %), 148 DSP (67 %), 79 BRAM36 (56 %) | synthesis |
| clock | 126 to 135 MHz; the supplied file runs at 100 MHz | place and route, three seeds |
<!-- end -->

Accuracies are measured on the datasets, clock counts come from cycle-accurate simulation of the Verilog, processor times from a model of the Cortex-A9 that executes the real machine code. No board was
available: the bitstream has been [read back into gates and simulated](docs/09-verification.md#96-the-bits-themselves) with the driver, but not yet loaded into a chip, and no number was measured on one. [Chapter 12](docs/12-board.md) is the recipe for doing so, and
`pynq/smoke.py` writes a report with the numbers that are missing here.

## Contents

| | chapter | what it answers |
|---|---|---|
| 1 | [YOLOv8n and its detection head](docs/01-yolov8.md) | what the network computes, where its operations are, how 144 numbers per cell become a box |
| 2 | [The PYNQ-Z2](docs/02-pynq-z2.md) | what the chip offers, and the budgets that follow |
| 3 | [YOLOv8n on the processor alone](docs/03-processor-only.md) | an engine for two Cortex-A9 cores, clock by clock |
| 4 | [Fixed point](docs/04-fixed-point.md) | every integer from the feature map to the corner of a box; two products in one DSP slice |
| 5 | [Strategies for the logic](docs/05-strategies.md) | six steps from 14 seconds to 32 milliseconds, and the roads not taken |
| 6 | [The accelerator](docs/06-accelerator.md) | datapath, control, packets, timing closure; Verilog and HLS C++ side by side |
| 7 | [Boxes only where they are needed](docs/07-decoding-and-gating.md) | box decoder, candidate gating, confidence threshold, candidate limit |
| 8 | [Precision of the two branches](docs/08-precision.md) | weights, activations, coordinates, at loose and strict IoU |
| 9 | [Verification](docs/09-verification.md) | who is compared with whom, on how many words, down to the bits of the file |
| 10 | [Results](docs/10-results.md) | from COCO8 to COCO val2017: accuracy, clocks, resources |
| 11 | [The system](docs/11-system.md) | overlay, buffers and caches, the whole network in the logic, frame time of every split |
| 12 | [On the board](docs/12-board.md) | from one register to COCO val2017: files, commands, what to measure |
| 13 | [Smoke tests and demos](docs/13-smoke-tests-and-demos.md) | does it work, what can it do, and would the tests notice a mistake? |
| | [References](docs/references.md) | papers, manuals, tools, photographs |

## A short tour

### The detector on the processor alone

Feature maps that meet in a concatenation share one buffer, so nothing is ever copied; the 8-bit inner loop is scheduled by hand for the Cortex-A9 and does 128 products in 32 clocks. The complete detector needs 1.2 to 1.4 s per
frame, a third of it for the head.

<p align="center"><a href="docs/03-processor-only.md"><img src="figures/diagrams/ps_engine.png" width="100%"></a></p>
<p align="center"><a href="docs/03-processor-only.md#32-the-inner-loop-clock-by-clock"><img src="figures/diagrams/neon_schedule.png" width="100%"></a></p>

### From a loop nest to the accelerator

The same arithmetic at the same clock, six designs: what unrolling, the line buffer, DSP packing, a second use of the window and candidate gating are worth.

<p align="center"><a href="docs/05-strategies.md"><img src="figures/results/ladder.png" width="100%"></a></p>

### One engine for every layer

<p align="center"><a href="docs/06-accelerator.md"><img src="figures/diagrams/datapath.png" width="100%"></a></p>

Two products share each DSP slice, and every window reads nine different memory banks in one clock:

<p align="center"><a href="docs/04-fixed-point.md#45-two-products-in-one-dsp-slice"><img src="figures/diagrams/dsp_packing.png" width="100%"></a></p>
<p align="center"><a href="docs/05-strategies.md#53-a-window-in-every-clock-banks"><img src="figures/diagrams/line_buffer.png" width="100%"></a></p>

### The class branch decides where boxes are computed

<p align="center"><a href="docs/07-decoding-and-gating.md"><img src="figures/diagrams/gating.png" width="100%"></a></p>

### What and where need different precision

With fewer bits the class branch loses a similar share of the AP at every IoU limit; the box branch loses little at 0.50 and much at 0.90 and above. Since gating leaves the box branch only 3 % of the frame time, it keeps its 8 bits. Low precision belongs to the class branch.

<p align="center"><a href="docs/08-precision.md"><img src="figures/results/precision_bits.png" width="100%"></a></p>

On one photograph, from the demo `what_and_where.py`: three bits in the class branch lose a truck, three bits in the box branch move the corners.

<p align="center"><a href="docs/13-smoke-tests-and-demos.md#what-and-where"><img src="figures/demos/what_and_where_airport_640.png" width="100%"></a></p>

### What it does for the whole detector

<p align="center"><a href="docs/11-system.md"><img src="figures/diagrams/partitions.png" width="100%"></a></p>

The last row needs no other hardware, only a DMA that can move a range of channels inside a wider map. The maps of the network never move:

<p align="center"><a href="docs/11-system.md#what-the-whole-network-needs-beyond-the-head"><img src="figures/diagrams/strides.png" width="100%"></a></p>
<p align="center"><a href="docs/11-system.md#114-the-frame-time"><img src="figures/diagrams/frame.png" width="100%"></a></p>

<p align="center"><a href="docs/10-results.md"><img src="figures/results/qualitative.png" width="100%"></a></p>

### From Verilog to the bitstream, and back

The file for the chip is made with open-source tools, so it gets a test of its own: the bits are turned back into gates and have to pass the same simulation as the Verilog, word for word and clock for clock.

<p align="center"><a href="docs/09-verification.md#96-the-bits-themselves"><img src="figures/diagrams/bitstream.png" width="100%"></a></p>

### Would the tests notice a mistake?

Faults are put into the Verilog on purpose, one at a time, and the tests have to find them:

<p align="center"><a href="docs/13-smoke-tests-and-demos.md#135-do-the-tests-notice-a-mistake"><img src="figures/diagrams/faults.png" width="100%"></a></p>

## Try it without a board

```bash
git clone https://github.com/VKHS/FPGA-Acceleration-of-the-YOLOv8-Detection-Head && cd FPGA-Acceleration-of-the-YOLOv8-Detection-Head
pip install -r requirements.txt && sudo apt-get install -y g++ verilator

python scripts/smoke.py                            # does every part work? a minute, no download
python -m pytest -q tests                          # a whole head with random weights on the Verilog and the HLS C++, no download
python experiments/full_network.py coco8:640       # accuracy on eight images: floating point, integer head, integer throughout
python sim/test_rtl.py --images 1                  # a real photograph through the Verilog, every word compared
python pynq/setup_board.py && python demos/tour.py --simulate      # the board's programs on the simulated overlay: all demos, one page
```

[`scripts/run_all.sh`](scripts/run_all.sh) reproduces everything, with the time of every step. GitHub runs the tests on each push and keeps the result files as artifacts; the workflow can also be started by hand with a larger
dataset (*Actions → verification → Run workflow*).

## Folders

| folder | content |
|---|---|
| [`y8head/`](y8head/README.md), [`csrc/`](csrc) | the reference: network, quantiser, packet format, clock model, evaluation |
| [`ps/`](ps/README.md) | the engine for the Cortex-A9, with its profiler |
| [`hls/`](hls/README.md), [`rtl/`](rtl/README.md) | the accelerator in C++ and in Verilog |
| [`sim/`](sim/README.md), [`tb/`](tb), [`tests/`](tests) | verification |
| [`overlay/`](overlay/README.md) | **bitstream and hardware description**, the Verilog around the accelerator, and the tools that make and check the file |
| [`pynq/`](pynq/README.md) | **the program of the processor**: driver, setup, smoke test, measurements, notebooks |
| [`demos/`](demos/README.md) | programs to watch that check themselves; a live camera in the browser |
| [`syn/`](syn/README.md), [`impl/`](impl/README.md), [`vivado/`](vivado/README.md) | synthesis, place and route of the accelerator, block design for AMD's tools |
| [`experiments/`](experiments/README.md), [`results/`](results/README.md), [`figures/`](figures/README.md) | studies, numbers, figures |
| [`docs/`](docs/README.md), [`data/`](data/README.md) | the thirteen chapters; datasets and weights (downloaded, not stored) |

## License and credits

The code, the text and the diagrams of this repository are under the [MIT License](LICENSE), © 2026 Abdolvahab Khalili Sadaghiani. Three things that it uses have terms of their own:

* **Network and weights**: [Ultralytics YOLOv8n](https://docs.ultralytics.com/models/yolov8/), AGPL-3.0. The scripts download `yolov8n.pt`; neither the weights nor files made from them (`yolov8n_int8.bin`, `head_program.npz`) are stored here. Whoever passes such files on does so under the terms of
  Ultralytics.
* **Datasets**: COCO and PASCAL VOC, downloaded by the scripts and used for evaluation.
* **Photographs in the figures**: COCO val2017, CC BY 2.0, [credited one by one](docs/references.md#photographs).
