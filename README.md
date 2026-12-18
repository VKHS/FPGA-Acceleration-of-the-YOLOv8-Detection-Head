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
* a **precision study** that varies weights, activations and coordinates of the class branch and the box branch separately, measured at loose and at strict IoU;
* a **chain of checks** from the published network to the routed design, in which every word of every implementation is compared.

<p align="center"><img src="figures/diagrams/overview.png" width="100%"></p>

## Results at a glance

<!-- table:overview -->
|  | result | how it was obtained |
|---|---|---|
| **accuracy** of the integer head, COCO128 | 44.31 AP, floating point 44.45 | evaluated |
| the same with integer backbone and neck | 43.25 AP | evaluated |
| **head on two Cortex-A9 cores** | 447 to 495 ms | ARM code, processor model |
| **head in logic**, every cell | 52.6 ms | RTL simulation, 125 MHz |
| **head in logic**, boxes only at candidates | 32.1 ms on average over COCO val2017 | RTL clock model, 125 MHz |
| complete frame: processor only | 1,219 to 1,371 ms | model |
| complete frame: head in logic | 804 to 910 ms | model + RTL |
| complete frame: all convolutions in logic | 126 to 134 ms | model + RTL |
| resources of the XC7Z020 | 9,139 LUT (17 %), 148 DSP (67 %), 79 BRAM36 (56 %) | synthesis |
| clock | 134 to 142 MHz | place and route, three seeds |
<!-- end -->

Accuracies are measured on the datasets, clock counts come from cycle-accurate simulation of the Verilog, processor times from a model of the Cortex-A9 that executes the real machine code. No number was
measured on a board; [chapter 12](docs/12-board.md) is the recipe for doing so.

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
| 9 | [Verification](docs/09-verification.md) | who is compared with whom, and on how many words |
| 10 | [Results](docs/10-results.md) | from COCO8 to COCO val2017: accuracy, clocks, resources |
| 11 | [The system](docs/11-system.md) | block design, buffers, transfers, frame time of every split |
| 12 | [On the board](docs/12-board.md) | bitstream, driver, what to measure |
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

### What it does for the whole detector

<p align="center"><a href="docs/11-system.md"><img src="figures/diagrams/partitions.png" width="100%"></a></p>

<p align="center"><a href="docs/10-results.md"><img src="figures/results/qualitative.png" width="100%"></a></p>

## Try it

```bash
git clone https://github.com/VKHS/FPGA-Acceleration-of-the-YOLOv8-Detection-Head && cd FPGA-Acceleration-of-the-YOLOv8-Detection-Head
pip install -r requirements.txt && sudo apt-get install -y g++ verilator

python -m pytest -q tests                          # a whole head with random weights on the Verilog and the HLS C++, no download
python experiments/full_network.py coco8:640       # accuracy on eight images: floating point, integer head, integer throughout
python sim/test_rtl.py --images 1                  # a real photograph through the Verilog, every word compared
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
| [`syn/`](syn/README.md), [`impl/`](impl/README.md), [`vivado/`](vivado/README.md) | synthesis, place and route, block design |
| [`pynq/`](pynq/README.md) | driver and deployment |
| [`experiments/`](experiments/README.md), [`results/`](results/README.md), [`figures/`](figures/README.md) | studies, numbers, figures |
| [`docs/`](docs/README.md), [`data/`](data/README.md) | the twelve chapters; datasets and weights (downloaded, not stored) |

## License and credits

The code, the text and the diagrams of this repository are under the [MIT License](LICENSE), © 2026 Abdolvahab Khalili Sadaghiani. Three things that it uses have terms of their own:

* **Network and weights**: [Ultralytics YOLOv8n](https://docs.ultralytics.com/models/yolov8/), AGPL-3.0. The scripts download `yolov8n.pt`; neither the weights nor files made from them (`yolov8n_int8.bin`, `head_program.npz`) are stored here. Whoever passes such files on does so under the terms of
  Ultralytics.
* **Datasets**: COCO and PASCAL VOC, downloaded by the scripts and used for evaluation.
* **Photographs in the figures**: COCO val2017, CC BY 2.0, [credited one by one](docs/references.md#photographs).
