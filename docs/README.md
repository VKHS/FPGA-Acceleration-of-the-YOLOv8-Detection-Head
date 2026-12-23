# Documentation

| | chapter | what it answers |
|---|---|---|
| 1 | [YOLOv8n and its detection head](01-yolov8.md) | what the network computes, where its operations are, how 144 numbers per cell become a box |
| 2 | [The PYNQ-Z2](02-pynq-z2.md) | what the chip offers, and the budgets that follow: arithmetic, memory, bandwidth, time |
| 3 | [YOLOv8n on the processor alone](03-processor-only.md) | an engine for two Cortex-A9 cores: shared buffers, a NEON loop without a wasted clock, 1.2 to 1.4 s per frame |
| 4 | [Fixed point](04-fixed-point.md) | every integer from the feature map to the corner of a box; two products in one DSP slice |
| 5 | [Strategies for the logic](05-strategies.md) | six steps from 14 s to 32 ms, and the roads not taken |
| 6 | [The accelerator](06-accelerator.md) | datapath, control, packet format, timing closure; the Verilog and the HLS C++ version |
| 7 | [Boxes only where they are needed](07-decoding-and-gating.md) | the box decoder, candidate gating, confidence threshold and candidate limit |
| 8 | [Precision of the two branches](08-precision.md) | weights, activations and coordinates, one at a time and together, at loose and strict IoU |
| 9 | [Verification](09-verification.md) | who is compared with whom, on how many words, down to the bits of the configuration file |
| 10 | [Results](10-results.md) | from COCO8 to COCO val2017: accuracy, clocks, resources |
| 11 | [The system](11-system.md) | the overlay, buffers and caches, transfers, the whole network in the logic, frame time of every split |
| 12 | [On the board](12-board.md) | from one register to COCO val2017: files, commands, what to measure |
| 13 | [Smoke tests and demos](13-smoke-tests-and-demos.md) | does it work, what can it do, and would the tests notice a mistake? |
| | [References](references.md) | papers, manuals, tools, photographs |

The tables between `<!-- table:... -->` marks are written by [`scripts/tables.py`](../scripts/tables.py) from the files in [`results/`](../results/README.md).
