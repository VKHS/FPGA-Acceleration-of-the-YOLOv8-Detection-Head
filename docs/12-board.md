# 12 · On the board

This chapter is the recipe for the PYNQ-Z2: building the bitstream, running the detector, and measuring the numbers that this repository computes.

**State of this chapter.** Neither a board nor AMD's tools were available for this repository. The driver, the ARM engine and the Verilog have been run together in simulation (Section 9.5); the Vivado and Vitis scripts and the
steps on the board have not been run yet.

## 12.1 What you need

| | |
|---|---|
| board | PYNQ-Z2 with a PYNQ image (2.7 or 3.x), network connection |
| PC | Vivado 2022.1 or later (the free edition covers the XC7Z020); Vitis HLS only for the C++ version |
| optional | the PYNQ-Z2 board files of TUL, for a design that also boots without PYNQ |
| this repository | `pip install -r requirements.txt` |

## 12.2 Bitstream

```bash
vivado -mode batch -source vivado/build.tcl -tclargs 125      # clock in MHz
```

The script creates the block design of Section 11.1 around [`rtl/y8_head_axis.v`](../rtl/y8_head_axis.v), implements it and writes `overlay/y8head.bit` and `overlay/y8head.hwh`. It prints the worst slack; if it is negative,
build again with 100 MHz: nothing else changes, all times grow by a quarter.

To use the C++ version instead, export it as an IP core and connect it in place of the module `head`. Its block-level control must be set to auto-restart once (bits 0 and 7 of its control register).

```bash
python sim/vectors.py --out build/frame.bin
vitis_hls -f hls/run_hls.tcl                                  # C simulation, synthesis, IP export
```

## 12.3 Files for the board

```bash
python pynq/export_program.py                                 # build/board/: layer headers and the model of the processor engine
scp pynq/y8pynq.py ps/*.cpp ps/*.h build/board/* overlay/* xilinx@pynq:y8head/
```

On the board:

```bash
cd y8head
g++ -O3 -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -std=c++17 -shared -fPIC -pthread engine.cpp capi.cpp -o liby8ps.so
sudo -E python3 y8pynq.py photo.jpg
```

or from a notebook:

```python
from pynq import Overlay, allocate
from y8pynq import Detector, letterbox

ol  = Overlay("y8head.bit")
det = Detector("yolov8n_int8.bin", "head_program.npz", ol.dma.mmio, allocate)
frame, r, left, top = letterbox(image)              # any RGB array
boxes, scores, classes = det(frame)
print(det.ms)                                       # backbone and neck, head, nms in milliseconds
boxes_ps, *_ = det.processor_only(frame)            # the same detector without the logic
```

## 12.4 The first measurement: saved features

Start with stored inputs, not with the camera. `python sim/test_system.py --images 1` on the PC leaves the feature maps of a photograph and the expected records in `build/system.features` and `build/system.records`. With
these two files on the board the accelerator is checked alone:

```python
import numpy as np
from y8pynq import HeadAccelerator
head = HeadAccelerator("head_program.npz", ol.dma.mmio, allocate)
for buf, data in zip(head.features, np.split(np.fromfile("system.features", np.uint64), [51200, 76800])):
    buf[:] = data
records = head.run()
assert (records.reshape(-1) == np.fromfile("system.records", np.uint64)).all()
```

## 12.5 What to measure

| quantity | how | expected |
|---|---|---|
| head latency, saved features | `time.perf_counter()` around `head.run()`, 100 repetitions | clocks of `results/example.json` / 125 MHz, plus the driver |
| head latency, complete pipeline | `det.ms["head"]` | the same; a difference points at cache or bus contention |
| backbone and neck | `det.ms["backbone and neck"]` | Section 3.4: 0.77 to 0.88 s |
| processor-only frame | `det.processor_only` | 1.22 to 1.37 s |
| transfer volume | sum of `head.trace` × 8 bytes | Section 11.3 |
| accuracy | detections of COCO8, COCO128, … on the board through `y8head.evaluate` | identical to the integer reference, word for word |
| power | a USB power meter between supply and board, idle and running | not modelled here |

Saved-feature runs and complete runs answer different questions and belong in separate rows of any table: the first measures the accelerator, the second the system.

## 12.6 If something is wrong

| symptom | look at |
|---|---|
| the first `recv.wait()` never returns | the clock setting, and `s_axis`/`m_axis` connections; the state output `o_state` of the core says which phase waits |
| `DMA error, status …` | buffer addresses: allocate with `pynq.allocate` after loading the overlay |
| wrong words in the first layer | feature maps not flushed, or signed instead of unsigned bytes |
| right words, then wrong ones in gated layers | the program was exported with a different threshold or calibration than the reference |
| correct at 100 MHz, wrong at 125 MHz | timing: read `build/vivado/timing.rpt` |

---
[Contents](README.md) · previous: [11 · The system](11-system.md) · [References](references.md)
