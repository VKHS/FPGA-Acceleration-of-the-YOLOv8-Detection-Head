# sim · verification

| script | compares | needs |
|---|---|---|
| `vectors.py` | writes a photograph's layers with every expected word | |
| `test_hls.py` | HLS C++ with the integer reference | g++ |
| `test_rtl.py` | Verilog with the integer reference, ideal and irregular memory | Verilator |
| `test_clocks.py` | clock model with the clocks counted by `test_rtl.py` | |
| `test_rtl_network.py` | all 63 convolutions of YOLOv8n on the Verilog | Verilator |
| `test_ps.py` | ARM engine with both references | ARM cross-compiler, QEMU |
| `test_overlay.py` | board driver + overlay (registers, DMA, bus, accelerator) with the integer reference; errors and resets | Verilator |
| `test_overlay.py --bitstream` | the same with the gates read back from `overlay/y8head.bit` | Verilator, Project X-Ray database |
| `test_system.py` | pixels to boxes through ARM code, board driver and overlay | all of the above |
| `board.py` | not a test: the simulated PYNQ-Z2 for the driver, the notebooks and `pynq/run.py --simulate` | Verilator |

`tb/tb_core.cpp` is the bench of the accelerator alone. `tb/tb_overlay.cpp` plays the processing system on the pins of the PS7 block (`tb/ps7_model.v`) and checks the bus protocol; `tb/readback_cells.v` has the memories and DSP
slices for netlists that come from a bitstream. All scripts accept `--dataset` and `--images`.
The unit tests in [`tests/`](../tests) need no download. [Chapter 9](../docs/09-verification.md) explains the chain.
