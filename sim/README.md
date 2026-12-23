# sim · verification

| script | compares | needs |
|---|---|---|
| `vectors.py` | writes a photograph's layers with every expected word | |
| `test_hls.py` | HLS C++ with the integer reference | g++ |
| `test_rtl.py` | Verilog with the integer reference, ideal and irregular memory | Verilator |
| `test_clocks.py` | clock model with the clocks counted by `test_rtl.py` | |
| `test_rtl_network.py` | all 63 convolutions of YOLOv8n on the Verilog | Verilator |
| `test_ps.py` | ARM engine with both references; the ARM code between the layers (`glue_case.py`) with the integer one | ARM cross-compiler, QEMU |
| `test_overlay.py` | board driver + overlay (registers, DMA, bus, accelerator) with the integer reference; errors and resets | Verilator |
| `test_network.py` | the whole network through driver and overlay, every map in the DRAM | Verilator |
| both with `--bitstream` | the same with the gates read back from `overlay/y8head.bit` | Verilator, Project X-Ray database |
| `test_system.py` | pixels to boxes through ARM code, board driver and overlay | all of the above |
| `random_layers.py` | layers of every shape, in channel ranges of wider maps, with the integer reference | Verilator |
| `random_head.py` | not a program: a head with random weights and frequent ties, for tests without a download | |
| `test_units.py` | multiplier, requantiser and box decoder alone (`tb/tb_units.cpp`) | Verilator |
| `mutants.py` | **the tests themselves**: faults in the Verilog, one at a time (<!-- v:mutants -->50 of 50 deliberate faults found<!-- /v -->) | Verilator |
| `golden.py` | writes `pynq/golden.json`: what has to be found in the photographs of the demos | |
| `board.py` | not a test: the simulated PYNQ-Z2, with DRAM and caches, for the driver, the notebooks and everything with `--simulate` | Verilator |

`tb/tb_core.cpp` is the bench of the accelerator alone. `tb/tb_overlay.cpp` plays the processing system on the pins of the PS7 block (`tb/ps7_model.v`) and checks the bus protocol; `tb/readback_cells.v` has the memories and DSP
slices for netlists that come from a bitstream. The scripts that work on photographs accept `--dataset` and `--images`.
The unit tests in [`tests/`](../tests) need no download, and [`scripts/smoke.py`](../scripts/smoke.py) tries every part once in a minute. [Chapter 9](../docs/09-verification.md) explains the chain, [chapter 13](../docs/13-smoke-tests-and-demos.md) the smoke
tests and the faults.
