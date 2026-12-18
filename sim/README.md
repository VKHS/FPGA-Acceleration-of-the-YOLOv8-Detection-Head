# sim · verification

| script | compares | needs |
|---|---|---|
| `vectors.py` | writes a photograph's layers with every expected word | |
| `test_hls.py` | HLS C++ with the integer reference | g++ |
| `test_rtl.py` | Verilog with the integer reference, ideal and irregular memory | Verilator |
| `test_clocks.py` | clock model with the clocks counted by `test_rtl.py` | |
| `test_rtl_network.py` | all 63 convolutions of YOLOv8n on the Verilog | Verilator |
| `test_ps.py` | ARM engine with both references | ARM cross-compiler, QEMU |
| `test_system.py` | pixels to boxes through ARM code, board driver and Verilog | all of the above |

`tb/tb_core.cpp` is the bench of a whole frame, `tb/tb_dma.cpp` puts the accelerator behind two DMA channels for `test_system.py`. All scripts accept `--dataset` and `--images`.
The unit tests in [`tests/`](../tests) need no download. [Chapter 9](../docs/09-verification.md) explains the chain.
