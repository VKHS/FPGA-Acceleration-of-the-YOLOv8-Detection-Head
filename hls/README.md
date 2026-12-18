# hls · the accelerator in C++

| file | content |
|---|---|
| `src/head.cpp` | the design: `feed` (line buffer, window, MAC array), `post` (requantiser, SiLU table), `sink` (features, class filter, box decoder), `mark`, top function `y8_head` |
| `include/y8hls/head.h` | sizes and the layer descriptor |
| `include/y8hls/types.h` | number types: native, width-checked, or `ap_int` |
| `include/y8hls/exp_table.inc` | exponential table, written by `scripts/gen_exp_table.py` together with the one of the Verilog |
| `tb/tb_head.cpp` | test bench: replays the vector file of `sim/vectors.py` and compares every word |
| `csim/hls_stream.h` | a minimal `hls::stream` for a plain C++ compiler |
| `run_hls.tcl` | Vitis HLS: C simulation, synthesis, co-simulation, IP export |

```bash
python sim/test_hls.py                                   # g++, COCO8, native and width-checked
python sim/vectors.py --out build/frame.bin && vitis_hls -f hls/run_hls.tcl
```

The code is checked with `g++` in both builds. Vitis HLS was not available, so the script, the pragmas and the `ap_int` build are the part to try first on a machine with
AMD's tools. [Chapter 6](../docs/06-accelerator.md#65-the-hls-version) explains the structure and the pragmas.
