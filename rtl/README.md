# rtl · the accelerator in Verilog

| file | unit | latency in clocks |
|---|---|---|
| `y8_head_axis.v` | AXI4-Stream shell for a Vivado block design | |
| `y8_head_core.v` | packet parser, loader, controller, accumulators, feature packing; also the output FIFO | 23 from address to result |
| `y8_linebuf.v` | twelve banks and the window multiplexer; also the block RAM template | 5 |
| `y8_weights.v` | 32 banks of 72 bits, odd channels read one clock later | 5 and 6 |
| `y8_mac_array.v` | 72 DSP pairs, adder trees, borrow count | 8 |
| `y8_dsp_pair.v` | two cascaded DSP48E1 slices, four products | 5 |
| `y8_requant.v` | bias, multiplier, shift, saturation, SiLU table | 9 |
| `y8_class_filter.v` | best class of a cell, threshold, candidate list | 3 |
| `y8_marks.v` | bit planes of the candidates and their neighbours | |
| `y8_box_decoder.v` | softmax mean, division, corners | one box per 16 clocks |
| `exp_table.hex` | 256 × 12 bit, $`4095\,e^{-d/16}`$ | |
| `alt/y8_mac_lut.v` | the same array from LUTs, for low-precision weights; used for the cost comparison only | 6 |

Parameters of `y8_head_core`: `NO` output channels per clock (2, 4, 8), `WAW` address bits of the weight memory, `LAW` address bits of a line-buffer bank, `DECODE` 0 removes class filter,
marks and box decoder. The packet format is described in [`y8head/program.py`](../y8head/program.py) and in [chapter 6](../docs/06-accelerator.md#63-one-layer-is-one-packet).
