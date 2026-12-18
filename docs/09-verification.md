# 9 · Verification

The accelerator has no tolerance: each word it returns is either the word of the integer reference or a bug. This chapter lists the chain of
comparisons that leads from the published network to the routed design, with the number of words behind every link.

<p align="center"><img src="../figures/diagrams/verification.png" width="100%"></p>

## 9.1 The links

| link | compared | how | result |
|---|---|---|---|
| published network → floating-point reference | feature maps, boxes, scores | official package on 8 photographs | <!-- v:official -->largest differences 3e-5, 0.0022 pixels, 4e-6<!-- /v --> |
| evaluation code → `pycocotools` | AP, AP50, AP75, three object sizes | identical detections of 3 datasets | equal to six digits |
| floating point → integer reference | AP, box errors | 4 datasets | Chapters 8 and 10: a change of accuracy, by design |
| integer reference → HLS C++ | every output word | C simulation of whole frames | <!-- v:hls -->12.7 million words in 48 simulations, **equal**<!-- /v --> |
| integer reference → Verilog, head | every output word | Verilator, 8 photographs, gated and dense, ideal and irregular memory | <!-- v:rtl -->10.0 million words in 32 simulations, **equal**<!-- /v --> |
| integer reference → Verilog, all 63 convolutions | every output word | Verilator, one photograph | <!-- v:net -->1.9 million words, **equal**<!-- /v --> |
| integer reference → ARM code | every logit | Cortex-A9 binary in QEMU | <!-- v:arm -->9.7 million logits of 8 photographs, **equal**<!-- /v --> |
| clock model → Verilog | clocks of every layer | counted in the simulation | <!-- v:clocks -->318 layer runs, **equal**<!-- /v --> |
| ARM code + driver + Verilog | feature maps, records, detections | all three in one loop | <!-- v:system -->1 photographs, **equal**<!-- /v --> |

## 9.2 One test vector for everybody

[`sim/vectors.py`](../sim/vectors.py) turns a photograph into a file: for each layer the packet, the input pixels (for the first layer of a branch) and every word that the
accelerator must return. The C simulation and the Verilog test bench read the same file. Intermediate maps are not in the file: a layer receives what the previous layer
*returned*, as on the board, so an error could not hide behind correct inputs.

Two kinds of frames are used. A **gated** frame runs the class branch first, marks candidates and computes boxes only there. A **dense** frame returns all 3.6 MB of
feature maps and logits, so each output of each multiplier is looked at.

## 9.3 Hostile memory

An ideal memory delivers a word in every clock. A real one refreshes, arbitrates and bursts. The Verilog bench repeats every frame with

* transfers that start 150 clocks late,
* an input that has a word in 70 % of the clocks only,
* a receiver that is not ready in 30 % of the clocks.

The words are identical, and a gated frame takes 1 to 2 % longer: the line buffer absorbs nearly everything, because the array needs the pixels much more slowly than
the bus can deliver them.

## 9.4 Widths that check themselves

In the HLS code every variable has a declared width. A special build (`-DY8_CHECK_WIDTHS`) stops at the first value that does not fit. Eight photographs in three modes
pass, so no assignment ever truncates on this data. For the accumulator there is a proof for all inputs instead of a test (Section 4.4).

## 9.5 The whole system without the board

[`sim/test_system.py`](../sim/test_system.py) runs the complete detector as the board would:

```text
photograph
  -> backbone and neck        the ARM binary, instruction by instruction in QEMU
  -> pynq/y8pynq.py           the driver, unchanged; its register writes go to a simulated AXI DMA
  -> 18 layers                the Verilog, clock by clock in Verilator
  -> candidate records
  -> NMS                      the ARM binary again
  -> boxes
```

Only three things are not exercised: the AXI interconnect and DMA of AMD, the DRAM controller, and the physical clock. The place-and-route result covers the timing of the
accelerator itself.

## 9.6 Unit tests

[`tests/`](../tests) needs no download. It checks the packed multiplication exhaustively, the requantiser, the decoder against the exact softmax, the memory layout of the
weights, NMS and average precision on cases that can be worked out by hand, and runs a complete head with random weights on a 128 × 128 input through the Verilog and
the HLS C++, with clock counts.

```bash
python -m pytest -q tests                 # 1 minute
python sim/test_hls.py                    # C simulation, all of COCO8
python sim/test_rtl.py                    # Verilog, all of COCO8, two memories
python sim/test_clocks.py                 # clock model against the counts of the previous run
python sim/test_rtl_network.py            # 63 convolutions
python sim/test_ps.py                     # ARM engine in QEMU
python sim/test_system.py                 # everything together
```

The same commands run on GitHub's machines on every push ([`ci.yml`](../.github/workflows/ci.yml)) and keep their result files as artifacts.

---
[Contents](README.md) · previous: [8 · Precision](08-precision.md) · next: [10 · Results](10-results.md)
