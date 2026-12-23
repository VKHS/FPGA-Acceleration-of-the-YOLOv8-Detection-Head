# 13 · Smoke tests and demos

Somebody turns the board on for the first time, or changes a line of Verilog, and wants to know within a minute whether everything still works. That is what smoke tests are for. Demos show what the accelerator can do, and here each of them checks what it
shows. The last section turns the question round: would the tests notice if something were wrong?

## 13.1 Which test when

| command | question | needs | time |
|---|---|---|---|
| `python scripts/smoke.py` | does every part of the repository do one small thing right? | a PC with g++ and Verilator | 1 min, then 15 s |
| `python3 pynq/smoke.py` | does this board work, and if not, which part? | the board; `--hardware` without weights | 30 s |
| `python3 demos/tour.py` | do the accelerator's properties hold? | the board after `setup_board.py` | some minutes |
| `python -m pytest -q tests` | units, a random head, random layers, a broken driver, broken boards | a PC | 2 min |
| `scripts/run_all.sh --check` | is every word of every version right? | all tools of [`sim/README.md`](../sim/README.md) | 1.5 h |

The second and the third command also run on a PC, with `--simulate`: the board is then the Verilog of the overlay. The first four run on GitHub with every push.

## 13.2 The board, step by step

<p align="center"><img src="../figures/diagrams/smoke.png" width="100%"></p>

[`pynq/smoke.py`](../pynq/smoke.py) climbs from one register to photographs. It stops at the first step that fails and prints where to look:

<!-- log:smoke_board_simulated -->
```text
 1/13  ok    files      y8head.bit and y8head.hwh are the tested ones
 2/13  ok    bitstream  "Y8HD", version 2
 3/13  ok    clock      the counter follows the clock
 4/13  ok    registers  68 patterns written and read back
 5/13  ok    reset      both channels run, the accelerator waits
 6/13  ok    memory     0.03 MB from DRAM through the logic and back, 706 MB/s
 7/13  ok    strides    channels 24 to 39 of 1600 pixels into another map, its other channels untouched
 8/13  ok    one layer  eight 3 x 3 filters, 131,072 pixels equal to NumPy, 33,984 clocks
 9/13  ok    errors     a result that is too long is reported, a reset clears it, the next layer is right
10/13  ok    head       1 photograph, 4 boxes as expected, 11.3 ms in the logic
11/13  ok    network    1 photograph, 4 boxes as expected, 41.5 ms in the logic
12/13  ok    processor  the same boxes, bit for bit, without the logic
13/13  ok    endurance  the same frame once more, every candidate word equal
13 steps passed, 0 failed -> pynq/files/smoke_report.md
```
<!-- end -->

This is the output of the simulated board, with one photograph of 320 × 320. The real one moves 2 MB in step 6, measures the clock in step 3, takes five photographs of 640 × 640, repeats the last step 50 times and adds times to every line.

* **What is right is known beforehand.** Steps 6 to 9 use layers that need no trained weights: one that copies its input, and eight filters whose result twelve lines of NumPy can compute. For the photographs the boxes are stored in
  [`pynq/golden.json`](../pynq/golden.json). They come from the integer reference ([`sim/golden.py`](../sim/golden.py)) and neither from the driver nor from the processor engine.
* **The clock count is part of the test.** A layer takes the same clocks every time, 33,984 in step 8. A memory that answers too slowly shows here, before it shows in the frame rate.
* **An error on purpose.** Step 9 gives the receiver too little room. The DMA has to report it, a reset has to clear it, and the next layer has to be right.
* **The report** `pynq/files/smoke_report.md` (and `.json`) has every line above, the versions of Python, NumPy, PYNQ and Linux, the rate of the memory, the times of the three arrangements, and the temperature of the chip before and after the last step.
  No number in this repository has been measured on a board yet; this file is how they would arrive.

## 13.3 The repository on a PC

<!-- log:smoke_repository -->
```text
 1/11  ok    packages       0.0 s  Python 3.13.18 and the 7 packages
 2/11  ok    tools          0.1 s  g++, Verilator 5.020, Yosys, the ARM compiler and QEMU
 3/11  ok    bitstream      0.1 s  4.0 MB for the 7z020clg400, from the Verilog in this folder
 4/11  ok    description    0.0 s  17 registers where the driver expects them, clock 100 MHz
 5/11  ok    integers       0.0 s  the reference model in C against NumPy, one layer of eight filters
 6/11  ok    processor      0.0 s  the C++ of the processor compiles, all entry points are there
 7/11  ok    HLS C++        1.6 s  a head with random weights: 15 layers, 8,247 words, 25 candidates
 8/11  ok    lint           0.7 s  14 files of Verilog without a warning
 9/11  ok    overlay        1.1 s  9 steps of pynq/smoke.py against the Verilog, 33,984 clocks for one layer
10/11  ok    driver         4.0 s  a whole head, 12 random layers and 2 groups at marked cells, 310,067 clocks for the head
11/11  ok    documents      3.9 s  links, pictures and commands exist, tables agree with results/, notebooks find their imports
11 parts work, 0 fail, 12 s
```
<!-- end -->

[`scripts/smoke.py`](../scripts/smoke.py) needs no download. Part 3 guards something that is easily forgotten: `y8head.bit` is a file, the Verilog next to it is text, and nothing keeps them together. When the bitstream is made, a digest of the Verilog is stored,
without comments and spaces; if the text changes afterwards, this part says so. Part 4 does the same for the register addresses in the `.hwh` file and in the driver, and part 11 for the numbers in these chapters and the files that they come from. It also goes through every command that the documents
show: the program has to exist, it has to know the options, and the compiler line for the board has to link.

## 13.4 The demos

```bash
python3 demos/tour.py                      # all of them, with one page as the result: build/demos/tour.html
python demos/tour.py --simulate            # the same on a PC, five minutes
```

The pictures below come from the simulated overlay at 640 × 640. Clocks are exact; the times of the processor are those of the model in Chapter 3.

### One photograph, three ways

<p align="center"><img src="../figures/demos/race_desk_640.png" width="100%"></p>

[`race.py`](../demos/race.py) runs the detector three times: on the processor alone, with the head in the logic, and with all convolutions there. The boxes, the scores and the classes have to be the same bits in all three. Only the time may differ.

### What and where

<p align="center"><img src="../figures/demos/what_and_where_airport_640.png" width="100%"></p>

The two branches of the head answer different questions, and [`what_and_where.py`](../demos/what_and_where.py) lets you see it. It gives one branch at a time weights of 3 bits instead of 8, on the same hardware: only the program changes.

* With 3 bits in the **class branch** 14 of 23 candidate cells fall below the threshold, and a truck is lost. In the cells that are left, every corner is the same to the last bit. A box can still look different, as the one around the airplane does: another cell
  now has the best score for it.
* With 3 bits in the **box branch** the same 23 cells pass, with the same classes and scores to the last bit, but their corners move by 8 pixels on average.

Chapter 8 measures the same on five thousand photographs.

### Work only where something is

<p align="center"><img src="../figures/demos/gate_desk_640.png" width="100%"></p>

[`gate.py`](../demos/gate.py) moves the threshold on the maps of one photograph. The coloured squares are the cells that pass; only for them (and their neighbours) the box branch computes anything. A higher threshold has to return a subset of the records, bit
for bit, and must never cost more clocks. On an empty picture the box branch does not run at all.

### Live

<p align="center"><img src="../figures/demos/live.gif" width="60%"></p>

[`live.py`](../demos/live.py) takes a USB camera, a film, a folder, or a view that wanders over a photograph, and serves a page for the browser. There you can switch between the three arrangements, change the size of the frame and the threshold, and see where the
time goes. With `--verify 25` every 25th frame is computed a second time by the processor alone, and the page counts how many agree.

<p align="center"><img src="../figures/demos/live_page.png" width="85%"></p>

## 13.5 Do the tests notice a mistake?

A test that never fails is either proof of good work or of a bad test. [`sim/mutants.py`](../sim/mutants.py) finds out which: it puts one deliberate fault at a time into a copy of the Verilog, the kind that people make: a wrong sign, `<` instead of `<=`, a step
too early, a forgotten case. The copy is compiled and has to fail a test. The unchanged Verilog goes the same way first and has to pass all of them.

<p align="center"><img src="../figures/diagrams/faults.png" width="100%"></p>

<!-- v:mutants -->50 of 50 deliberate faults found<!-- /v -->: <!-- v:mutantlevels -->24 by the smoke test, 26 by the random tests, 0 by the whole network<!-- /v -->. The smoke test and the random tests need neither trained weights nor a download. The third test, a photograph through all 63 convolutions, gets only what these two miss, and it has never found anything that they had missed.

This was not so at first. Three faults survived everything, the whole network included, and all three were holes in the tests:

* *Wide 1 × 1 layers stop a step too early.* The fault shows only in layers with 361 to 368 input channels, and YOLOv8n has none. Random layers had a chance of one in 64 to try that width. They now begin with the widths at which the number of steps changes, and leave
  the rest to chance.
* *Of two equal classes the later one wins.* Ties are rare in random numbers. The random head now contains twins, classes with the same weights, so that most of its candidates have two winners and the lower number has to be reported.
* *The next layer does not wait for the marks.* The class filter needs some clocks to mark its candidates in the bit planes. In YOLOv8n the layer that follows is large, and loading its weights takes longer than that. The random test now has groups of layers that
  are small enough to overtake the marks.

The smoke test of the board gets the same treatment. [`tests/test_smoke.py`](../tests/test_smoke.py) puts faulty boards in front of it, among them one whose clock stands still, one that ignores the shape of a transfer, one that does not report errors, and one
in which a bit of a weight flips on its way into the chip, and checks that it stops at the right step. [`tests/test_demos.py`](../tests/test_demos.py) does it for the demos, with a detector that changes one score by the smallest amount a number can change.

<details><summary>All faults and the test that found each</summary>

<!-- table:faults -->
| part | what was changed | found by |
|---|---|---|
| [packed multiplier](../rtl/y8_dsp_pair.v) | activations above 127 count as negative | smoke test |
| [packed multiplier](../rtl/y8_dsp_pair.v) | the second slice takes its operand a clock early | smoke test |
| [adder trees](../rtl/y8_mac_array.v) | the borrow between packed products is forgotten | random tests |
| [adder trees](../rtl/y8_mac_array.v) | a sign is not extended in the adder tree | smoke test |
| [requantiser and table](../rtl/y8_requant.v) | rounding by a quarter instead of a half | smoke test |
| [requantiser and table](../rtl/y8_requant.v) | no saturation in front of the table | random tests |
| [requantiser and table](../rtl/y8_requant.v) | 10-bit logits saturate one step too low | random tests |
| [requantiser and table](../rtl/y8_requant.v) | table read one entry too far for odd indices | smoke test |
| [line buffer](../rtl/y8_linebuf.v) | the border is zero instead of the zero point | random tests |
| [line buffer](../rtl/y8_linebuf.v) | the window is one row too low | smoke test |
| [line buffer](../rtl/y8_linebuf.v) | 1 x 1 layers read their input as a window | smoke test |
| [weight memory](../rtl/y8_weights.v) | odd channels get their weights a clock early | smoke test |
| [weight memory](../rtl/y8_weights.v) | the last beat of a weight address is dropped | smoke test |
| [control](../rtl/y8_head_core.v) | accumulators are not cleared between pixels | smoke test |
| [control](../rtl/y8_head_core.v) | a window starts before its last pixel has come | smoke test |
| [control](../rtl/y8_head_core.v) | a new pixel overwrites one that is still needed | smoke test |
| [control](../rtl/y8_head_core.v) | stride 2 skips columns but no rows | random tests |
| [control](../rtl/y8_head_core.v) | the right border is not recognised | random tests |
| [control](../rtl/y8_head_core.v) | no room is kept for results that are on their way | smoke test |
| [control](../rtl/y8_head_core.v) | wide 1 x 1 layers stop a step too early | random tests |
| [control](../rtl/y8_head_core.v) | half a word is lost if the output groups are odd in number | random tests |
| [control](../rtl/y8_head_core.v) | a compact map is unpacked with the wrong marks | random tests |
| [control](../rtl/y8_head_core.v) | the marks are read one row late | random tests |
| [control](../rtl/y8_head_core.v) | the next layer does not wait for the marks | random tests |
| [control](../rtl/y8_head_core.v) | the pause at the end of a layer is too short | smoke test |
| [class filter](../rtl/y8_class_filter.v) | a score equal to the threshold passes | random tests |
| [class filter](../rtl/y8_class_filter.v) | of two equal classes the later one wins | random tests |
| [class filter](../rtl/y8_class_filter.v) | a full candidate list is not reported | random tests |
| [class filter](../rtl/y8_class_filter.v) | a full candidate list is written over from the start | random tests |
| [marks](../rtl/y8_marks.v) | the marks of the scale before stay | random tests |
| [marks](../rtl/y8_marks.v) | the row above a candidate is not marked | random tests |
| [marks](../rtl/y8_marks.v) | the left neighbour of a candidate is not marked | random tests |
| [marks](../rtl/y8_marks.v) | the row below a candidate is not marked | random tests |
| [box decoder](../rtl/y8_box_decoder.v) | far logits wrap around in the exponential table | random tests |
| [box decoder](../rtl/y8_box_decoder.v) | the quotient is cut off instead of rounded | random tests |
| [box decoder](../rtl/y8_box_decoder.v) | distances start at the edge of a cell, not at its centre | random tests |
| [box decoder](../rtl/y8_box_decoder.v) | the lower edge ignores the scale | random tests |
| [DMA](../overlay/rtl/y8_dma.v) | reads ignore the gaps | smoke test |
| [DMA](../overlay/rtl/y8_dma.v) | writes ignore the gaps | smoke test |
| [DMA](../overlay/rtl/y8_dma.v) | a run is one word too long after the first | smoke test |
| [DMA](../overlay/rtl/y8_dma.v) | bursts run across the pages of the memory | random tests |
| [DMA](../overlay/rtl/y8_dma.v) | requests without room for the answer | smoke test |
| [DMA](../overlay/rtl/y8_dma.v) | a result that is too long is not reported | smoke test |
| [DMA](../overlay/rtl/y8_dma.v) | the end of a packet is taken one word early | smoke test |
| [DMA](../overlay/rtl/y8_dma.v) | WLAST comes one word early | random tests |
| [DMA](../overlay/rtl/y8_dma.v) | a reset does not wait for words that are under way | random tests |
| [DMA](../overlay/rtl/y8_dma.v) | a reset lasts a single clock | smoke test |
| [register bus](../overlay/rtl/y8_regs.v) | read data are taken a clock too early | smoke test |
| [register slices](../overlay/rtl/y8_pl.v) | a reset leaves words in the register slices | smoke test |
| [register slices](../overlay/rtl/y8_pl.v) | a register slice loses a word when it is stopped | smoke test |
<!-- end -->

</details>

---
[Contents](README.md) · previous: [12 · On the board](12-board.md) · [References](references.md)
