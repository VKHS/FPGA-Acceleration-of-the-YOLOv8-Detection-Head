# syn · synthesis of every block

`python syn/synth.py` runs Yosys (`synth_xilinx -family xc7`) on each unit of [`rtl/`](../rtl/README.md), on the accelerator with 2, 4 and 8 outputs per clock, and on the LUT multiplier array for five weight
precisions. The counts go to [`results/synthesis.json`](../results/synthesis.json) and into the tables of chapters [6](../docs/06-accelerator.md) and [10](../docs/10-results.md).
