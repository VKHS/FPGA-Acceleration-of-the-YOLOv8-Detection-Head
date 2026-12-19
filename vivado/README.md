# vivado · the overlay with AMD's tools

`overlay/` holds a finished bitstream. This script is the second way to one: it creates a block design (processing system, AXI DMA, two SmartConnects, the accelerator), implements it and writes
`overlay/vivado/y8head.bit` and `overlay/vivado/y8head.hwh`:

```bash
vivado -mode batch -source vivado/build.tcl -tclargs 125
```

The driver runs with both, because the DMA in [`overlay/rtl/`](../overlay/rtl) has the register map of AMD's: `open_board(bitfile="overlay/vivado/y8head.bit")`.

Vivado was not available for this repository: the script follows the documented Tcl commands and has not been run.
