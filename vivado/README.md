# vivado · the bitstream

`build.tcl` creates the block design (processing system, AXI DMA, two SmartConnects, the accelerator), implements it and writes `overlay/y8head.bit` and `overlay/y8head.hwh`:

```bash
vivado -mode batch -source vivado/build.tcl -tclargs 125
```

Vivado was not available for this repository: the script follows the documented Tcl commands and has not been run. Timing and resources of the accelerator itself come from the open-source
flow in [`impl/`](../impl/README.md).
