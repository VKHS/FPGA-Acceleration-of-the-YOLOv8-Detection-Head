# impl · place and route with open-source tools

`run.sh` synthesises the accelerator with Yosys and places and routes it on the XC7Z020-1CLG400C with nextpnr. `y8_impl_top.v` puts registers around the core and uses four package pins, so
every timed path lies inside the accelerator.

```bash
NEXTPNR=/path/to/nextpnr-himbaechel impl/run.sh 125 1          # target in MHz, seed; about 6 minutes
python impl/summary.py                                         # collects all runs into results/implementation.json
```

nextpnr needs its *himbaechel* architecture with the Xilinx back end and the database of the XC7Z020:

```bash
git clone --recursive https://github.com/YosysHQ/nextpnr && cd nextpnr
cmake . -B build -DARCH=himbaechel -DHIMBAECHEL_UARCH=xilinx -DHIMBAECHEL_PRJXRAY_DB=/path/to/prjxray-db -DHIMBAECHEL_XILINX_DEVICES=xc7z020
cmake --build build -j2
```

The results of this repository were obtained with nextpnr at commit `0989c9d` and prjxray-db at `8d6875c`.

The clock found by one tool is an estimate for another: Vivado has better placement and its own timing model. The design has to meet timing again in [`vivado/`](../vivado/README.md).
