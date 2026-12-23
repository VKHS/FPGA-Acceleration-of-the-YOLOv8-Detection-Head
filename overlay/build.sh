#!/usr/bin/env bash
# The overlay's bitstream from the Verilog sources, with open-source tools only: synthesis (Yosys), place and route
# (nextpnr-himbaechel with overlay/nextpnr.patch), bitstream (overlay/bitstream.py and the Project X-Ray database).
#
#   NEXTPNR=/path/to/nextpnr-himbaechel PRJXRAY_DB=/path/to/prjxray-db overlay/build.sh [target MHz] [seed]
#
# Writes build/overlay/<run>/y8head.bit, .hwh and SHA256SUMS and compares the bits with the routed design. 13 minutes on one
# core. To use the result, copy the three files into overlay/ and run overlay/summary.py, which notes the sources they are from.
#
# Block RAMs and DSP slices start at column 64 of the tile grid: the logic between them and the processing system belongs
# to the DMA. Without this rule the placer pulls the accelerator against the edge of the processing system, and the wires
# there run out.
set -euo pipefail
cd "$(dirname "$0")/.."
freq=${1:-125}; seed=${2:-1}
out=build/overlay/f${freq}_s${seed}
mkdir -p "$out"
python3 overlay/summary.py --sources > "$out/sources.txt"
(cd rtl && yosys -q -l "../$out/synth.log" -p "read_verilog *.v ../overlay/rtl/*.v; synth_xilinx -family xc7 -top y8_overlay -flatten; tee -o ../$out/stat.txt stat; write_json ../$out/top.json" > "../$out/yosys_messages.log" 2>&1)
"${NEXTPNR:-nextpnr-himbaechel}" --device xc7z020clg400-1 -o xdc=overlay/pynq_z2.xdc --json "$out/top.json" --router router2 \
    --freq "$freq" --seed "$seed" --vopt macros-from=64 --timing-allow-fail --report "$out/report.json" --write "$out/placed.json" -o fasm="$out/top.fasm" > "$out/pnr.log" 2>&1
grep -E "Max frequency" "$out/pnr.log" | tail -1
python3 overlay/bitstream.py write "$out/top.fasm" "$out/y8head.bit" --database "$PRJXRAY_DB"
python3 overlay/bitstream.py check "$out/top.fasm" "$out/y8head.bit" --database "$PRJXRAY_DB"
python3 overlay/hwh.py "$out/y8head.hwh" --mhz 100
(cd "$out" && sha256sum y8head.bit y8head.hwh > SHA256SUMS)
