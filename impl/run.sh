#!/usr/bin/env bash
# Synthesis (Yosys) and place-and-route (nextpnr-himbaechel, Xilinx uarch) of the accelerator on the PYNQ-Z2's xc7z020clg400-1.
# Usage: NEXTPNR=/path/to/nextpnr-himbaechel impl/run.sh [target MHz] [seed]
set -euo pipefail
cd "$(dirname "$0")/.."
freq=${1:-125}; seed=${2:-1}; out=build/impl/f${freq}_s${seed}
mkdir -p "$out"
(cd rtl && yosys -q -l "../$out/synth.log" -p "read_verilog *.v ../impl/y8_impl_top.v; synth_xilinx -family xc7 -top y8_impl_top -flatten; tee -o ../$out/stat.txt stat; write_json ../$out/top.json" > "../$out/yosys_messages.log" 2>&1)
"${NEXTPNR:-nextpnr-himbaechel}" --device xc7z020clg400-1 -o xdc=impl/pynq_z2.xdc --json "$out/top.json" --router router2 \
    --freq "$freq" --seed "$seed" --timing-allow-fail --report "$out/report.json" -o fasm="$out/top.fasm" > "$out/pnr.log" 2>&1
grep -E "Max frequency" "$out/pnr.log" | tail -1
