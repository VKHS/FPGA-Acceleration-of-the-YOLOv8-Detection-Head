#!/usr/bin/env bash
# Everything in this repository, from the pretrained weights to the figures. Times: two cores of a cloud machine.
# Needs: Python with requirements.txt, g++, verilator, yosys; for the processor part g++-arm-linux-gnueabihf and qemu-user;
# for its profile a QEMU with plugins (ps/README.md); for place and route nextpnr-himbaechel (impl/README.md); for the
# bitstream also the Project X-Ray database (overlay/README.md).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs
PY=${PYTHON:-python}
step() {                                  # run, show and keep the output: results/logs/<script>.log
    local a name=pytest
    for a in "$@"; do if [[ "$a" == *.py ]]; then name=$(basename "$a" .py); break; fi; done
    echo; echo "== $*"
    "$@" 2>&1 | tee "results/logs/${LOG:-$name}.log"
}

if [[ "${1:-}" != "--check" ]]; then
    step $PY experiments/calibrate.py                                    # 1 min, downloads VOC2007 trainval (446 MB)
    step $PY experiments/calibrate_full.py                               # 2 min
    step $PY experiments/float_reference.py coco8 coco128 voc07test coco2017val   # 15 min, downloads both datasets (1.2 GB)
    step $PY experiments/precision_study.py coco8 coco128 coco2017val    # 2.5 h
    step $PY experiments/full_network.py {coco8,coco128,voc07test,coco2017val}:640 {coco128,coco2017val}:{480,320}   # 2 h
    step $PY experiments/candidate_study.py coco8 coco128 coco2017val    # 30 min
    step $PY experiments/accumulator_bounds.py
fi
step $PY -m pytest -q tests                                              # 1 min
step $PY sim/test_hls.py                                                 # 2 min
step $PY sim/test_rtl.py                                                 # 6 min
step $PY sim/test_clocks.py
step $PY sim/test_rtl_network.py                                         # 1 min
step $PY sim/test_ps.py                                                  # 10 min in QEMU
step $PY sim/test_overlay.py --images 8                                  # 3 min
step $PY sim/test_system.py                                              # 6 min
step $PY syn/synth.py                                                    # 10 min
if [[ -n "${QEMU_ARM:-}" ]]; then step $PY experiments/ps_profile.py; step $PY experiments/post_profile.py; fi   # 15 min
if [[ -n "${NEXTPNR:-}" ]]; then step $PY impl/summary.py; fi            # collects the runs of impl/run.sh
if [[ -n "${PRJXRAY_DB:-}" ]]; then                                       # the bits of overlay/y8head.bit as gates, 25 min
    LOG=test_overlay_bitstream step $PY sim/test_overlay.py --bitstream overlay/y8head.bit --database "$PRJXRAY_DB" --images 8
fi
step $PY experiments/strategies.py
step $PY experiments/system.py
step $PY figures/scripts/example_data.py                                 # 2 min
for f in overview diagrams_system diagrams_ps diagrams_pl diagrams_flow diagrams_overlay first_layer results; do step $PY figures/scripts/$f.py; done
step $PY scripts/tables.py                                               # rewrites the generated tables of the documents
