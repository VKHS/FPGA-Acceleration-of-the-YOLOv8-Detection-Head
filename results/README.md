# results · the numbers

Written by the scripts, read by the figures and by `scripts/tables.py`. Nothing here is typed by hand.

| file | written by | content |
|---|---|---|
| `calibration.json`, `calibration_full.npz` | `experiments/calibrate*.py` | scales, zero points and moments of every tensor |
| `float_reference.json` | `experiments/float_reference.py` | AP of the floating-point network on four datasets, per class and per IoU |
| `check_official.json`, `check_ap.json` | `experiments/check_*.py` | comparison with the official package and with `pycocotools` |
| `precision_<dataset>.json` | `experiments/precision_study.py` | 143 pairs of settings: AP, box errors, candidate counts |
| `full_<dataset>_<size>.json` | `experiments/full_network.py` | AP of the integer head and of the integer network; `board`: at the threshold with which the board is evaluated |
| `candidates_<dataset>.json` | `experiments/candidate_study.py` | thresholds, candidate limits, distribution of the clocks |
| `accumulator_bounds.json` | `experiments/accumulator_bounds.py` | largest possible sum of every layer |
| `hls_csim.json`, `rtl_sim.json`, `rtl_network.json` | `sim/test_hls.py`, `test_rtl.py`, `test_rtl_network.py` | words compared, clocks of every layer |
| `ps_engine.json`, `system_sim.json` | `sim/test_ps.py`, `test_system.py` | ARM engine, complete system |
| `overlay_verilog.json`, `overlay_bitstream.json` | `sim/test_overlay.py` | driver and overlay: the Verilog, and the gates in `y8head.bit` |
| `network_verilog.json`, `network_bitstream.json` | `sim/test_network.py` | the whole network through driver and overlay, clocks of every layer |
| `random_layers.json`, `units.json` | `sim/random_layers.py`, `sim/test_units.py` | words and results compared |
| `mutants.json` | `sim/mutants.py` | every deliberate fault and the test that found it |
| `overlay_build.json`, `overlay_cells.npz` | `overlay/summary.py` | resources, clock and size of the overlay, digest of its Verilog, position of every cell |
| `ps_profile.json`, `post_profile.json` | `experiments/ps_profile.py`, `post_profile.py` | clocks, cache misses and times on the Cortex-A9; NMS against candidates and comparisons |
| `synthesis.json`, `implementation.json` | `syn/synth.py`, `impl/summary.py` | resources, clock |
| `strategies.json`, `system.json` | `experiments/strategies.py`, `system.py` | ladder of designs, frame times |
| `example.json` | `figures/scripts/example_data.py` | clocks, records and detections of the example photograph |

`logs/` holds what the scripts printed in the last complete run of `scripts/run_all.sh`.
