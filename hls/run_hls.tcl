# The HLS version of the accelerator: C simulation, synthesis, optional co-simulation, IP export.
#   python sim/vectors.py --out build/frame.bin          (test vectors from a real image)
#   vitis_hls -f hls/run_hls.tcl                         (2022.1 to 2024.1)
#   vitis-run --mode hls --tcl hls/run_hls.tcl           (2024.2 and later)
# Set the environment variable COSIM=1 for the co-simulation, which takes hours on a whole frame.
set root [file normalize [file join [file dirname [info script]] ..]]
set inc  "-I$root/hls/include -std=c++14 -DY8_VITIS"
open_project -reset [file join $root build y8_hls]
set_top y8_head
add_files [file join $root hls src head.cpp] -cflags $inc
add_files -tb [file join $root hls tb tb_head.cpp] -cflags $inc
open_solution -reset pynq_z2 -flow_target vivado
set_part xc7z020clg400-1
create_clock -period 8 -name default
csim_design -argv [file join $root build frame.bin]
csynth_design
if {[info exists ::env(COSIM)]} { cosim_design -rtl verilog -argv [file join $root build frame.bin] }
export_design -format ip_catalog -description "Feature-to-box accelerator for the YOLOv8 head" -vendor y8 -version 1.0
exit
