# Bitstream of the accelerator for the PYNQ-Z2 with AMD's tools: a block design with the AXI DMA and two SmartConnects.
#   vivado -mode batch -source vivado/build.tcl -tclargs 125
# Writes overlay/vivado/y8head.bit and .hwh. The argument is the clock in MHz.
set mhz  [expr {$argc > 0 ? [lindex $argv 0] : 125}]
set root [file normalize [file join [file dirname [info script]] ..]]
set work [file join $root build vivado]

create_project y8head $work -part xc7z020clg400-1 -force
# With the TUL board files installed, the processor preset (DDR3, MIO) comes from them. PYNQ boots the processor system
# from its own image, so a design without the preset also works as an overlay.
set board [lindex [get_board_parts -quiet *pynq-z2*] 0]
if {$board ne ""} { set_property board_part $board [current_project] }

add_files [glob [file join $root rtl *.v]]
add_files [file join $root rtl exp_table.hex]
set_property file_type {Memory File} [get_files exp_table.hex]
update_compile_order -fileset sources_1

# ------------------------------------------------------------------ block design
create_bd_design system
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 ps]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config [list make_external "FIXED_IO, DDR" apply_board_preset [expr {$board ne ""}] Master Disable Slave Disable] $ps
set_property -dict [list CONFIG.PCW_USE_M_AXI_GP0 1 CONFIG.PCW_USE_S_AXI_HP0 1 CONFIG.PCW_S_AXI_HP0_DATA_WIDTH 64 \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $mhz CONFIG.PCW_USE_FABRIC_INTERRUPT 1 CONFIG.PCW_IRQ_F2P_INTR 1] $ps

set dma [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma dma]
set_property -dict [list CONFIG.c_include_sg 0 CONFIG.c_sg_include_stscntrl_strm 0 CONFIG.c_sg_length_width 23 \
    CONFIG.c_m_axi_mm2s_data_width 64 CONFIG.c_m_axis_mm2s_tdata_width 64 CONFIG.c_mm2s_burst_size 16 \
    CONFIG.c_m_axi_s2mm_data_width 64 CONFIG.c_s2mm_burst_size 16] $dma

set head [create_bd_cell -type module -reference y8_head_axis head]
set rst  [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst]
set ctl  [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect control]
set dat  [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect data]
set irq  [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat irq]
set_property -dict {CONFIG.NUM_SI 1 CONFIG.NUM_MI 1} $ctl
set_property -dict {CONFIG.NUM_SI 2 CONFIG.NUM_MI 1} $dat

set clk [get_bd_pins ps/FCLK_CLK0]
foreach p {ps/M_AXI_GP0_ACLK ps/S_AXI_HP0_ACLK dma/s_axi_lite_aclk dma/m_axi_mm2s_aclk dma/m_axi_s2mm_aclk head/aclk
           rst/slowest_sync_clk control/aclk data/aclk} { connect_bd_net $clk [get_bd_pins $p] }
connect_bd_net [get_bd_pins ps/FCLK_RESET0_N] [get_bd_pins rst/ext_reset_in]
foreach p {dma/axi_resetn control/aresetn data/aresetn} {
    connect_bd_net [get_bd_pins rst/peripheral_aresetn] [get_bd_pins $p]
}
connect_bd_net [get_bd_pins dma/mm2s_prmry_reset_out_n] [get_bd_pins head/aresetn]    ;# the reset bit of the DMA clears the accelerator as well
connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_GP0]      [get_bd_intf_pins control/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins control/M00_AXI]   [get_bd_intf_pins dma/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXI_MM2S]    [get_bd_intf_pins data/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXI_S2MM]    [get_bd_intf_pins data/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins data/M00_AXI]      [get_bd_intf_pins ps/S_AXI_HP0]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S]   [get_bd_intf_pins head/s_axis]
connect_bd_intf_net [get_bd_intf_pins head/m_axis]       [get_bd_intf_pins dma/S_AXIS_S2MM]
connect_bd_net [get_bd_pins dma/mm2s_introut] [get_bd_pins irq/In0]
connect_bd_net [get_bd_pins dma/s2mm_introut] [get_bd_pins irq/In1]
connect_bd_net [get_bd_pins irq/dout] [get_bd_pins ps/IRQ_F2P]
assign_bd_address
validate_bd_design
save_bd_design

set bd [get_files system.bd]
generate_target all $bd
add_files -norecurse [make_wrapper -files $bd -top]
set_property top system_wrapper [current_fileset]
update_compile_order -fileset sources_1

# ------------------------------------------------------------------ implementation
set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "implementation failed" }
open_run impl_1
report_timing_summary -file [file join $work timing.rpt]
report_utilization -hierarchical -file [file join $work utilisation.rpt]
puts "worst slack at $mhz MHz: [get_property SLACK [get_timing_paths]] ns"

set out [file join $root overlay vivado]
file mkdir $out
file copy -force [file join $work y8head.runs impl_1 system_wrapper.bit] [file join $out y8head.bit]
file copy -force [lindex [glob -nocomplain [file join $work y8head.gen sources_1 bd system hw_handoff system.hwh] \
                                            [file join $work y8head.srcs sources_1 bd system hw_handoff system.hwh]] 0] [file join $out y8head.hwh]
