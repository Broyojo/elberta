# Vivado (2022.1) project build of the VCU128 SoC prototype.
#   vivado -mode batch -source build.tcl -tclargs <out dir> <rtl dir | NONE> <soc MHz> [bd|synth|impl] [ddr|hbm] [SoC memory port bits]
# <rtl dir>: the Chipyard ChipTop sources (copied by run.sh, files listed in rtl/files.f); NONE = shell only (NO_SOC).
set here [file dirname [file normalize [info script]]]
lassign $argv out rtl soc_mhz stop mem socmem_w
if {$socmem_w eq ""} { set socmem_w 64 }
if {$mem eq ""} { set mem ddr }
if {$stop eq ""} { set stop impl }
set jobs [expr {[info exists env(VIVADO_JOBS)] ? $env(VIVADO_JOBS) : 8}]
set_param general.maxThreads $jobs
set part xcvu37p-fsvh2892-2L-e
create_project -force soc $out/proj -part $part
set_property board_part xilinx.com:vcu128:part0:1.0 [current_project]
source $here/bd.tcl
generate_target all [get_files soc_shell.bd]
add_files -norecurse [make_wrapper -files [get_files soc_shell.bd] -top]
add_files -norecurse $here/top.v
set defs {}
if {$mem eq "hbm"} { lappend defs BIG_MEM }
if {$socmem_w == 512} { lappend defs WIDE_MEM }
if {$rtl eq "NONE"} {
  lappend defs NO_SOC
} else {
  set f [open $rtl/files.f]; set srcs [lsearch -all -inline -not [split [read $f] "\n"] ""]; close $f
  set paths {}; foreach s $srcs { lappend paths [file join $rtl $s] }
  add_files -norecurse $paths
}
if {[llength $defs]} { set_property verilog_define $defs [current_fileset] }
set_property top top [current_fileset]
add_files -fileset constrs_1 -norecurse $here/vcu128_$mem.xdc
add_files -fileset constrs_1 -norecurse $here/vcu128.xdc
update_compile_order -fileset sources_1
if {$stop eq "bd"} { puts "BD_OK"; exit }
set_property STEPS.SYNTH_DESIGN.ARGS.FLATTEN_HIERARCHY rebuilt [get_runs synth_1]
launch_runs synth_1 -jobs $jobs
wait_on_run synth_1
puts "SYNTH_STATUS: [get_property STATUS [get_runs synth_1]]"
if {$stop eq "synth"} { exit }
set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
puts "IMPL_STATUS: [get_property STATUS [get_runs impl_1]]"
open_run impl_1
report_timing_summary -max_paths 20 -file $out/timing.rpt
report_utilization -file $out/util.rpt
report_utilization -hierarchical -hierarchical_depth 4 -file $out/util_hier.rpt
report_power -file $out/power.rpt
report_io -file $out/io.rpt
file copy -force [glob $out/proj/soc.runs/impl_1/*.bit] $out/top.bit
puts "BIT: $out/top.bit"
