# Design Compiler synthesis of one NPU block on TSMC 28HPC+ (tcbn28hpcplusbwp30p140, TT 0.9V 25C).
# env: SYN_TOP, SYN_RTL (space separated), SYN_CLK_NS, SYN_OUT, [SYN_SAIF, SYN_SAIF_INST]
set top $env(SYN_TOP)
set out $env(SYN_OUT)
set clk $env(SYN_CLK_NS)
# SYN_TECH: n28 (default, TSMC 28HPC+ 9T RVT, TT 0.9 V 25 C) or n7 (TSMC N7 240h SVT, TT 0.75 V 25 C)
set tech [expr {[info exists env(SYN_TECH)] ? $env(SYN_TECH) : "n28"}]
if {$tech eq "n7"} {
  set n7 /tools/pdk/tsmc/N7/SCLib
  set libs {}
  set dirs {}
  # SYN_VT: svt (default) | lvt | ulvt;  SYN_VOLT: 0p75v (default) | 0p85v | 0p65v
  set vt [expr {[info exists env(SYN_VT)] ? $env(SYN_VT) : "svt"}]
  set volt [expr {[info exists env(SYN_VOLT)] ? $env(SYN_VOLT) : "0p75v"}]
  foreach kind {base mb pm} {
    set d [glob -nocomplain $n7/tcbn07_bwph240l11p57pd_${kind}_${vt}_*/TSMCHOME/digital/Front_End/timing_power_noise/CCS/*]
    set d [lindex $d 0]
    lappend dirs $d
    lappend libs tcbn07_bwph240l11p57pd_${kind}_${vt}tt_${volt}_25c_typical_ccs.db
  }
  set_app_var search_path [concat . $dirs]
  set_app_var target_library $libs
  set_app_var synthetic_library [list dw_foundation.sldb]
  set_app_var link_library [concat * $target_library $synthetic_library]
} else {
  set libdir /path/to/TN28HPCP/ORG/tsmc/Logic/tcbn28hpcplusbwp30p140_190a/TSMCHOME/digital/Front_End/timing_power_noise/CCS/tcbn28hpcplusbwp30p140_180a
  set cglibdir /path/to/TN28HPCP/ORG/tsmc/Logic/tcbn28hpcplusbwp30p140cg_150a/ccs
  set_app_var search_path [list . $libdir $cglibdir]
  set_app_var target_library [list tcbn28hpcplusbwp30p140tt0p9v25c_ccs.db]
  set_app_var synthetic_library [list dw_foundation.sldb]
  set_app_var link_library [concat * $target_library tcbn28hpcplusbwp30p140cgtt0p9v25c_ccs.db $synthetic_library]
}
set_host_options -max_cores 8
set_app_var hdlin_infer_multibit default_all
file mkdir $out
define_design_lib WORK -path $out/work
analyze -format sverilog [split $env(SYN_RTL)]
elaborate $top
current_design $top
link
# black-boxed memories (from --repl-seq-mem) are left unresolved: area accounted separately
saif_map -start
set clkport [expr {[info exists env(SYN_CLKPORT)] ? $env(SYN_CLKPORT) : "clock"}]
create_clock -name clk -period $clk [get_ports $clkport]
set_clock_uncertainty 0.05 [get_clocks clk]
set_input_delay [expr 0.2*$clk] -clock clk [remove_from_collection [all_inputs] [get_ports $clkport]]
set_output_delay [expr 0.2*$clk] -clock clk [all_outputs]
set_load 0.005 [all_outputs]
set_max_fanout 32 $top
# Buffer every net. Left as "high fanout" (default threshold 1000), a register that addresses the
# GEMM's byte-lane memory banks was timed unbuffered (1.1 us); a real implementation builds a tree.
set_app_var high_fanout_net_threshold 0
set_wire_load_mode top
# SYN_GATE_CLOCK=1: insert integrated clock gates (ICG cells of the tcbn28hpcplusbwp30p140cg library)
set gc {}
if {[info exists env(SYN_GATE_CLOCK)]} {
  set_clock_gating_style -sequential_cell latch -positive_edge_logic integrated -control_point before \
    -minimum_bitwidth 4 -max_fanout 64
  set gc -gate_clock
}
if {[info exists env(SYN_QUICK)]} {
  # low-effort map: only to locate long paths quickly
  compile -map_effort low -area_effort none
} elseif {[info exists env(SYN_FAST)]} {
  compile_ultra -no_autoungroup {*}$gc
} else {
  compile_ultra -retime -no_autoungroup {*}$gc
  optimize_registers
}
if {$gc ne {}} { report_clock_gating -nosplit > $out/clock_gating.rpt }
write -format verilog -hierarchy -output $out/$top.netlist.v
write -format ddc -hierarchy -output $out/$top.ddc
report_qor > $out/qor.rpt
report_area -hierarchy -nosplit > $out/area.rpt
report_timing -max_paths 5 -nosplit > $out/timing.rpt
report_reference -hierarchy -nosplit > $out/ref.rpt
report_power -nosplit > $out/power_default.rpt
# SYN_SAIFS = "name:file.saif name2:file2.saif" (VCD->SAIF of RTL sims of real workloads)
if {[info exists env(SYN_SAIFS)]} {
  foreach pair [split $env(SYN_SAIFS)] {
    set nm [lindex [split $pair :] 0]
    set fn [lindex [split $pair :] 1]
    reset_switching_activity
    read_saif -auto_map_names -input $fn -instance_name TOP/$top > $out/saif_$nm.log
    report_saif -hier -missing > $out/saif_cov_$nm.rpt
    report_power -nosplit > $out/power_$nm.rpt
    report_power -hierarchy -levels 1 -nosplit > $out/power_hier_$nm.rpt
  }
}
report_power -hierarchy -nosplit > $out/power_hier.rpt
report_power -nosplit > $out/power.rpt
exit
