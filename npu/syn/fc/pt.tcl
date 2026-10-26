# PrimeTime PX: post-route timing and power of an FC block with extracted parasitics.
# env: PT_TOP, PT_NETLIST, PT_SPEF, PT_CLK_NS, PT_CLKPORT, PT_OUT, [PT_SAIF, PT_SAIF_INST]
set top $env(PT_TOP)
set out $env(PT_OUT)
set clk $env(PT_CLK_NS)
set clkp [expr {[info exists env(PT_CLKPORT)] ? $env(PT_CLKPORT) : "clock"}]
set_host_options -max_cores 16
set search_path ". /path/to/TN28HPCP/ORG/tsmc/Logic/tcbn28hpcplusbwp30p140_190a/TSMCHOME/digital/Front_End/timing_power_noise/CCS/tcbn28hpcplusbwp30p140_180a /path/to/TN28HPCP/ORG/tsmc/Logic/tcbn28hpcplusbwp30p140cg_150a/ccs"
set link_library "* tcbn28hpcplusbwp30p140tt0p9v25c_ccs.db tcbn28hpcplusbwp30p140cgtt0p9v25c_ccs.db"
if {[info exists env(PT_EXTRA_DB)]} { set link_library [concat $link_library $env(PT_EXTRA_DB)] }
set power_enable_analysis true
read_verilog $env(PT_NETLIST)
link_design $top
read_parasitics $env(PT_SPEF)
create_clock -name clk -period $clk [get_ports $clkp]
set_propagated_clock [all_clocks]
# PT_IO_LATENCY (ns): time the ports against a virtual clock with this insertion delay, i.e. an on-die partner
# (memory controller, peripherals) clocked from the same tree; by default the port budget uses an ideal clock
set ioclk clk
if {[info exists env(PT_IO_LATENCY)]} {
  create_clock -name vclk -period $clk
  set_clock_latency $env(PT_IO_LATENCY) [get_clocks vclk]
  set ioclk vclk
}
set_input_delay [expr 0.2*$clk] -clock $ioclk [remove_from_collection [all_inputs] [get_ports $clkp]]
set_output_delay [expr 0.2*$clk] -clock $ioclk [all_outputs]
if {[info exists env(PT_STOP_BEFORE_REPORTS)]} { return }  ;# sourced by pt_eco.tcl
report_timing -max_paths 5 -nosplit > $out/pt_timing.rpt
# internal (register-to-register, incl. SRAM macro pins) paths, independent of the block-level IO budgets
report_timing -from [all_registers -clock_pins] -to [all_registers -data_pins] -max_paths 5 -nosplit > $out/pt_timing_r2r.rpt
report_global_timing > $out/pt_global_timing.rpt
# PT_FOCUS="pat1 pat2": the worst full path into registers matching each pattern (pt_focus.rpt); PT_FOCUS_ONLY skips the rest
if {[info exists env(PT_FOCUS)]} {
  set f [open $out/pt_focus.rpt w]; close $f
  foreach pat $env(PT_FOCUS) {
    report_timing -to [get_pins $pat] -max_paths 3 -nworst 1 -nosplit -input_pins >> $out/pt_focus.rpt
  }
  if {[info exists env(PT_FOCUS_ONLY)]} { exit }
}
# the 400 worst internal endpoints (one line each) to see which blocks the violations come from
report_timing -from [all_registers -clock_pins] -to [all_registers -data_pins] -max_paths 400 -nworst 1 -path_type end \
  -slack_lesser_than 0.0 -nosplit > $out/pt_timing_r2r_ends.rpt
if {[info exists env(PT_SAIF)]} {
  if {[info exists env(PT_SAIF_MAP)]} { source $env(PT_SAIF_MAP) }  ;# RTL -> gate names written by fc.tcl (FC_SAIF_MAP)
  read_saif $env(PT_SAIF) -strip_path $env(PT_SAIF_INST)
  report_switching_activity > $out/pt_activity.rpt
}
update_power
if {[info exists env(PT_STOP_AFTER_POWER)]} { return }  ;# sourced by npu/syn/power/pt_mem.tcl
report_power -nosplit > $out/pt_power.rpt
report_power -hierarchy -levels 2 -nosplit > $out/pt_power_hier.rpt
exit
