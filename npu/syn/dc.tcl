# Design Compiler synthesis of one NPU block on TSMC 28HPC+ (tcbn28hpcplusbwp30p140, TT 0.9V 25C).
# env: SYN_TOP, SYN_RTL (space separated), SYN_CLK_NS, SYN_OUT, [SYN_SAIF, SYN_SAIF_INST]
set top $env(SYN_TOP)
set out $env(SYN_OUT)
set clk $env(SYN_CLK_NS)
set libdir /path/to/TN28HPCP/ORG/tsmc/Logic/tcbn28hpcplusbwp30p140_190a/TSMCHOME/digital/Front_End/timing_power_noise/CCS/tcbn28hpcplusbwp30p140_180a
set cglibdir /path/to/TN28HPCP/ORG/tsmc/Logic/tcbn28hpcplusbwp30p140cg_150a/ccs
set_app_var search_path [list . $libdir $cglibdir]
set_app_var target_library [list tcbn28hpcplusbwp30p140tt0p9v25c_ccs.db]
set_app_var synthetic_library [list dw_foundation.sldb]
set_app_var link_library [concat * $target_library tcbn28hpcplusbwp30p140cgtt0p9v25c_ccs.db $synthetic_library]
set_host_options -max_cores 8
set_app_var hdlin_infer_multibit default_all
file mkdir $out
define_design_lib WORK -path $out/work
analyze -format sverilog [split $env(SYN_RTL)]
elaborate $top
current_design $top
link
# black-boxed memories (from --repl-seq-mem) are left unresolved: area accounted separately
set clkport [expr {[info exists env(SYN_CLKPORT)] ? $env(SYN_CLKPORT) : "clock"}]
create_clock -name clk -period $clk [get_ports $clkport]
set_clock_uncertainty 0.05 [get_clocks clk]
set_input_delay [expr 0.2*$clk] -clock clk [remove_from_collection [all_inputs] [get_ports $clkport]]
set_output_delay [expr 0.2*$clk] -clock clk [all_outputs]
set_load 0.005 [all_outputs]
set_max_fanout 32 $top
set_wire_load_mode top
if {[info exists env(SYN_FAST)]} {
  compile_ultra -no_autoungroup
} else {
  compile_ultra -retime -no_autoungroup
  optimize_registers
}
write -format verilog -hierarchy -output $out/$top.netlist.v
write -format ddc -hierarchy -output $out/$top.ddc
report_qor > $out/qor.rpt
report_area -hierarchy -nosplit > $out/area.rpt
report_timing -max_paths 5 -nosplit > $out/timing.rpt
report_reference -hierarchy -nosplit > $out/ref.rpt
if {[info exists env(SYN_SAIF)] && [file exists $env(SYN_SAIF)]} {
  read_saif -auto_map_names -input $env(SYN_SAIF) -instance_name $env(SYN_SAIF_INST)
}
report_power -hierarchy -nosplit > $out/power_hier.rpt
report_power -nosplit > $out/power.rpt
exit
