# Activity-annotated power of a synthesized NPU block (DC report_power with SAIF).
# env: PWR_TOP, PWR_NETLIST, PWR_SAIF, PWR_INST, PWR_CLK_NS, PWR_OUT
set libdir /path/to/TN28HPCP/ORG/tsmc/Logic/tcbn28hpcplusbwp30p140_190a/TSMCHOME/digital/Front_End/timing_power_noise/CCS/tcbn28hpcplusbwp30p140_180a
set cglibdir /path/to/TN28HPCP/ORG/tsmc/Logic/tcbn28hpcplusbwp30p140cg_150a/ccs
set_app_var search_path [list . $libdir $cglibdir]
set_app_var target_library [list tcbn28hpcplusbwp30p140tt0p9v25c_ccs.db]
set_app_var link_library [concat * $target_library tcbn28hpcplusbwp30p140cgtt0p9v25c_ccs.db dw_foundation.sldb]
read_verilog $env(PWR_NETLIST)
current_design $env(PWR_TOP)
link
create_clock -name clk -period $env(PWR_CLK_NS) [get_ports clock]
set_switching_activity -toggle_rate 0.1 -static_probability 0.5 [all_inputs]
read_saif -auto_map_names -input $env(PWR_SAIF) -instance_name $env(PWR_INST) -verbose > $env(PWR_OUT).saif.log
report_saif -hier > $env(PWR_OUT).saif_cov.rpt
report_power -nosplit > $env(PWR_OUT).power.rpt
report_power -hierarchy -levels 2 -nosplit > $env(PWR_OUT).power_hier.rpt
exit
