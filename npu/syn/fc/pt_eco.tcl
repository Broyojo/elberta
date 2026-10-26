# PrimeTime ECO on a routed FC block: hold fixing (delay/buffer insertion, sizing) and setup sizing on the
# internal paths, written as an FC change list for fc_eco.tcl.
#   env as pt.tcl (set PT_IO_LATENCY); PT_ECO_BUFS = hold-fix cells; writes $PT_OUT/eco_changes.tcl, pt_eco_*.rpt
set env(PT_STOP_BEFORE_REPORTS) 1
source $env(PT_PRE)
set out $env(PT_OUT)
report_clock_timing -type summary -nosplit > $out/pt_eco_clock_summary.rpt
report_global_timing -nosplit > $out/pt_eco_before.rpt
report_timing -delay_type min -from [all_registers -clock_pins] -to [all_registers -data_pins] -max_paths 5 -nosplit > $out/pt_eco_hold_paths.rpt
report_timing -delay_type min -from [all_registers -clock_pins] -to [all_registers -data_pins] -max_paths 400 -nworst 1 \
  -path_type end -slack_lesser_than 0.0 -nosplit > $out/pt_eco_hold_ends.rpt
report_timing -delay_type min -from [remove_from_collection [all_inputs] [get_ports $clkp]] -max_paths 3 -nosplit > $out/pt_eco_hold_in.rpt
fix_eco_timing -type hold -methods {size_cell insert_buffer} -buffer_list $env(PT_ECO_BUFS) -physical_mode none \
  -verbose > $out/pt_eco_hold.log
fix_eco_timing -type setup -methods {size_cell} -physical_mode none -verbose > $out/pt_eco_setup.log
report_global_timing -nosplit > $out/pt_eco_after.rpt
report_timing -max_paths 5 -nosplit > $out/pt_eco_after_paths.rpt
report_timing -delay_type min -max_paths 5 -nosplit >> $out/pt_eco_after_paths.rpt
write_changes -format icc2tcl -output $out/eco_changes.tcl
exit
