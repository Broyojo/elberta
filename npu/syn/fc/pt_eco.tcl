# PrimeTime ECO on a routed FC block: hold fixing (delay/buffer insertion, sizing) and optionally setup sizing on
# the internal paths, written as an FC change list for fc_eco.tcl.
#   env as pt.tcl (set PT_IO_LATENCY); PT_ECO_BUFS = hold-fix cells; writes $PT_OUT/eco_changes.tcl, pt_eco_*.rpt
set env(PT_STOP_BEFORE_REPORTS) 1
source $env(PT_PRE)
set out $env(PT_OUT)
report_clock_timing -type summary -nosplit > $out/pt_eco_clock_summary.rpt
report_global_timing > $out/pt_eco_before.rpt
report_timing -delay_type min -from [all_registers -clock_pins] -to [all_registers -data_pins] -max_paths 5 -nosplit > $out/pt_eco_hold_paths.rpt
report_timing -delay_type min -from [all_registers -clock_pins] -to [all_registers -data_pins] -max_paths 400 -nworst 1 \
  -path_type end -slack_lesser_than 0.0 -nosplit > $out/pt_eco_hold_ends.rpt
report_timing -delay_type min -from [remove_from_collection [all_inputs] [get_ports $clkp]] -max_paths 3 -nosplit > $out/pt_eco_hold_in.rpt
# PT_ECO_PHYS="<FC design library> <block>": placement-aware hold fixing (occupied_site: buffers go to free sites next
# to the pins they fix). Without it (physical_mode none) the v12 ECO's buffers were placed by FC far from their nets
# and route_eco's detours took reg->reg from -0.04 to -0.35 ns. PT_ECO_SETUP_MARGIN (ns): setup slack a hold fix keeps.
set pm none
if {[info exists env(PT_ECO_PHYS)]} {
  set_eco_options -physical_icc2_lib [lindex $env(PT_ECO_PHYS) 0] -physical_icc2_blocks [lindex $env(PT_ECO_PHYS) 1] \
    -log_file $out/pt_eco_phys.log
  check_eco > $out/pt_eco_check.rpt
  set pm occupied_site
}
set sm [expr {[info exists env(PT_ECO_SETUP_MARGIN)] ? $env(PT_ECO_SETUP_MARGIN) : 0.0}]
fix_eco_timing -type hold -methods {size_cell insert_buffer} -buffer_list $env(PT_ECO_BUFS) -physical_mode $pm \
  -setup_margin $sm -verbose > $out/pt_eco_hold.log
# setup sizing only with PT_ECO_SETUP=1: on P&R v9 its 22.5k unplaced size changes made route_eco start from 39k DRCs
# and its detours took reg->reg WNS from -0.16 to -1.06 ns (the 234 hold buffers alone are harmless)
if {[info exists env(PT_ECO_SETUP)]} {
  # PT_ECO_SETUP_METHODS: e.g. {size_cell remove_buffer} where hold-fix delay cells made a path setup-critical (v17)
  set smeth [expr {[info exists env(PT_ECO_SETUP_METHODS)] ? $env(PT_ECO_SETUP_METHODS) : {size_cell}}]
  fix_eco_timing -type setup -methods $smeth -physical_mode $pm -verbose > $out/pt_eco_setup.log
}
report_global_timing > $out/pt_eco_after.rpt
report_timing -max_paths 5 -nosplit > $out/pt_eco_after_paths.rpt
report_timing -delay_type min -max_paths 5 -nosplit >> $out/pt_eco_after_paths.rpt
write_changes -format icc2tcl -output $out/[expr {[info exists env(PT_ECO_OUT)] ? $env(PT_ECO_OUT) : "eco_changes.tcl"}]
exit
