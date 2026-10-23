# Incremental detail-route DRC clean-up of a routed FC block (the `done` block that fc.tcl saves), then the
# same reports and outputs as fc.tcl so run_pt.sh can sign it off.  env: FC_TOP, FC_OUT (holds $top.dlib),
# [FC_DRC_ITERS] (default 40)
set top $env(FC_TOP)
set out $env(FC_OUT)
set iters [expr {[info exists env(FC_DRC_ITERS)] ? $env(FC_DRC_ITERS) : 40}]
set_host_options -max_cores 16
lappend search_path /path/to/TN28HPCP/SYN
open_lib $out/$top.dlib
open_block $out/$top.dlib:done
check_routes > $out/drc.before.rpt
route_detail -incremental true -initial_drc_from_input true -max_number_iterations $iters
check_routes > $out/drc.after.rpt
report_qor > $out/qor.4.drcfix.rpt
report_timing -max_paths 5 -nosplit > $out/timing.route.rpt
report_area -nosplit > $out/area.route.rpt
report_utilization > $out/util.route.rpt
report_power -nosplit > $out/power.route.rpt
write_verilog -exclude {pg_objects} $out/$top.route.v
write_parasitics -output $out/$top
save_block -as $out/$top.dlib:drcfix
exit
