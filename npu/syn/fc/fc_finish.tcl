# Shared tail of fc.tcl and fc_resume.tcl: route, reports, netlist, parasitics, SAIF name map
report_qor > $out/qor.2.cts.rpt
route_auto
route_opt
save_block -as $out/$top.dlib:s3_route
if {$cong} { route_detail -incremental true -initial_drc_from_input true -max_number_iterations 40 }
report_qor > $out/qor.3.route.rpt
report_timing -max_paths 5 -nosplit > $out/timing.route.rpt
report_area -nosplit > $out/area.route.rpt
report_utilization > $out/util.route.rpt
report_power -nosplit > $out/power.route.rpt
write_verilog -exclude {pg_objects} $out/$top.route.v
write_parasitics -output $out/$top
if {[info exists env(FC_SAIF_MAP)]} {
  if {[catch {saif_map -write_map $out/$top.saif.map -type ptpx} e]} { puts "saif_map -write_map failed: $e" }
}
save_block -as $out/$top.dlib:done
exit
