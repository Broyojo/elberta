# Fusion Compiler: apply a PrimeTime ECO change list (pt_eco.tcl) to a routed block, place and route the changes,
# then write reports, netlist and parasitics like fc_finish.tcl.
#   env: FC_TOP, FC_OUT (dlib dir, block :done), FC_ECO (change list); saves :eco
set top $env(FC_TOP); set out $env(FC_OUT)
set_host_options -max_cores 16
open_lib $out/$top.dlib
catch {remove_blocks -force $out/$top.dlib:eco}
copy_block -from $out/$top.dlib:done -to $out/$top.dlib:eco
open_block $out/$top.dlib:eco
if {![sizeof_collection [get_power_domains -quiet pd_top]]} {
  foreach c {{create_power_domain pd_top -scope {/}} {create_supply_port VDDIn -domain pd_top} {create_supply_port VSSIn -domain pd_top}
             {create_supply_net VDDNet -domain pd_top} {create_supply_net VSSNet -domain pd_top}
             {connect_supply_net VDDNet -ports VDDIn} {connect_supply_net VSSNet -ports VSSIn}
             {set_domain_supply_net pd_top -primary_power_net VDDNet -primary_ground_net VSSNet}} { catch {eval $c} }
}
commit_upf
current_scenario scenario_tt; current_corner corner_tt
set_voltage 0.9 -object_list {VDDNet}; set_voltage 0 -object_list {VSSNet}
source -echo $env(FC_ECO)
place_eco_cells -eco_changed_cells -legalize_mode minimum_physical_impact
route_eco -max_detail_route_iterations 20
report_qor > $out/qor.4.eco.rpt
report_timing -max_paths 5 -nosplit > $out/timing.eco.rpt
report_timing -delay_type min -max_paths 5 -nosplit >> $out/timing.eco.rpt
report_area -nosplit > $out/area.eco.rpt
report_power -nosplit > $out/power.eco.rpt
check_routes > $out/check_routes.eco.rpt
write_verilog -exclude {pg_objects} $out/$top.eco.v
write_parasitics -output $out/${top}_eco
save_block
exit
