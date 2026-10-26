# Continue fc.tcl from a checkpoint in $FC_OUT/$FC_TOP.dlib.  env: FC_TOP, FC_OUT, FC_FROM (s1_compile | s2_clock),
# [FC_MAX_TRAN="<clock ns> <data ns>"], [FC_SKIP_FINAL_OPTO=1] (go straight from clock routing to route_auto; route_opt still optimises timing)
set top  $env(FC_TOP)
set out  $env(FC_OUT)
set from $env(FC_FROM)
set cong [expr {[info exists env(FC_CONG)] && $env(FC_CONG)}]
set_host_options -max_cores 16
open_lib $out/$top.dlib
# drop the checkpoints after $from (a copied library still has them; this run saves its own)
set later [lrange {s2_clock s3_route done} [expr {$from eq "s1_compile" ? 0 : 1}] end]
foreach b $later { if {[catch {remove_blocks -force $out/$top.dlib:$b} e]} { puts "remove_blocks $b: $e" } }
open_block $out/$top.dlib:$from
# the block's saved power intent does not load back (FC writes create_power_domain -scope ., which it then rejects):
# create it again as fc.tcl does and commit it, or clock_opt stops with MV-004
if {![sizeof_collection [get_power_domains -quiet pd_top]]} {
  foreach c {{create_power_domain pd_top -scope {/}} {create_supply_port VDDIn -domain pd_top} {create_supply_port VSSIn -domain pd_top}
             {create_supply_net VDDNet -domain pd_top} {create_supply_net VSSNet -domain pd_top} {connect_supply_net VDDNet -ports VDDIn}
             {connect_supply_net VSSNet -ports VSSIn} {set_domain_supply_net pd_top -primary_power_net VDDNet -primary_ground_net VSSNet}} {
    if {[catch {eval $c} e]} { puts "power intent: $c: $e" }
  }
}
commit_upf
# and the supply voltages that go with it (without them clock_opt finds no usable buffers: OPT-045)
current_scenario scenario_tt
current_corner corner_tt
set_voltage 0.9 -object_list {VDDNet}
set_voltage 0 -object_list {VSSNet}
# FC_MAX_TRAN (as fc.tcl), applied to a checkpoint compiled without it
if {[info exists env(FC_MAX_TRAN)]} {
  current_scenario scenario_tt
  set_max_transition [lindex $env(FC_MAX_TRAN) 0] -clock_path [get_clocks clk]
  set_max_transition [lindex $env(FC_MAX_TRAN) 1] [current_design]
  report_constraint -max_transition -nosplit > $out/constraint.tran.$from.rpt
}
if {$from eq "s1_compile"} {
  clock_opt -to route_clock
  save_block -as $out/$top.dlib:s2_clock
}
if {!([info exists env(FC_SKIP_FINAL_OPTO)] && $env(FC_SKIP_FINAL_OPTO))} { clock_opt -from final_opto }
source $env(FC_DIR)/fc_finish.tcl
