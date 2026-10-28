# Fusion Compiler RTL-to-route of one NPU block on TSMC 28HPC+ (9-track RVT, TT 0.9 V), adapted from the
# lab flow (~/EICHW/S0_scripts/fc).  env: FC_TOP, FC_RTL (space separated), FC_CLK_NS, FC_CLKPORT, FC_OUT,
# [FC_UTIL] (initial core utilisation, default 0.6), [FC_CONG] (congestion/DRC settings, below), [FC_MACRO_NDMS] (SRAM macro reference libraries from
# mk_macro_ndm.sh; the macros are placed by create_placement -floorplan and then fixed)
set top  $env(FC_TOP)
set out  $env(FC_OUT)
set clk  $env(FC_CLK_NS)
set clkp [expr {[info exists env(FC_CLKPORT)] ? $env(FC_CLKPORT) : "clock"}]
set util [expr {[info exists env(FC_UTIL)] ? $env(FC_UTIL) : 0.6}]
set_host_options -max_cores 16

set pd /path/to/TN28HPCP
lappend search_path $pd/SYN
file mkdir $out
create_lib -technology $pd/ORG/tsmc/PDK_Complete_Package/APR_Tech/Synopsys/tn28clpr002s1_1_9_1a/PRTF_ICC_28nm_Syn_V19_1a/tsmcn28_9lm6X1Z1UUTRDL.tf \
  -ref_libs [concat {tcbn28hpcplusbwp30p140tt0p9v25c_ccs.ndm tcbn28hpcplusbwp30p140cgtt0p9v25c_ccs.ndm} \
    [expr {[info exists env(FC_MACRO_NDMS)] ? $env(FC_MACRO_NDMS) : ""}]] $out/$top.dlib
read_parasitic_tech -name para_tt \
  -tlup $pd/ORG/tsmc/PDK_Complete_Package/RC_TLUplus/RC_TLUplus_crn28hpc+_1p09m+ut-alrdl_6x1z1u_typical/crn28hpc+_1p09m+ut-alrdl_6x1z1u_typical.tluplus \
  -layermap $pd/ORG/tsmc/PDK_Complete_Package/RC_Star_RCXT/RC_Star-RCXT_crn28hpc+_1p09m+ut-alrdl_6x1z1u_typical/Reference/MAP/star.map_icc_crn28hpc+_1p9m_6x1z1u_ut-alrdl

analyze -f sverilog [split $env(FC_RTL)]
elaborate $top
set_top_module $top
# the DMA's replicated zero-flag registers (one per 64 data bits, Dma.scala rdZero) must stay separate
if {[catch {set_register_merging [get_cells -hierarchical -quiet -filter "full_name =~ *rdZero*"] false} e]} {
  puts "set_register_merging: $e"
}
# FC_SAIF_MAP=1: record RTL -> gate name changes through the flow, so PrimeTime can annotate an RTL SAIF (pt.tcl PT_SAIF_MAP)
if {[info exists env(FC_SAIF_MAP)]} { if {[catch {saif_map -start} e]} { puts "saif_map -start failed: $e" } }

create_power_domain pd_top -scope {/}
create_supply_port VDDIn -domain pd_top
create_supply_port VSSIn -domain pd_top
create_supply_net VDDNet -domain pd_top
create_supply_net VSSNet -domain pd_top
connect_supply_net VDDNet -ports VDDIn
connect_supply_net VSSNet -ports VSSIn
set_domain_supply_net pd_top -primary_power_net VDDNet -primary_ground_net VSSNet

create_corner corner_tt
create_mode mode_tt
create_scenario -name scenario_tt -mode mode_tt -corner corner_tt
current_scenario scenario_tt
set_scenario_status scenario_tt -setup true -hold true -leakage_power true -dynamic_power true \
  -max_transition true -max_capacitance true -min_capacitance true -active true
current_corner corner_tt
set_voltage 0.9 -object_list {VDDNet}
set_voltage 0 -object_list {VSSNet}
set_scaling_lib_group -all
set_parasitic_parameters -early_spec para_tt -late_spec para_tt
current_mode mode_tt
create_clock -name clk -period $clk [get_ports $clkp]
set_clock_uncertainty 0.05 [get_clocks clk]
# FC_MAX_TRAN="<clock ns> <data ns>": transition limits (the lab flow sets none; without them P&R v8 left 2.8 ns clock
# transitions on the gated clocks of the DMA reorder buffers' flops, 1.3 ns of skew)
if {[info exists env(FC_MAX_TRAN)]} {
  set_max_transition [lindex $env(FC_MAX_TRAN) 0] -clock_path [get_clocks clk]
  set_max_transition [lindex $env(FC_MAX_TRAN) 1] [current_design]
}
set_input_delay [expr 0.2*$clk] -clock clk [remove_from_collection [all_inputs] [get_ports $clkp]]
set_output_delay [expr 0.2*$clk] -clock clk [all_outputs]
if {[info exists env(FC_SDC)]} { source $env(FC_SDC) }

initialize_floorplan -core_utilization $util -side_ratio {1 1} -core_offset {2 2}
place_pins -self
set_placement_spacing_rule -labels {X Y} {0 1}
save_block -as $out/$top.dlib:s0_setup

# FC_CONG=1: pin-density-aware placement with more spreading in congested regions and higher routing effort
# (the remaining route DRCs are M1/M2 shorts / end-of-line spacing in dense shifter and mux logic), plus a
# final incremental detail-route pass
set cong [expr {[info exists env(FC_CONG)] && $env(FC_CONG)}]
if {$cong} {
  foreach {o v} {place.coarse.pin_density_aware true place.coarse.congestion_driven_max_util 0.8
                 place_opt.congestion.effort high route.global.effort_level high
                 route.detail.drc_convergence_effort_level high route.detail.repair_shorts_over_hotspots_effort_level high} {
    if {[catch {set_app_options -name $o -value $v} e]} { puts "FC_CONG: $o not set: $e" }
  }
}
# FC_CCD=1: concurrent clock and data optimization (useful skew) in clock_opt and route_opt: the paths left at
# 1 GHz in P&R v9 start or end at dual-port SRAM macros (0.74 ns clock-to-Q), which skew can trade against
if {[info exists env(FC_CCD)] && $env(FC_CCD)} {
  foreach o {clock_opt.flow.enable_ccd route_opt.flow.enable_ccd} {
    if {[catch {set_app_options -name $o -value true} e]} { puts "FC_CCD: $o not set: $e" }
  }
}
set macros {}
if {[info exists env(FC_MACRO_NDMS)]} {
  compile_fusion -to logic_opto
  set macros [get_cells -hierarchical -filter "is_hard_macro==true"]
  puts "hard macros: [sizeof_collection $macros]"
  create_keepout_margin -type hard -outer {1 1 1 1} $macros
  create_placement -floorplan -effort high
  set_attribute $macros physical_status fixed
  report_utilization > $out/util.0.floorplan.rpt
  compile_fusion -from initial_place
} else {
  compile_fusion
}
report_qor > $out/qor.1.compile.rpt
save_block -as $out/$top.dlib:s1_compile
# the compiled (placed, unrouted) netlist: a gate-level simulation can check function a day before routing ends
write_verilog -exclude {pg_objects} $out/$top.compile.v
# clock_opt in two parts with a checkpoint between: P&R v6 died of an internal FC error in clock_opt / final_opto
# after ~2 days of CPU.  fc_resume.tcl (run_fc.sh with FC_FROM=s1_compile|s2_clock) continues from a checkpoint.
clock_opt -to route_clock
save_block -as $out/$top.dlib:s2_clock
clock_opt -from final_opto
source $env(FC_DIR)/fc_finish.tcl
