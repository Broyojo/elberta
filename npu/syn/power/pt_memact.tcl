# PrimeTime: SoC power with the RTL SAIF on the logic and the RTL enable activity of every SRAM wrapper on its macros
# (mem_act_tcl.py), since an RTL SAIF cannot reach the macro pins of the routed netlist.  env as pt.tcl + PT_MEMACT, PT_TAG
source $env(PT_PRE)
source $env(PT_MEMACT)
set mc [get_cells -hier -filter "is_memory_cell == true"]
echo "memory cells: [sizeof_collection $mc]"
foreach_in_collection m [get_cells -hier -filter "is_memory_cell == true && full_name =~ *vxuE/vrf_0/vrf_0_ext/*"] {
  set p [get_pins [get_object_name $m]/CEB]
  echo "[get_object_name $p] sp [get_attribute -quiet $p static_probability] tr [get_attribute -quiet $p toggle_rate]"
}
update_power
report_power -nosplit > $env(PT_OUT)/pt_power_memact_$env(PT_TAG).rpt
report_power -nosplit -hierarchy -levels 6 > $env(PT_OUT)/pt_power_memact_$env(PT_TAG)_hier.rpt
report_power -nosplit -cell [get_cells -hier -filter "is_memory_cell == true"] > $env(PT_OUT)/pt_power_memact_$env(PT_TAG)_macros.rpt
exit
