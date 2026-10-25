# PrimeTime: SoC power with the RTL SAIF on the logic and the RTL enable activity of every SRAM wrapper on its macros
# (mem_act_tcl.py), since an RTL SAIF cannot reach the macro pins of the routed netlist.  env as pt.tcl + PT_MEMACT
source $env(PT_PRE)
source $env(PT_MEMACT)
update_power
report_power -nosplit > $env(PT_OUT)/pt_power_memact.rpt
exit
