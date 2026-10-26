# PrimeTime: where does SRAM macro power go?  After pt.tcl's setup (link, parasitics, SAIF), per-macro power with the
# enable probability of its CEB pin(s) (fraction of cycles the macro is accessed; per port summed for dual-port), aggregated by block path.
#   env as pt.tcl + PT_SAIF; writes $PT_OUT/pt_mem.rpt and the whole design's report_power (pt_mem_power*.rpt)
source $env(PT_PRE)
set out $env(PT_OUT)
set f [open $out/pt_mem.rpt w]
array set grp {}
array set gen {}
array set gn {}
foreach_in_collection c [get_cells -hier -filter "is_memory_cell == true"] {
  set n [get_object_name $c]
  set p [get_attribute -quiet $c total_power]
  # enabled fraction: CEB low; a dual-port macro (CEBA write port, CEBB read port) counts both ports' accesses
  set en 0.0
  foreach pn {CEB CEBA CEBB} {
    set ceb [get_pins -quiet $n/$pn]
    if {![sizeof_collection $ceb]} continue
    set sp1 [get_attribute -quiet $ceb static_probability]
    if {$sp1 eq ""} { set sp1 1.0 }
    set en [expr {$en + 1.0 - $sp1}]
  }
  # block: path up to the 5th level
  set parts [split $n /]
  set key [join [lrange $parts 0 [expr {min(5, [llength $parts] - 2)}]] /]
  if {![info exists grp($key)]} { set grp($key) 0.0; set gen($key) 0.0; set gn($key) 0 }
  set grp($key) [expr {$grp($key) + $p}]
  set gen($key) [expr {$gen($key) + $en}]
  incr gn($key)
  puts $f [format "%-110s %10.3e W  enabled %.3f" $n $p $en]
}
puts $f "\n# by block: macros, total W, mean enabled fraction"
foreach k [lsort [array names grp]] {
  puts $f [format "%-90s %4d %10.4f W  %.3f" $k $gn($k) $grp($k) [expr {$gen($k) / $gn($k)}]]
}
close $f
report_power -nosplit > $out/pt_mem_power.rpt
report_power -hierarchy -levels 3 -nosplit > $out/pt_mem_power_hier.rpt
exit
