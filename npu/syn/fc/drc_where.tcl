# Where are a routed block's route DRCs?  Counts by type x layer, and how many lie within 3 um of a hard
# macro.  env: FC_TOP, FC_OUT, [FC_BLOCK] (default done)
set top $env(FC_TOP)
set out $env(FC_OUT)
set blk [expr {[info exists env(FC_BLOCK)] ? $env(FC_BLOCK) : "done"}]
lappend search_path /path/to/TN28HPCP/SYN
open_lib $out/$top.dlib
open_block $out/$top.dlib:$blk
set dm [open_drc_error_data -name zroute.err]
set errs [get_drc_errors -error_data $dm]
puts "errors: [sizeof_collection $errs]"
set mb {}
foreach_in_collection m [get_cells -hierarchical -filter "is_hard_macro==true"] {
  set b [get_attribute $m boundary_bbox]
  lappend mb [list [expr [lindex $b 0 0]-3] [expr [lindex $b 0 1]-3] [expr [lindex $b 1 0]+3] [expr [lindex $b 1 1]+3]]
}
array set cnt {}
set nearm 0
foreach_in_collection e $errs {
  set t [get_attribute $e type_name]
  set l [get_object_name [get_attribute -quiet $e layers]]
  set k "$t | $l"
  if {[info exists cnt($k)]} { incr cnt($k) } else { set cnt($k) 1 }
  set b [get_attribute $e bbox]
  set x [expr ([lindex $b 0 0]+[lindex $b 1 0])/2.0]; set y [expr ([lindex $b 0 1]+[lindex $b 1 1])/2.0]
  foreach r $mb {
    if {$x >= [lindex $r 0] && $x <= [lindex $r 2] && $y >= [lindex $r 1] && $y <= [lindex $r 3]} { incr nearm; break }
  }
}
set f [open $out/drc_where.rpt w]
puts $f "errors [sizeof_collection $errs], within 3 um of a hard macro: $nearm"
foreach k [lsort [array names cnt]] { puts $f [format "%6d  %s" $cnt($k) $k] }
close $f
exit
