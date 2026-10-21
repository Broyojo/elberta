# Area breakdown of a routed Fusion Compiler block (run after fc.tcl):  FC_OUT=<dir> FC_TOP=<top> fc_shell -f fc_summary.tcl
# -> <dir>/summary.txt: core area, hard-macro area and count, standard-cell area, std-cell density over the
#    core area left after macros (keepout halos included), and the worst setup slack.
set out $env(FC_OUT)
set top $env(FC_TOP)
open_lib $out/$top.dlib
open_block $out/$top.dlib:done
set bb [get_attribute [current_block] core_area_bbox]
if {$bb eq ""} { set bb [get_attribute [get_core_area] bbox] }
set cw [expr {[lindex $bb 1 0] - [lindex $bb 0 0]}]
set ch [expr {[lindex $bb 1 1] - [lindex $bb 0 1]}]
set core [expr {$cw * $ch}]
set macros [get_cells -hierarchical -filter "is_hard_macro==true"]
set marea 0.0
foreach_in_collection m $macros { set marea [expr {$marea + [get_attribute $m area]}] }
set halo 0.0
foreach_in_collection m $macros {
  set b [get_attribute $m boundary_bbox]
  set w [expr {[lindex $b 1 0] - [lindex $b 0 0] + 2.0}]
  set h [expr {[lindex $b 1 1] - [lindex $b 0 1] + 2.0}]
  set halo [expr {$halo + $w * $h}]
}
set std [get_cells -hierarchical -filter "is_hard_macro==false && is_physical_only==false && ref_block.is_hierarchical==false"]
set sarea 0.0
foreach_in_collection c $std { set sarea [expr {$sarea + [get_attribute $c area]}] }
set f [open $out/summary.txt w]
puts $f "core_um2 $core"
puts $f "core_w_um $cw"
puts $f "core_h_um $ch"
puts $f "macro_count [sizeof_collection $macros]"
puts $f "macro_um2 $marea"
puts $f "macro_with_halo_um2 $halo"
puts $f "std_cell_um2 $sarea"
puts $f "std_cell_count [sizeof_collection $std]"
puts $f "std_density_outside_macros [expr {$sarea / ($core - $halo)}]"
puts $f "wns_ns [get_attribute [get_timing_paths -max_paths 1] slack]"
close $f
exit
