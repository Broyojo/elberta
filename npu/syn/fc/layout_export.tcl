# Read-only geometry export of a routed block for the project page's layout figure (paper/layout_render.py):
#   FC_OUT=<dir with ChipTop.dlib> FC_BLOCK=eco2 LAYOUT_DIR=<out> fc_shell -f layout_export.tcl
# Writes, in um: cells_<class>.txt (std-cell bboxes per block), macros.txt (class + bbox per hard macro),
# wires_<layer>_detail_route.txt (routed shapes of layers with under 6M shapes) and counts.txt. Geometry only:
# no cell, macro or library names leave the database.
set out $env(FC_OUT)
set blk [expr {[info exists env(FC_BLOCK)] ? $env(FC_BLOCK) : "done"}]
cd $env(LAYOUT_DIR)
open_lib $out/ChipTop.dlib -read
open_block $out/ChipTop.dlib:$blk -read
set R system/tile_prci_domain/element_reset_domain_rockettile
# first match wins
set classes [list mxu "$R/npu/gemmE/*" vxu "$R/npu/vxuE/*" dma "$R/npu/dma/*" npu "$R/npu/*" \
  cpu "$R/*" l2 "system/coh_wrapper/l2/*" other "*"]
set std [get_cells -hierarchical -filter "is_hierarchical==false && is_physical_only==false && is_hard_macro==false"]
foreach {cl pat} $classes {
  set c [filter_collection $std "full_name=~$pat"]
  set std [remove_from_collection $std $c]
  set f [open cells_$cl.txt w]
  foreach b [get_attribute $c bbox] { puts $f [join [concat {*}$b] " "] }
  close $f
  puts "CLASS $cl [sizeof_collection $c]"
}
set f [open macros.txt w]
foreach_in_collection m [get_cells -hierarchical -filter "is_hard_macro==true"] {
  set n [get_attribute $m full_name]; set cl other
  foreach {k pat} $classes { if {[string match $pat $n]} { set cl $k; break } }
  puts $f "$cl [join [concat {*}[get_attribute $m bbox]] { }]"
}
close $f
set f [open counts.txt w]
foreach L {M1 M2 M3 M4 M5 M6 M7 M8 M9 AP} {
  set s [get_shapes -quiet -filter "layer_name==$L && shape_use==detail_route"]
  set n [sizeof_collection $s]
  puts $f "$L $n"
  if {$n > 0 && $n < 6000000} {
    set g [open wires_${L}_detail_route.txt w]
    foreach b [get_attribute $s bbox] { puts $g [join [concat {*}$b] " "] }
    close $g
  }
}
close $f
puts "BBOX [get_attribute [current_block] boundary_bbox]"
exit
