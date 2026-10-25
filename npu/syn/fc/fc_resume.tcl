# Continue fc.tcl from a checkpoint in $FC_OUT/$FC_TOP.dlib.  env: FC_TOP, FC_OUT, FC_FROM (s1_compile | s2_clock),
# [FC_SKIP_FINAL_OPTO=1] (go straight from clock routing to route_auto; route_opt still optimises timing)
set top  $env(FC_TOP)
set out  $env(FC_OUT)
set from $env(FC_FROM)
set cong [expr {[info exists env(FC_CONG)] && $env(FC_CONG)}]
set_host_options -max_cores 16
open_lib $out/$top.dlib
open_block $out/$top.dlib:$from
if {$from eq "s1_compile"} {
  clock_opt -to route_clock
  save_block -as $out/$top.dlib:s2_clock
}
if {!([info exists env(FC_SKIP_FINAL_OPTO)] && $env(FC_SKIP_FINAL_OPTO))} { clock_opt -from final_opto }
source $env(FC_DIR)/fc_finish.tcl
