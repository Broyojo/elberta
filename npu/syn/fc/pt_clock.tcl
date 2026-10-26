# PrimeTime: clock-tree diagnosis of a routed FC block (after pt.tcl's setup with PT_STOP_AFTER_POWER, no SAIF):
# worst hold paths, the latest / earliest register clock latencies, the largest skews.
#   env as pt.tcl; writes $PT_OUT/pt_clock.rpt
source $env(PT_PRE)
set out $env(PT_OUT)
report_timing -delay_type min -max_paths 5 -nosplit > $out/pt_clock.rpt
report_clock_timing -type latency -nworst 40 -nosplit >> $out/pt_clock.rpt
report_clock_timing -type latency -capture -nworst 40 -nosplit >> $out/pt_clock.rpt
report_clock_timing -type skew -nworst 20 -nosplit >> $out/pt_clock.rpt
exit
