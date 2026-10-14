# Catapult HLS of the MXU lane slice at 1 GHz on TSMC 28HPC+ RVT TT 0.9V
options set Input/CppStandard c++17
project new -name mxu_hls
solution file add ./mxu_lane.cpp -type C++
solution file add ./tb.cpp -type C++ -exclude true
go analyze
directive set -DESIGN_HIERARCHY mxu_lanes
go compile
solution options set /ComponentLibs/SearchPath /path/to/TN28HPCP/CAT -append
solution library add TN28HPCP_RVT_TT_0p9v_BASE -- -rtlsyntool DesignCompiler -vendor TSMC -technology HPCP28nm_RVT_TT_0p9v
go libraries
directive set -CLOCKS {clk {-CLOCK_PERIOD 1.0 -CLOCK_EDGE rising -CLOCK_HIGH_TIME 0.5 -RESET_SYNC_NAME rst -RESET_KIND sync}}
go assembly
directive set /mxu_lanes/core/main -PIPELINE_INIT_INTERVAL 1
go architect
go allocate
go schedule
go dpfsm
go extract
project save
