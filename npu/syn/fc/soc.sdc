# ChipTop: clock_uncore is created by fc.tcl (FC_CLK_NS); debug and serial-link clocks are asynchronous to it.
create_clock -name jtag -period 50 [get_ports jtag_TCK]
create_clock -name serial_tl -period 10 [get_ports serial_tl_0_clock_in]
set_clock_groups -asynchronous -group {clk} -group {jtag} -group {serial_tl}
set_false_path -from [get_ports {reset_io jtag_reset}]
