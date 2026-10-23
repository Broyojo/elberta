# HBM variant: the board 300 MHz sysclk1 feeds the HBM clock wizard
set_property PACKAGE_PIN G31 [get_ports sysclk1_300_clk_p]
set_property PACKAGE_PIN F31 [get_ports sysclk1_300_clk_n]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {sysclk1_300_clk_p sysclk1_300_clk_n}]
