# Block design "shell" for the VCU128 SoC prototype: PCIe XDMA (host access), DDR4 (SoC memory), one
# SmartConnect joining them, and a GPIO block on the XDMA AXI-Lite BAR for SoC reset / boot control.
#   XDMA M_AXI space:   0x0_0000_0000 + 4G  DDR4 directly (SoC physical 0x8000_0000 + x)
#                       0x1_0000_0000 + 4G  M_FBUS: the SoC front bus (coherent; low 32 bits = SoC physical address)
#   S_SOCMEM space:     0x0 + 4G            DDR4 (top.v drops address bit 31 of the SoC memory port)
#   XDMA M_AXI_LITE:    0x0                 axi_gpio: ch1 out[0] SoC reset (1 at power-up), out[1] custom_boot,
#                                           out[7:2] LEDs; ch2 in = status (see top.v)
# soc_clk (SOC_MHZ) comes from the DDR4 IP's additional UI clock output.
set bd soc_shell
create_bd_design $bd

# ---- DDR4 (board preset: 4 GB + ECC, 72-bit components, 512-bit AXI)
set ddr [create_bd_cell -type ip -vlnv xilinx.com:ip:ddr4 ddr4_0]
# board connections create the ddr4_sdram / default_100mhz_clk / reset ports with the board's pin constraints
apply_board_connection -board_interface ddr4_sdram -ip_intf ddr4_0/C0_DDR4 -diagram $bd
apply_board_connection -board_interface default_100mhz_clk -ip_intf ddr4_0/C0_SYS_CLK -diagram $bd
apply_board_connection -board_interface reset -ip_intf ddr4_0/SYSTEM_RESET -diagram $bd
set_property CONFIG.ADDN_UI_CLKOUT1_FREQ_HZ $soc_mhz $ddr
set rst_ddr [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst_ddr]
connect_bd_net [get_bd_pins ddr4_0/c0_ddr4_ui_clk] [get_bd_pins rst_ddr/slowest_sync_clk]
connect_bd_net [get_bd_pins ddr4_0/c0_ddr4_ui_clk_sync_rst] [get_bd_pins rst_ddr/ext_reset_in]
connect_bd_net [get_bd_pins rst_ddr/peripheral_aresetn] [get_bd_pins ddr4_0/c0_ddr4_aresetn]

# ---- XDMA: Gen3 x4 capable (the host slot trains at Gen2 x4), 128-bit AXI at 250 MHz, 1 H2C + 1 C2H channel
set xdma [create_bd_cell -type ip -vlnv xilinx.com:ip:xdma xdma_0]
set_property -dict [list CONFIG.PCIE_BOARD_INTERFACE pci_express_x4 CONFIG.SYS_RST_N_BOARD_INTERFACE pcie_perstn \
  CONFIG.functional_mode DMA CONFIG.mode_selection Advanced \
  CONFIG.pl_link_cap_max_link_width X4 CONFIG.pl_link_cap_max_link_speed 8.0_GT/s \
  CONFIG.axi_data_width 128_bit CONFIG.axisten_freq 250 CONFIG.pf0_device_id 9034 \
  CONFIG.axilite_master_en true CONFIG.axilite_master_size 1 CONFIG.axilite_master_scale Megabytes \
  CONFIG.xdma_rnum_chnl 1 CONFIG.xdma_wnum_chnl 1 CONFIG.xdma_axi_intf_mm AXI_Memory_Mapped] $xdma
set refbuf [create_bd_cell -type ip -vlnv xilinx.com:ip:util_ds_buf pcie_refbuf]
set_property CONFIG.C_BUF_TYPE IBUFDSGTE $refbuf
create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:diff_clock_rtl:1.0 pcie_refclk
set_property CONFIG.FREQ_HZ 100000000 [get_bd_intf_ports pcie_refclk]
connect_bd_intf_net [get_bd_intf_ports pcie_refclk] [get_bd_intf_pins pcie_refbuf/CLK_IN_D]
connect_bd_net [get_bd_pins pcie_refbuf/IBUF_OUT] [get_bd_pins xdma_0/sys_clk_gt]
connect_bd_net [get_bd_pins pcie_refbuf/IBUF_DS_ODIV2] [get_bd_pins xdma_0/sys_clk]
create_bd_port -dir I -type rst pcie_perstn
set_property CONFIG.POLARITY ACTIVE_LOW [get_bd_ports pcie_perstn]
connect_bd_net [get_bd_ports pcie_perstn] [get_bd_pins xdma_0/sys_rst_n]
make_bd_intf_pins_external [get_bd_intf_pins xdma_0/pcie_mgt]
set zero [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant irq0]
set_property CONFIG.CONST_VAL 0 $zero
connect_bd_net [get_bd_pins irq0/dout] [get_bd_pins xdma_0/usr_irq_req]

# ---- GPIO on the AXI-Lite BAR
set gpio [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio gpio_0]
set_property -dict [list CONFIG.C_GPIO_WIDTH 8 CONFIG.C_ALL_OUTPUTS 1 CONFIG.C_DOUT_DEFAULT 0x00000001 \
  CONFIG.C_IS_DUAL 1 CONFIG.C_GPIO2_WIDTH 8 CONFIG.C_ALL_INPUTS_2 1] $gpio
# AXI-Lite: GPIO at 0x0, the DDR4 ECC control registers at 0x10000
set scl [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect scl_0]
set_property -dict [list CONFIG.NUM_SI 1 CONFIG.NUM_MI 2 CONFIG.NUM_CLKS 2] $scl
connect_bd_intf_net [get_bd_intf_pins xdma_0/M_AXI_LITE] [get_bd_intf_pins scl_0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins scl_0/M00_AXI] [get_bd_intf_pins gpio_0/S_AXI]
connect_bd_intf_net [get_bd_intf_pins scl_0/M01_AXI] [get_bd_intf_pins ddr4_0/C0_DDR4_S_AXI_CTRL]
connect_bd_net [get_bd_pins xdma_0/axi_aclk] [get_bd_pins scl_0/aclk]
connect_bd_net [get_bd_pins ddr4_0/c0_ddr4_ui_clk] [get_bd_pins scl_0/aclk1]
connect_bd_net [get_bd_pins xdma_0/axi_aresetn] [get_bd_pins scl_0/aresetn]
connect_bd_net [get_bd_pins xdma_0/axi_aclk] [get_bd_pins gpio_0/s_axi_aclk]
connect_bd_net [get_bd_pins xdma_0/axi_aresetn] [get_bd_pins gpio_0/s_axi_aresetn]
create_bd_port -dir O -from 7 -to 0 ctrl
create_bd_port -dir I -from 7 -to 0 status
connect_bd_net [get_bd_pins gpio_0/gpio_io_o] [get_bd_ports ctrl]
connect_bd_net [get_bd_ports status] [get_bd_pins gpio_0/gpio2_io_i]

# ---- SoC-facing ports (soc_clk domain)
create_bd_port -dir O -type clk soc_clk
connect_bd_net [get_bd_pins ddr4_0/addn_ui_clkout1] [get_bd_ports soc_clk]
create_bd_port -dir O ddr_ready
connect_bd_net [get_bd_pins ddr4_0/c0_init_calib_complete] [get_bd_ports ddr_ready]
create_bd_port -dir O pcie_link_up
connect_bd_net [get_bd_pins xdma_0/user_lnk_up] [get_bd_ports pcie_link_up]
set sm [create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:aximm_rtl:1.0 S_SOCMEM]
set_property -dict [list CONFIG.PROTOCOL AXI4 CONFIG.DATA_WIDTH 64 CONFIG.ADDR_WIDTH 32 CONFIG.ID_WIDTH 4 \
  CONFIG.HAS_REGION 0 CONFIG.NUM_READ_OUTSTANDING 16 CONFIG.NUM_WRITE_OUTSTANDING 16] $sm
set fb [create_bd_intf_port -mode Master -vlnv xilinx.com:interface:aximm_rtl:1.0 M_FBUS]
set_property -dict [list CONFIG.PROTOCOL AXI4 CONFIG.DATA_WIDTH 64 CONFIG.ADDR_WIDTH 64 \
  CONFIG.HAS_REGION 0 CONFIG.HAS_QOS 0 CONFIG.NUM_READ_OUTSTANDING 1 CONFIG.NUM_WRITE_OUTSTANDING 1] $fb
set_property CONFIG.ASSOCIATED_BUSIF {S_SOCMEM:M_FBUS} [get_bd_ports soc_clk]
set_property CONFIG.FREQ_HZ [expr {int($soc_mhz * 1000000)}] [get_bd_ports soc_clk]

# ---- SmartConnect: {XDMA, SoC memory port} -> {DDR4, SoC front bus}
set sc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect sc_0]
set_property -dict [list CONFIG.NUM_SI 2 CONFIG.NUM_MI 2 CONFIG.NUM_CLKS 3] $sc
connect_bd_intf_net [get_bd_intf_pins xdma_0/M_AXI] [get_bd_intf_pins sc_0/S00_AXI]
connect_bd_intf_net [get_bd_intf_ports S_SOCMEM] [get_bd_intf_pins sc_0/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins sc_0/M00_AXI] [get_bd_intf_pins ddr4_0/C0_DDR4_S_AXI]
connect_bd_intf_net [get_bd_intf_pins sc_0/M01_AXI] [get_bd_intf_ports M_FBUS]
connect_bd_net [get_bd_pins xdma_0/axi_aclk] [get_bd_pins sc_0/aclk]
connect_bd_net [get_bd_pins ddr4_0/addn_ui_clkout1] [get_bd_pins sc_0/aclk1]
connect_bd_net [get_bd_pins ddr4_0/c0_ddr4_ui_clk] [get_bd_pins sc_0/aclk2]
connect_bd_net [get_bd_pins rst_ddr/interconnect_aresetn] [get_bd_pins sc_0/aresetn]

# ---- address map
set ddrseg [get_bd_addr_segs ddr4_0/C0_DDR4_MEMORY_MAP/C0_DDR4_ADDRESS_BLOCK]
assign_bd_address -target_address_space [get_bd_addr_spaces xdma_0/M_AXI] -offset 0x0 -range 4G $ddrseg
assign_bd_address -target_address_space [get_bd_addr_spaces xdma_0/M_AXI] -offset 0x100000000 -range 4G [get_bd_addr_segs M_FBUS/Reg]
assign_bd_address -target_address_space [get_bd_addr_spaces S_SOCMEM] -offset 0x0 -range 4G $ddrseg
exclude_bd_addr_seg -target_address_space [get_bd_addr_spaces S_SOCMEM] [get_bd_addr_segs M_FBUS/Reg]
assign_bd_address -target_address_space [get_bd_addr_spaces xdma_0/M_AXI_LITE] -offset 0x0 -range 64K [get_bd_addr_segs gpio_0/S_AXI/Reg]
assign_bd_address -target_address_space [get_bd_addr_spaces xdma_0/M_AXI_LITE] -offset 0x10000 -range 4K [get_bd_addr_segs ddr4_0/C0_DDR4_MEMORY_MAP_CTRL/C0_REG]
foreach sp [get_bd_addr_spaces] { foreach s [get_bd_addr_segs -of_objects $sp] { puts "ADDR $sp: $s [get_property offset $s] [get_property range $s]" } }
validate_bd_design
save_bd_design
