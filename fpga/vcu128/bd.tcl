# Block design "shell" for the VCU128 SoC prototype: PCIe XDMA (host access), the SoC memory, one SmartConnect
# joining them, and a GPIO block on the XDMA AXI-Lite BAR for SoC reset / boot control.
# $mem = ddr: 4 GB DDR4 (the SoC uses 2 GB);  hbm: 8 GB HBM (both stacks, one AXI port through the HBM switch)
# followed by the 4 GB DDR4 = 12 GB.  Memory offset x = SoC physical address - 0x8000_0000 (top.v subtracts it):
#   memory space (XDMA M_AXI and S_SOCMEM)  ddr: 0x0 + 4G DDR4      hbm: 0x0 + 8G HBM, 0x2_0000_0000 + 4G DDR4
#   XDMA M_AXI only:    0x4_0000_0000 + 16G  M_FBUS: the SoC front bus (coherent; low 34 bits = SoC physical address)
#   XDMA M_AXI_LITE:    0x0                 axi_gpio: ch1 out[0] SoC reset (1 at power-up), out[1] custom_boot,
#                                           out[7:4] LEDs; ch2 in = status (see top.v);  0x10000 DDR4 ECC registers
# $socmem_w: width of the SoC memory port (64, or 512 for NpuFpgaPerfConfig).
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
if {$mem eq "hbm"} {
  # HBM reference / APB clock (100 MHz) and AXI clock (300 MHz) from the board's 300 MHz sysclk1
  create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:diff_clock_rtl:1.0 sysclk1_300
  set_property CONFIG.FREQ_HZ 300000000 [get_bd_intf_ports sysclk1_300]
  set cw [create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz clk_hbm]
  set_property -dict [list CONFIG.PRIM_SOURCE Differential_clock_capable_pin CONFIG.PRIM_IN_FREQ 300 \
    CONFIG.CLKOUT2_USED true CONFIG.CLKOUT1_REQUESTED_OUT_FREQ 100 CONFIG.CLKOUT2_REQUESTED_OUT_FREQ 300 \
    CONFIG.RESET_TYPE ACTIVE_HIGH] $cw
  connect_bd_intf_net [get_bd_intf_ports sysclk1_300] [get_bd_intf_pins clk_hbm/CLK_IN1_D]
  connect_bd_net [get_bd_ports reset] [get_bd_pins clk_hbm/reset]
  set hbm [create_bd_cell -type ip -vlnv xilinx.com:ip:hbm hbm_0]
  set cfg [list CONFIG.USER_HBM_DENSITY 8GB CONFIG.USER_HBM_STACK 2 CONFIG.USER_SWITCH_ENABLE_00 TRUE \
    CONFIG.USER_SWITCH_ENABLE_01 TRUE CONFIG.USER_APB_EN false CONFIG.USER_AXI_CLK_FREQ 300 \
    CONFIG.USER_HBM_REF_CLK_0 100 CONFIG.USER_HBM_REF_CLK_1 100 CONFIG.USER_CLK_SEL_LIST0 AXI_00_ACLK \
    CONFIG.USER_CLK_SEL_LIST1 AXI_16_ACLK CONFIG.USER_SAXI_00 true]
  for {set i 1} {$i < 32} {incr i} { lappend cfg CONFIG.USER_SAXI_[format %02d $i] false }
  set_property -dict $cfg $hbm
  foreach c {HBM_REF_CLK_0 HBM_REF_CLK_1} { connect_bd_net [get_bd_pins clk_hbm/clk_out1] [get_bd_pins hbm_0/$c] }
  foreach c [get_bd_pins -quiet hbm_0/APB_*_PCLK] { connect_bd_net [get_bd_pins clk_hbm/clk_out1] $c }
  connect_bd_net [get_bd_pins clk_hbm/clk_out2] [get_bd_pins hbm_0/AXI_00_ACLK]
  set rst_hbm [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst_hbm]
  connect_bd_net [get_bd_pins clk_hbm/clk_out2] [get_bd_pins rst_hbm/slowest_sync_clk]
  connect_bd_net [get_bd_pins clk_hbm/locked] [get_bd_pins rst_hbm/dcm_locked]
  connect_bd_net [get_bd_ports reset] [get_bd_pins rst_hbm/ext_reset_in]
  connect_bd_net [get_bd_pins rst_hbm/peripheral_aresetn] [get_bd_pins hbm_0/AXI_00_ARESET_N]
  foreach c [get_bd_pins -quiet hbm_0/APB_*_PRESET_N] { connect_bd_net [get_bd_pins rst_hbm/peripheral_aresetn] $c }
  # memory ready = DDR4 calibrated and both HBM stacks initialised
  set rdy [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat rdy_cat]
  set_property CONFIG.NUM_PORTS 3 $rdy
  connect_bd_net [get_bd_pins ddr4_0/c0_init_calib_complete] [get_bd_pins rdy_cat/In0]
  connect_bd_net [get_bd_pins hbm_0/apb_complete_0] [get_bd_pins rdy_cat/In1]
  connect_bd_net [get_bd_pins hbm_0/apb_complete_1] [get_bd_pins rdy_cat/In2]
  set rdya [create_bd_cell -type ip -vlnv xilinx.com:ip:util_reduced_logic rdy_and]
  set_property -dict [list CONFIG.C_SIZE 3 CONFIG.C_OPERATION and] $rdya
  connect_bd_net [get_bd_pins rdy_cat/dout] [get_bd_pins rdy_and/Op1]
  connect_bd_net [get_bd_pins rdy_and/Res] [get_bd_ports ddr_ready]
} else {
  connect_bd_net [get_bd_pins ddr4_0/c0_init_calib_complete] [get_bd_ports ddr_ready]
}
create_bd_port -dir O pcie_link_up
connect_bd_net [get_bd_pins xdma_0/user_lnk_up] [get_bd_ports pcie_link_up]
set sm [create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:aximm_rtl:1.0 S_SOCMEM]
set_property -dict [list CONFIG.PROTOCOL AXI4 CONFIG.DATA_WIDTH $socmem_w CONFIG.ADDR_WIDTH 34 CONFIG.ID_WIDTH 4 \
  CONFIG.HAS_REGION 0 CONFIG.NUM_READ_OUTSTANDING 16 CONFIG.NUM_WRITE_OUTSTANDING 16] $sm
set fb [create_bd_intf_port -mode Master -vlnv xilinx.com:interface:aximm_rtl:1.0 M_FBUS]
set_property -dict [list CONFIG.PROTOCOL AXI4 CONFIG.DATA_WIDTH 64 CONFIG.ADDR_WIDTH 64 \
  CONFIG.HAS_REGION 0 CONFIG.HAS_QOS 0 CONFIG.NUM_READ_OUTSTANDING 1 CONFIG.NUM_WRITE_OUTSTANDING 1] $fb
set_property CONFIG.ASSOCIATED_BUSIF {S_SOCMEM:M_FBUS} [get_bd_ports soc_clk]
set_property CONFIG.FREQ_HZ [expr {int($soc_mhz * 1000000)}] [get_bd_ports soc_clk]

# ---- SmartConnect: {XDMA, SoC memory port} -> {DDR4, SoC front bus}
set sc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect sc_0]
set_property -dict [list CONFIG.NUM_SI 2 CONFIG.NUM_MI [expr {$mem eq "hbm" ? 3 : 2}] CONFIG.NUM_CLKS [expr {$mem eq "hbm" ? 4 : 3}]] $sc
connect_bd_intf_net [get_bd_intf_pins xdma_0/M_AXI] [get_bd_intf_pins sc_0/S00_AXI]
connect_bd_intf_net [get_bd_intf_ports S_SOCMEM] [get_bd_intf_pins sc_0/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins sc_0/M00_AXI] [get_bd_intf_pins ddr4_0/C0_DDR4_S_AXI]
connect_bd_intf_net [get_bd_intf_pins sc_0/M01_AXI] [get_bd_intf_ports M_FBUS]
connect_bd_net [get_bd_pins xdma_0/axi_aclk] [get_bd_pins sc_0/aclk]
connect_bd_net [get_bd_pins ddr4_0/addn_ui_clkout1] [get_bd_pins sc_0/aclk1]
connect_bd_net [get_bd_pins ddr4_0/c0_ddr4_ui_clk] [get_bd_pins sc_0/aclk2]
connect_bd_net [get_bd_pins rst_ddr/interconnect_aresetn] [get_bd_pins sc_0/aresetn]
if {$mem eq "hbm"} {
  connect_bd_intf_net [get_bd_intf_pins sc_0/M02_AXI] [get_bd_intf_pins hbm_0/SAXI_00]
  connect_bd_net [get_bd_pins clk_hbm/clk_out2] [get_bd_pins sc_0/aclk3]
}

# ---- address map
set ddrseg [get_bd_addr_segs ddr4_0/C0_DDR4_MEMORY_MAP/C0_DDR4_ADDRESS_BLOCK]
set ddroff [expr {$mem eq "hbm" ? 0x200000000 : 0}]
foreach sp {xdma_0/M_AXI S_SOCMEM} {
  assign_bd_address -target_address_space [get_bd_addr_spaces $sp] -offset $ddroff -range 4G $ddrseg
  if {$mem eq "hbm"} {
    # the 32 pseudo-channels (256 MB each) in order: 8 GB from 0 (global addressing through the HBM switch)
    foreach hs [get_bd_addr_segs -of_objects [get_bd_intf_pins hbm_0/SAXI_00]] {
      regexp {HBM_MEM(\d+)$} $hs -> n
      assign_bd_address -target_address_space [get_bd_addr_spaces $sp] -offset [expr {[scan $n %d] * 0x10000000}] -range 256M $hs
    }
  }
}
assign_bd_address -target_address_space [get_bd_addr_spaces xdma_0/M_AXI] -offset 0x400000000 -range 16G [get_bd_addr_segs M_FBUS/Reg]
exclude_bd_addr_seg -target_address_space [get_bd_addr_spaces S_SOCMEM] [get_bd_addr_segs M_FBUS/Reg]
assign_bd_address -target_address_space [get_bd_addr_spaces xdma_0/M_AXI_LITE] -offset 0x0 -range 64K [get_bd_addr_segs gpio_0/S_AXI/Reg]
assign_bd_address -target_address_space [get_bd_addr_spaces xdma_0/M_AXI_LITE] -offset 0x10000 -range 4K [get_bd_addr_segs ddr4_0/C0_DDR4_MEMORY_MAP_CTRL/C0_REG]
foreach sp [get_bd_addr_spaces] { foreach s [get_bd_addr_segs -of_objects $sp] { puts "ADDR $sp: $s [get_property offset $s] [get_property range $s]" } }
validate_bd_design
save_bd_design
