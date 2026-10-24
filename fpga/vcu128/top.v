// VCU128 top level: the soc_shell block design (PCIe XDMA + DDR4 + SmartConnect + control GPIO, bd.tcl) and the
// Chipyard ChipTop (NpuFpgaConfig) on soc_clk. With `define NO_SOC the SoC is left out (shell bring-up build:
// the memory port is idle and the front-bus window is a scratch register). `define BIG_MEM: the hbm block design
// (8 GB HBM + 4 GB DDR4, SoC with 12 GB of memory and 34-bit addresses).
`timescale 1ns/1ps
module top (
  input  wire        default_100mhz_clk_clk_p, default_100mhz_clk_clk_n,   // DDR4 reference (board 100 MHz)
  input  wire        reset,                                                // CPU_RESET push button (active high)
  output wire        ddr4_sdram_act_n, ddr4_sdram_bg, ddr4_sdram_ck_c, ddr4_sdram_ck_t, ddr4_sdram_cke,
  output wire        ddr4_sdram_odt, ddr4_sdram_reset_n,
  output wire [16:0] ddr4_sdram_adr,
  output wire [1:0]  ddr4_sdram_ba, ddr4_sdram_cs_n,
  inout  wire [8:0]  ddr4_sdram_dm_n, ddr4_sdram_dqs_c, ddr4_sdram_dqs_t,
  inout  wire [71:0] ddr4_sdram_dq,
  input  wire        pcie_refclk_clk_p, pcie_refclk_clk_n,
  input  wire        pcie_perstn,
  input  wire [3:0]  pcie_mgt_rxp, pcie_mgt_rxn,
  output wire [3:0]  pcie_mgt_txp, pcie_mgt_txn,
  output wire        uart0_tx,
  input  wire        uart0_rx,
  output wire [7:0]  led
);
`ifdef WIDE_MEM
  localparam MW = 512;   // SoC memory port data width
`else
  localparam MW = 64;
`endif
`ifdef BIG_MEM
  localparam AW = 34, LAYOUT = 3'd2;
`else
  localparam AW = 32, LAYOUT = 3'd1;
`endif
  wire soc_clk, ddr_ready, pcie_link_up;
  wire [7:0] ctrl;
  wire [15:0] status;
  wire [2:0] mem_detail;

  // SoC memory port (S_SOCMEM) and front-bus window (M_FBUS)
  wire        sm_awvalid, sm_awready, sm_wvalid, sm_wready, sm_wlast, sm_bvalid, sm_bready;
  wire        sm_arvalid, sm_arready, sm_rvalid, sm_rready, sm_rlast, sm_awlock, sm_arlock;
  wire [3:0]  sm_awid, sm_arid, sm_bid, sm_rid, sm_awcache, sm_arcache, sm_awqos, sm_arqos;
  wire [33:0] sm_awaddr, sm_araddr;
  wire [7:0]  sm_awlen, sm_arlen;
  wire [MW/8-1:0] sm_wstrb;
  wire [2:0]  sm_awsize, sm_arsize, sm_awprot, sm_arprot;
  wire [1:0]  sm_awburst, sm_arburst, sm_bresp, sm_rresp;
  wire [MW-1:0] sm_wdata, sm_rdata;
  wire        fb_awvalid, fb_awready, fb_wvalid, fb_wready, fb_wlast, fb_bvalid, fb_bready;
  wire        fb_arvalid, fb_arready, fb_rvalid, fb_rready, fb_rlast, fb_awlock, fb_arlock;
  wire [63:0] fb_awaddr, fb_araddr, fb_wdata, fb_rdata;
  wire [7:0]  fb_awlen, fb_arlen, fb_wstrb;
  wire [2:0]  fb_awsize, fb_arsize, fb_awprot, fb_arprot;
  wire [1:0]  fb_awburst, fb_arburst, fb_bresp, fb_rresp;
  wire [3:0]  fb_awcache, fb_arcache;

  soc_shell_wrapper shell (
    .ddr4_sdram_act_n(ddr4_sdram_act_n), .ddr4_sdram_adr(ddr4_sdram_adr), .ddr4_sdram_ba(ddr4_sdram_ba),
    .ddr4_sdram_bg(ddr4_sdram_bg), .ddr4_sdram_ck_c(ddr4_sdram_ck_c), .ddr4_sdram_ck_t(ddr4_sdram_ck_t),
    .ddr4_sdram_cke(ddr4_sdram_cke), .ddr4_sdram_cs_n(ddr4_sdram_cs_n), .ddr4_sdram_dm_n(ddr4_sdram_dm_n),
    .ddr4_sdram_dq(ddr4_sdram_dq), .ddr4_sdram_dqs_c(ddr4_sdram_dqs_c), .ddr4_sdram_dqs_t(ddr4_sdram_dqs_t),
    .ddr4_sdram_odt(ddr4_sdram_odt), .ddr4_sdram_reset_n(ddr4_sdram_reset_n),
    .default_100mhz_clk_clk_p(default_100mhz_clk_clk_p), .default_100mhz_clk_clk_n(default_100mhz_clk_clk_n),
    .reset(reset),
`ifdef BIG_MEM
    .mem_detail(mem_detail),
`endif
    .pcie_refclk_clk_p(pcie_refclk_clk_p), .pcie_refclk_clk_n(pcie_refclk_clk_n), .pcie_perstn(pcie_perstn),
    .pcie_mgt_0_rxp(pcie_mgt_rxp), .pcie_mgt_0_rxn(pcie_mgt_rxn), .pcie_mgt_0_txp(pcie_mgt_txp), .pcie_mgt_0_txn(pcie_mgt_txn),
    .ctrl(ctrl), .status(status), .soc_clk(soc_clk), .ddr_ready(ddr_ready), .pcie_link_up(pcie_link_up),
    .S_SOCMEM_awid(sm_awid), .S_SOCMEM_awaddr(sm_awaddr), .S_SOCMEM_awlen(sm_awlen), .S_SOCMEM_awsize(sm_awsize),
    .S_SOCMEM_awburst(sm_awburst), .S_SOCMEM_awlock(sm_awlock), .S_SOCMEM_awcache(sm_awcache), .S_SOCMEM_awprot(sm_awprot),
    .S_SOCMEM_awqos(sm_awqos), .S_SOCMEM_awvalid(sm_awvalid), .S_SOCMEM_awready(sm_awready),
    .S_SOCMEM_wdata(sm_wdata), .S_SOCMEM_wstrb(sm_wstrb), .S_SOCMEM_wlast(sm_wlast), .S_SOCMEM_wvalid(sm_wvalid), .S_SOCMEM_wready(sm_wready),
    .S_SOCMEM_bid(sm_bid), .S_SOCMEM_bresp(sm_bresp), .S_SOCMEM_bvalid(sm_bvalid), .S_SOCMEM_bready(sm_bready),
    .S_SOCMEM_arid(sm_arid), .S_SOCMEM_araddr(sm_araddr), .S_SOCMEM_arlen(sm_arlen), .S_SOCMEM_arsize(sm_arsize),
    .S_SOCMEM_arburst(sm_arburst), .S_SOCMEM_arlock(sm_arlock), .S_SOCMEM_arcache(sm_arcache), .S_SOCMEM_arprot(sm_arprot),
    .S_SOCMEM_arqos(sm_arqos), .S_SOCMEM_arvalid(sm_arvalid), .S_SOCMEM_arready(sm_arready),
    .S_SOCMEM_rid(sm_rid), .S_SOCMEM_rdata(sm_rdata), .S_SOCMEM_rresp(sm_rresp), .S_SOCMEM_rlast(sm_rlast),
    .S_SOCMEM_rvalid(sm_rvalid), .S_SOCMEM_rready(sm_rready),
    .M_FBUS_awaddr(fb_awaddr), .M_FBUS_awlen(fb_awlen), .M_FBUS_awsize(fb_awsize), .M_FBUS_awburst(fb_awburst),
    .M_FBUS_awlock(fb_awlock), .M_FBUS_awcache(fb_awcache), .M_FBUS_awprot(fb_awprot), .M_FBUS_awvalid(fb_awvalid), .M_FBUS_awready(fb_awready),
    .M_FBUS_wdata(fb_wdata), .M_FBUS_wstrb(fb_wstrb), .M_FBUS_wlast(fb_wlast), .M_FBUS_wvalid(fb_wvalid), .M_FBUS_wready(fb_wready),
    .M_FBUS_bresp(fb_bresp), .M_FBUS_bvalid(fb_bvalid), .M_FBUS_bready(fb_bready),
    .M_FBUS_araddr(fb_araddr), .M_FBUS_arlen(fb_arlen), .M_FBUS_arsize(fb_arsize), .M_FBUS_arburst(fb_arburst),
    .M_FBUS_arlock(fb_arlock), .M_FBUS_arcache(fb_arcache), .M_FBUS_arprot(fb_arprot), .M_FBUS_arvalid(fb_arvalid), .M_FBUS_arready(fb_arready),
    .M_FBUS_rdata(fb_rdata), .M_FBUS_rresp(fb_rresp), .M_FBUS_rlast(fb_rlast), .M_FBUS_rvalid(fb_rvalid), .M_FBUS_rready(fb_rready)
  );

  // SoC reset: host-controlled (ctrl[0], 1 at power-up) or DDR not calibrated; synchronised to soc_clk and
  // stretched so the Chipyard reset synchronisers see it
  (* ASYNC_REG = "TRUE" *) reg [2:0] rst_sync = 3'b111;
  reg [7:0] rst_cnt = 8'hff;
  wire rst_req = ctrl[0] | ~ddr_ready;
  always @(posedge soc_clk) begin
    rst_sync <= {rst_sync[1:0], rst_req};
    if (rst_sync[2]) rst_cnt <= 8'hff; else if (rst_cnt != 0) rst_cnt <= rst_cnt - 1'b1;
  end
  wire soc_reset = rst_cnt != 0;
  (* ASYNC_REG = "TRUE" *) reg [1:0] boot_sync = 2'b00;
  always @(posedge soc_clk) boot_sync <= {boot_sync[0], ctrl[1]};

  reg [25:0] beat = 0;
  always @(posedge soc_clk) beat <= beat + 1'b1;

`ifdef NO_SOC
  assign uart0_tx = uart0_rx;   // loopback, so the host can test the UART path
  assign sm_awvalid = 1'b0, sm_wvalid = 1'b0, sm_arvalid = 1'b0, sm_bready = 1'b1, sm_rready = 1'b1;
  assign {sm_awid, sm_arid, sm_awaddr, sm_araddr, sm_awlen, sm_arlen, sm_awsize, sm_arsize, sm_awburst, sm_arburst} = 0;
  assign {sm_awlock, sm_arlock, sm_awcache, sm_arcache, sm_awprot, sm_arprot, sm_awqos, sm_arqos, sm_wdata, sm_wstrb, sm_wlast} = 0;
  // front-bus window: a 64-bit scratch register (lets the host test the path); bursts are accepted / answered
  // beat by beat (the SmartConnect splits the XDMA's 128-bit beats into two 64-bit beats)
  reg [63:0] scratch = 64'h50c0_fb05_dead_beef;
  reg aw_got = 0, w_done = 0, bv = 0, rv = 0;
  reg [7:0] rcnt = 0;
  assign fb_awready = !aw_got && !bv, fb_wready = !w_done && !bv, fb_bvalid = bv, fb_bresp = 2'b00;
  assign fb_arready = !rv, fb_rvalid = rv, fb_rdata = scratch, fb_rresp = 2'b00, fb_rlast = rcnt == 0;
  always @(posedge soc_clk) begin
    if (fb_awvalid && fb_awready) aw_got <= 1;
    if (fb_wvalid && fb_wready) begin
      if (fb_wstrb == 8'hff) scratch <= fb_wdata;
      if (fb_wlast) w_done <= 1;
    end
    if (aw_got && w_done && !bv) begin bv <= 1; aw_got <= 0; w_done <= 0; end
    if (bv && fb_bready) bv <= 0;
    if (fb_arvalid && fb_arready) begin rv <= 1; rcnt <= fb_arlen; end
    else if (rv && fb_rready) begin if (rcnt == 0) rv <= 0; else rcnt <= rcnt - 1'b1; end
  end
`else
  wire [AW-1:0] sm_awaddr_soc, sm_araddr_soc;
  assign sm_awaddr = sm_awaddr_soc - 34'h0_8000_0000;   // SoC 0x8000_0000 + x -> memory offset x
  assign sm_araddr = sm_araddr_soc - 34'h0_8000_0000;
  wire [7:0] fb_bid, fb_rid;
  ChipTop soc (
    .clock_uncore(soc_clk), .reset_io(soc_reset), .custom_boot(boot_sync[1]),
    .uart_0_txd(uart0_tx), .uart_0_rxd(uart0_rx),
    .jtag_TCK(1'b0), .jtag_TMS(1'b1), .jtag_TDI(1'b1), .jtag_TDO(), .jtag_reset(1'b1), .clock_tap(),
    .axi4_mem_0_clock(),
    .axi4_mem_0_bits_aw_ready(sm_awready), .axi4_mem_0_bits_aw_valid(sm_awvalid), .axi4_mem_0_bits_aw_bits_id(sm_awid),
    .axi4_mem_0_bits_aw_bits_addr(sm_awaddr_soc), .axi4_mem_0_bits_aw_bits_len(sm_awlen), .axi4_mem_0_bits_aw_bits_size(sm_awsize),
    .axi4_mem_0_bits_aw_bits_burst(sm_awburst), .axi4_mem_0_bits_aw_bits_lock(sm_awlock), .axi4_mem_0_bits_aw_bits_cache(sm_awcache),
    .axi4_mem_0_bits_aw_bits_prot(sm_awprot), .axi4_mem_0_bits_aw_bits_qos(sm_awqos),
    .axi4_mem_0_bits_w_ready(sm_wready), .axi4_mem_0_bits_w_valid(sm_wvalid), .axi4_mem_0_bits_w_bits_data(sm_wdata),
    .axi4_mem_0_bits_w_bits_strb(sm_wstrb), .axi4_mem_0_bits_w_bits_last(sm_wlast),
    .axi4_mem_0_bits_b_ready(sm_bready), .axi4_mem_0_bits_b_valid(sm_bvalid), .axi4_mem_0_bits_b_bits_id(sm_bid),
    .axi4_mem_0_bits_b_bits_resp(sm_bresp),
    .axi4_mem_0_bits_ar_ready(sm_arready), .axi4_mem_0_bits_ar_valid(sm_arvalid), .axi4_mem_0_bits_ar_bits_id(sm_arid),
    .axi4_mem_0_bits_ar_bits_addr(sm_araddr_soc), .axi4_mem_0_bits_ar_bits_len(sm_arlen), .axi4_mem_0_bits_ar_bits_size(sm_arsize),
    .axi4_mem_0_bits_ar_bits_burst(sm_arburst), .axi4_mem_0_bits_ar_bits_lock(sm_arlock), .axi4_mem_0_bits_ar_bits_cache(sm_arcache),
    .axi4_mem_0_bits_ar_bits_prot(sm_arprot), .axi4_mem_0_bits_ar_bits_qos(sm_arqos),
    .axi4_mem_0_bits_r_ready(sm_rready), .axi4_mem_0_bits_r_valid(sm_rvalid), .axi4_mem_0_bits_r_bits_id(sm_rid),
    .axi4_mem_0_bits_r_bits_data(sm_rdata), .axi4_mem_0_bits_r_bits_resp(sm_rresp), .axi4_mem_0_bits_r_bits_last(sm_rlast),
    .axi4_fbus_0_clock(),
    .axi4_fbus_0_bits_aw_ready(fb_awready), .axi4_fbus_0_bits_aw_valid(fb_awvalid), .axi4_fbus_0_bits_aw_bits_id(8'd0),
    .axi4_fbus_0_bits_aw_bits_addr(fb_awaddr[AW-1:0]), .axi4_fbus_0_bits_aw_bits_len(fb_awlen), .axi4_fbus_0_bits_aw_bits_size(fb_awsize),
    .axi4_fbus_0_bits_aw_bits_burst(fb_awburst), .axi4_fbus_0_bits_aw_bits_lock(fb_awlock), .axi4_fbus_0_bits_aw_bits_cache(fb_awcache),
    .axi4_fbus_0_bits_aw_bits_prot(fb_awprot), .axi4_fbus_0_bits_aw_bits_qos(4'd0),
    .axi4_fbus_0_bits_w_ready(fb_wready), .axi4_fbus_0_bits_w_valid(fb_wvalid), .axi4_fbus_0_bits_w_bits_data(fb_wdata),
    .axi4_fbus_0_bits_w_bits_strb(fb_wstrb), .axi4_fbus_0_bits_w_bits_last(fb_wlast),
    .axi4_fbus_0_bits_b_ready(fb_bready), .axi4_fbus_0_bits_b_valid(fb_bvalid), .axi4_fbus_0_bits_b_bits_id(fb_bid),
    .axi4_fbus_0_bits_b_bits_resp(fb_bresp),
    .axi4_fbus_0_bits_ar_ready(fb_arready), .axi4_fbus_0_bits_ar_valid(fb_arvalid), .axi4_fbus_0_bits_ar_bits_id(8'd0),
    .axi4_fbus_0_bits_ar_bits_addr(fb_araddr[AW-1:0]), .axi4_fbus_0_bits_ar_bits_len(fb_arlen), .axi4_fbus_0_bits_ar_bits_size(fb_arsize),
    .axi4_fbus_0_bits_ar_bits_burst(fb_arburst), .axi4_fbus_0_bits_ar_bits_lock(fb_arlock), .axi4_fbus_0_bits_ar_bits_cache(fb_arcache),
    .axi4_fbus_0_bits_ar_bits_prot(fb_arprot), .axi4_fbus_0_bits_ar_bits_qos(4'd0),
    .axi4_fbus_0_bits_r_ready(fb_rready), .axi4_fbus_0_bits_r_valid(fb_rvalid), .axi4_fbus_0_bits_r_bits_id(fb_rid),
    .axi4_fbus_0_bits_r_bits_data(fb_rdata), .axi4_fbus_0_bits_r_bits_resp(fb_rresp), .axi4_fbus_0_bits_r_bits_last(fb_rlast)
  );
`endif

  // status (GPIO channel 2): [0] memory ready, [1] PCIe link up, [2] SoC in reset, [3] custom_boot, [4] UART TX line,
  // [7:5] address layout (1: DDR4 only, 2: HBM + DDR4; 0: the first builds, front-bus window at 0x1_0000_0000)
  // [10:8] (hbm layout) DDR4 calibrated, HBM stack 0 / stack 1 initialised
`ifndef BIG_MEM
  assign mem_detail = {2'b11, ddr_ready};
`endif
  assign status = {5'b0, mem_detail, LAYOUT, uart0_tx, boot_sync[1], soc_reset, pcie_link_up, ddr_ready};
  assign led = {ctrl[7:4], soc_reset, pcie_link_up, ddr_ready, beat[25]};
endmodule
