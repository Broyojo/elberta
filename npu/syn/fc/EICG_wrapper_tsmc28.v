// Chipyard's clock-gate wrapper mapped onto the TSMC 28HPC+ integrated clock gate (latch + AND, test enable).
module EICG_wrapper(output out, input en, input test_en, input in);
  CKLNQD4BWP30P140 icg (.CP(in), .E(en), .TE(test_en), .Q(out));
endmodule
