// Synthesis view of rocket-chip's plusarg_reader: the default value (simulation plusargs do not exist in silicon).
module plusarg_reader #(parameter FORMAT = "borked=%d", parameter WIDTH = 1, parameter [WIDTH-1:0] DEFAULT = 0) (
  output [WIDTH-1:0] out);
  assign out = DEFAULT;
endmodule
