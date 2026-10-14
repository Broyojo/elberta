package npu

import chisel3._
import chisel3.util._

/** GEMM engine (placeholder until the MXU lands): reports an error. */
class GemmEngine(np: NpuParams) extends Module {
  val io = IO(new EngineIO(5, 1))
  EngineIO.idle(io)
  io.macs := 0.U
  io.vecElems := 0.U
  val pend = RegInit(false.B)
  io.cmd.ready := !pend
  when(io.cmd.fire) { pend := true.B }
  io.done := pend
  io.error := true.B
  when(pend) { pend := false.B }
}
