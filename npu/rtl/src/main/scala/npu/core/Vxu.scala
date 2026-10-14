package npu

import chisel3._
import chisel3.util._

/** Vector unit (placeholder): reports an error. */
class VxuEngine(np: NpuParams) extends Module {
  val io = IO(new EngineIO(4, 2))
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
