package npu

import chisel3._
import chisel3.util._

/** A fully resolved descriptor (indirect slots already replaced). */
class EngineCmd extends Bundle {
  val s = Vec(32, UInt(32.W))
  def addr(i: Int): UInt = Cat(s(i + 1), s(i))
}

/** Engine-side view of the shared DMA ports (engines run one at a time). */
class EngineIO(val nRd: Int, val nWr: Int) extends Bundle {
  val cmd = Flipped(Decoupled(new EngineCmd))
  val done = Output(Bool())   // one-cycle pulse; frontend then waits for write acks
  val error = Output(Bool())  // sticky until next cmd
  val rd = Vec(nRd, new DmaReadPort)
  val wr = Vec(nWr, new DmaWritePort)
  val macs = Output(UInt(64.W))
  val vecElems = Output(UInt(64.W))
}

object EngineIO {
  def idle(e: EngineIO): Unit = {
    e.rd.foreach { r => r.req.valid := false.B; r.req.bits := DontCare; r.resp.ready := false.B }
    e.wr.foreach { w => w.req.valid := false.B; w.req.bits := DontCare; w.data.valid := false.B; w.data.bits := DontCare }
  }
}

/** COPY2D and GATHER: DMA-to-DMA forwarding (the DMA realigns both sides). */
class CopyEngine extends Module {
  val io = IO(new EngineIO(2, 1))
  EngineIO.idle(io)
  io.macs := 0.U
  io.vecElems := 0.U
  val cmd = Reg(new EngineCmd)
  val sIdle :: sRun :: sDrain :: Nil = Enum(3)
  val state = RegInit(sIdle)
  val isGather = NPU_D.opcode(cmd.s(0)) === Isa.NPU_OP_GATHER.U
  val rows = cmd.s(2)
  val rowBytes = cmd.s(3)
  val idxI64 = cmd.s(4) === Isa.NPU_DT_I64.U
  val reqRow = RegInit(0.U(32.W))  // rows whose read+write requests were issued
  val doneRow = RegInit(0.U(32.W)) // rows fully forwarded
  val err = RegInit(false.B)
  io.error := err
  io.done := false.B
  io.cmd.ready := state === sIdle
  when(io.cmd.fire) {
    cmd := io.cmd.bits
    reqRow := 0.U
    doneRow := 0.U
    err := false.B
    state := Mux(io.cmd.bits.s(2) === 0.U || io.cmd.bits.s(3) === 0.U, sDrain, sRun)
  }

  // index stream (GATHER): one request for the whole index array on rd(1)
  val idxReqSent = RegInit(false.B)
  io.rd(1).req.valid := state === sRun && isGather && !idxReqSent
  io.rd(1).req.bits.addr := cmd.addr(8)
  io.rd(1).req.bits.bytes := rows << Mux(idxI64, 3.U, 2.U)
  when(io.rd(1).req.fire) { idxReqSent := true.B }
  // unpack indices from 64B beats
  val idxBeat = Reg(UInt(512.W))
  val idxHave = RegInit(0.U(5.W)) // remaining indices in idxBeat
  val idxPos = RegInit(0.U(5.W))
  val perBeat = Mux(idxI64, 8.U, 16.U)
  io.rd(1).resp.ready := idxHave === 0.U
  when(io.rd(1).resp.fire) {
    idxBeat := io.rd(1).resp.bits.data
    idxHave := perBeat
    idxPos := 0.U
  }
  // every GATHER starts from its own index array: indices left in the last beat of the previous GATHER
  // (row counts that are not a multiple of the beat) must not be reused, and the new beat must be accepted
  when(io.cmd.fire) {
    idxReqSent := false.B
    idxHave := 0.U
    idxPos := 0.U
  }
  val idx64 = (idxBeat >> (idxPos << 6))(63, 0)
  val idx32 = (idxBeat >> (idxPos << 5))(31, 0)
  val curIdx = Mux(idxI64, idx64, Cat(Fill(32, idx32(31)), idx32))
  val haveIdx = !isGather || idxHave =/= 0.U

  // issue read + write request for row reqRow
  val srcRow = Mux(isGather, curIdx, reqRow)
  val srcAddr = cmd.addr(6) + srcRow * cmd.s(14)
  val dstAddr = cmd.addr(10) + reqRow * cmd.s(16)
  val canIssue = state === sRun && reqRow < rows && haveIdx && io.rd(0).req.ready && io.wr(0).req.ready
  io.rd(0).req.valid := canIssue
  io.wr(0).req.valid := canIssue
  io.rd(0).req.bits.addr := srcAddr
  io.rd(0).req.bits.bytes := rowBytes
  io.wr(0).req.bits.addr := dstAddr
  io.wr(0).req.bits.bytes := rowBytes
  when(canIssue) {
    reqRow := reqRow + 1.U
    when(isGather) {
      idxHave := idxHave - 1.U
      idxPos := idxPos + 1.U
    }
  }
  // forward data
  io.wr(0).data.valid := io.rd(0).resp.valid
  io.wr(0).data.bits := io.rd(0).resp.bits
  io.rd(0).resp.ready := io.wr(0).data.ready
  when(io.rd(0).resp.fire && io.rd(0).resp.bits.last) { doneRow := doneRow + 1.U }
  when(state === sRun && doneRow === rows && reqRow === rows) { state := sDrain }
  when(state === sDrain) {
    io.done := true.B
    state := sIdle
  }
}

object NPU_D {
  def opcode(s0: UInt): UInt = s0(7, 0)
  def flags(s0: UInt): UInt = s0(15, 8)
  def x(s0: UInt): UInt = s0(31, 16)
}
