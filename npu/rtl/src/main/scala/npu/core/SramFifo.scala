package npu

import chisel3._
import chisel3.util._

/** FIFO in a synchronous-read memory whose read address is a register: the memory is read ahead, in
  * order, into a 3-entry flop skid queue, and `deq` comes from the skid.  Unlike a Chisel
  * `Queue(useSyncReadMem = true)`, whose read address depends on `deq.ready` in the same cycle, nothing
  * the consumer decides reaches the memory's address pins.  An entry is visible at `deq` two cycles
  * after it was enqueued (one more than the Chisel queue).  `count` counts every entry held;
  * `primed` says the skid can deliver min(count, ...) entries on consecutive cycles from now on
  * (it holds at least two, or all of them). */
class SramFifo[T <: Data](gen: T, depth: Int) extends Module {
  require(isPow2(depth))
  val io = IO(new Bundle {
    val enq = Flipped(Decoupled(gen))
    val deq = Decoupled(gen)
    val count = Output(UInt(log2Ceil(depth + 4).W))
    val primed = Output(Bool())
  })
  val mem = SyncReadMem(depth, gen)
  val wp = RegInit(0.U(log2Ceil(depth).W))
  val rp = RegInit(0.U(log2Ceil(depth).W))
  val inMem = RegInit(0.U(log2Ceil(depth + 1).W))
  val rdPend = RegInit(false.B)
  val skid = Module(new Queue(gen, 3))
  val doRd = inMem =/= 0.U && skid.io.count +& rdPend.asUInt < 3.U
  val data = mem.read(rp, doRd)
  io.enq.ready := inMem =/= depth.U
  when(io.enq.fire) {
    mem.write(wp, io.enq.bits)
    wp := wp + 1.U
  }
  when(doRd) { rp := rp + 1.U }
  inMem := inMem + io.enq.fire.asUInt - doRd.asUInt
  rdPend := doRd
  skid.io.enq.valid := rdPend
  skid.io.enq.bits := data
  io.deq <> skid.io.deq
  io.count := inMem +& skid.io.count +& rdPend.asUInt
  io.primed := skid.io.count >= 2.U || (inMem === 0.U && !rdPend)
}
