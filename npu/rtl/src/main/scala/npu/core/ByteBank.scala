package npu

import chisel3._
import chisel3.util._

/** A 64-byte-wide synchronous-read memory with per-byte write enables and one write port.
  *
  * Callers may call `write` from several mutually exclusive `when` branches; they share the single write
  * port (last connection wins if two ever fired in one cycle, so callers must keep them exclusive).  One
  * masked write port + one read port maps onto a 64-bit-wide SRAM macro with a bit-write mask, where the
  * earlier 64 byte-lane memories with two write ports could only become flops. */
class ByteBank(depth: Int) {
  private val mem = SyncReadMem(depth, Vec(64, UInt(8.W)))
  private val wen = WireDefault(false.B)
  private val waddr = WireDefault(0.U(16.W))
  private val wdata = WireDefault(VecInit(Seq.fill(64)(0.U(8.W))))
  private val wmask = WireDefault(VecInit(Seq.fill(64)(false.B)))
  when(wen) { mem.write(waddr, wdata, wmask) }
  def write(addr: UInt, data: Vec[UInt], mask: Seq[Bool]): Unit = {
    wen := true.B
    waddr := addr
    wdata := data
    wmask := VecInit(mask)
  }
  def write(addr: UInt, data: Vec[UInt]): Unit = write(addr, data, Seq.fill(64)(true.B))
  def read(addr: UInt, en: Bool): Vec[UInt] = mem.read(addr, en)
}
