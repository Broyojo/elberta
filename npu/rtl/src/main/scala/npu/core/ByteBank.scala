package npu

import chisel3._
import chisel3.util._

/** A 64-byte-wide synchronous-read memory with nibble write enables and one write port.
  *
  * Callers may call `write`/`writeNibbles` from several mutually exclusive `when` branches; they share the
  * single write port (last connection wins if two ever fired in one cycle, so callers must keep them
  * exclusive).  Nibble enables let a KN-layout fill scatter one int4 element per column bank.  One masked
  * write port + one read port maps onto 64-bit-wide SRAM macros with a bit-write mask. */
class ByteBank(depth: Int) {
  private val mem = SyncReadMem(depth, Vec(128, UInt(4.W)))
  private val wen = WireDefault(false.B)
  private val waddr = WireDefault(0.U(16.W))
  private val wdata = WireDefault(VecInit(Seq.fill(128)(0.U(4.W))))
  private val wmask = WireDefault(VecInit(Seq.fill(128)(false.B)))
  when(wen) { mem.write(waddr, wdata, wmask) }
  /** 128 nibbles, nibble 2b = low half of byte b */
  def writeNibbles(addr: UInt, data: Vec[UInt], mask: Seq[Bool]): Unit = {
    wen := true.B
    waddr := addr
    wdata := data
    wmask := VecInit(mask)
  }
  def write(addr: UInt, bytes: Vec[UInt]): Unit =
    writeNibbles(addr, VecInit(bytes.flatMap(b => Seq(b(3, 0), b(7, 4)))), Seq.fill(128)(true.B))
  def read(addr: UInt, en: Bool): Vec[UInt] = {
    val n = mem.read(addr, en)
    VecInit((0 until 64).map(b => Cat(n(2 * b + 1), n(2 * b))))
  }
}
