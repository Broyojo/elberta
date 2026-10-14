package npu

import chisel3._
import chisel3.util._

/** A 64-byte-wide synchronous-read memory with per-byte write enables, built
  * from 64 byte-lane memories (firtool drops element masks on multi-port
  * Vec memories, so masking is made explicit per lane). */
class ByteBank(depth: Int) {
  private val lanes = Seq.fill(64)(SyncReadMem(depth, UInt(8.W)))
  def write(addr: UInt, data: Vec[UInt], mask: Seq[Bool]): Unit =
    for (i <- 0 until 64) { when(mask(i)) { lanes(i).write(addr, data(i)) } }
  def write(addr: UInt, data: Vec[UInt]): Unit = write(addr, data, Seq.fill(64)(true.B))
  def read(addr: UInt, en: Bool): Vec[UInt] = VecInit(lanes.map(_.read(addr, en)))
}
