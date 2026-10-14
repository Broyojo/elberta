package npu

import chisel3._
import chisel3.util._

/** Byte-stream DMA.  Clients see virtual-address byte streams packed into
  * 64-byte beats (beat i holds stream bytes [64i, 64i+64)), regardless of the
  * alignment of the address in memory.  The engine splits streams into
  * cache-line TileLink transactions, translates with the NPU TLB (backed by
  * the hart's page-table walker), keeps reads in order per client and
  * re-aligns data in both directions.
  */
object Dma {
  val lineBytes = 64
  val lineBits = 512
}

class DmaReadReq extends Bundle {
  val addr = UInt(64.W)
  val bytes = UInt(32.W) // > 0
}
class DmaBeat extends Bundle {
  val data = UInt(Dma.lineBits.W)
  val bytes = UInt(7.W) // valid bytes (1..64)
  val last = Bool()     // last beat of the request
}
class DmaReadPort extends Bundle {
  val req = Decoupled(new DmaReadReq)
  val resp = Flipped(Decoupled(new DmaBeat))
}
class DmaWriteReq extends Bundle {
  val addr = UInt(64.W)
  val bytes = UInt(32.W)
}
class DmaWritePort extends Bundle {
  val req = Decoupled(new DmaWriteReq)
  val data = Decoupled(new DmaBeat) // stream-packed; `bytes`/`last` informational
  val done = Input(Bool())          // every write accepted on this port is performed (visible to later reads)
}

