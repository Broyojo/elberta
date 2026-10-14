package npu

import chisel3.util.isPow2

/** Micro-architecture parameters of the NPU.
  *
  *  MXU: each cycle one (mt x nt) sub-tile of outputs consumes one 32-element
  *  K block (int modes) or one K element (FP mode).  `fmaLat` independent
  *  sub-tiles are interleaved so each fp32 accumulator is updated every
  *  `fmaLat` cycles (the FMA is pipelined that deep).  An n-group is therefore
  *  nt * fmaLat output columns.
  */
case class NpuParams(
    mt: Int = 4,              // MXU token rows
    nt: Int = 8,              // MXU output columns per cycle
    fmaLat: Int = 4,          // accumulator interleave = FMA pipeline depth
    kmax: Int = 8192,         // max K held in the A buffer (runtime splits larger K)
    kchunk: Int = 256,        // B streaming chunk along K (elements)
    vlanes: Int = 16,         // VXU fp32 lanes
    dmaReadSlots: Int = 16,   // outstanding line reads per read client
    dmaWriteSlots: Int = 8,   // outstanding line writes per write client
    tlbEntries: Int = 16,
    cmdQueue: Int = 8
) {
  require(isPow2(dmaReadSlots) && isPow2(dmaWriteSlots))
  require(kchunk % 64 == 0 && kmax % kchunk == 0)
  def ngroup: Int = nt * fmaLat
}

