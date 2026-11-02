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
    mres: Int = 2,            // m-tiles resident in the A buffer (B chunks reused mres times)
    abufBytes: Int = 16384,   // A-buffer bytes per row (K * elemsize must fit; runtime splits K)
    bSlots: Int = 4,          // B/SB prefetch slots (chunks in flight ahead of the MXU)
    vlanes: Int = 16,         // VXU fp32 lanes
    vprogs: Int = 4,          // VXU resident microprograms (1 KB each)
    vengines: Int = 1,        // VXU engines (NPU_VF_ASYNC descriptors run side by side, one engine per row group)
    dmaReadSlots: Int = 16,   // outstanding line reads per read client
    dmaWriteSlots: Int = 8,   // outstanding line writes per write client
    tlbEntries: Int = 16,
    cmdQueue: Int = 8
) {
  require(isPow2(dmaReadSlots) && isPow2(dmaWriteSlots))
  require(isPow2(abufBytes) && abufBytes >= 1024)
  require(isPow2(bSlots) && bSlots >= 2)
  require(isPow2(vprogs))
  require(vengines >= 1 && vengines <= 16)
  def ngroup: Int = nt * fmaLat
}

