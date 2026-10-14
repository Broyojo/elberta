package npu

import chisel3._
import chisel3.util._
import org.chipsalliance.cde.config.{Config, Field, Parameters}
import freechips.rocketchip.tile.{BuildRoCC, OpcodeSet}
import freechips.rocketchip.diplomacy.LazyModule

case object NpuKey extends Field[Option[NpuParams]](None)

/** Attach an NPU as the custom-0 RoCC accelerator of every Rocket tile that
  * receives it (use WithMultiRoCC to restrict to hart 0). */
class WithNpu(params: NpuParams = NpuParams()) extends Config((site, here, up) => {
  case NpuKey => Some(params)
  case BuildRoCC => up(BuildRoCC) ++ Seq((p: Parameters) => {
    val npu = LazyModule(new NpuRoCC(OpcodeSet.custom0)(p))
    npu
  })
})
