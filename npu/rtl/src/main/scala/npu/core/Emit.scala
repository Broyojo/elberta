package npu

import circt.stage.ChiselStage

/** Emit a single engine as SystemVerilog for unit testing / synthesis.
  *   sbt "runMain npu.Emit <vxu|gemm|copy> <outdir> [mt nt fmaLat vlanes]"  */
object Emit extends App {
  val which = args(0)
  val out = args(1)
  val ints = args.drop(2).map(_.toInt)
  val p = NpuParams(
    mt = if (ints.length > 0) ints(0) else 2,
    nt = if (ints.length > 1) ints(1) else 4,
    fmaLat = if (ints.length > 2) ints(2) else 4,
    vlanes = if (ints.length > 3) ints(3) else 8)
  val firtoolOpts = Array("-disable-all-randomization", "-strip-debug-info", "--lowering-options=disallowLocalVariables,disallowPackedArrays")
  which match {
    case "vxu" => ChiselStage.emitSystemVerilogFile(new VxuEngine(p), Array("--target-dir", out), firtoolOpts)
    case "gemm" => ChiselStage.emitSystemVerilogFile(new GemmEngine(p), Array("--target-dir", out), firtoolOpts)
    case "copy" => ChiselStage.emitSystemVerilogFile(new CopyEngine, Array("--target-dir", out), firtoolOpts)
  }
}
