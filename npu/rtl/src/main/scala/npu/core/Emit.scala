package npu

import circt.stage.ChiselStage

/** Emit a single engine as SystemVerilog for unit testing / synthesis.
  *   sbt "runMain npu.Emit <vxu|gemm|copy> <outdir> [mt nt fmaLat vlanes [mres [dmaReadSlots [bSlots]]]]"  */
object Emit extends App {
  val which = args(0)
  val out = args(1)
  val ints = args.drop(2).map(_.toInt)
  val p = NpuParams(
    mt = if (ints.length > 0) ints(0) else 2,
    nt = if (ints.length > 1) ints(1) else 4,
    fmaLat = if (ints.length > 2) ints(2) else 4,
    vlanes = if (ints.length > 3) ints(3) else 8,
    mres = if (ints.length > 4) ints(4) else NpuParams().mres,
    dmaReadSlots = if (ints.length > 5) ints(5) else NpuParams().dmaReadSlots,
    bSlots = if (ints.length > 6) ints(6) else NpuParams().bSlots)
  // NPU_EMIT_SYN=1: memories become black boxes listed in mems.conf (costed from SRAM macro data)
  val syn = sys.env.get("NPU_EMIT_SYN").contains("1")
  val firtoolOpts = Array("-disable-all-randomization", "-strip-debug-info", "--lowering-options=disallowLocalVariables") ++
    (if (syn) Array("--repl-seq-mem", s"--repl-seq-mem-file=$out/mems.conf") else Array[String]())
  which match {
    case "vxu" => ChiselStage.emitSystemVerilogFile(new VxuEngine(p), Array("--target-dir", out), firtoolOpts)
    case "gemm" => ChiselStage.emitSystemVerilogFile(new GemmEngine(p), Array("--target-dir", out), firtoolOpts)
    case "copy" => ChiselStage.emitSystemVerilogFile(new CopyEngine, Array("--target-dir", out), firtoolOpts)
  }
}
