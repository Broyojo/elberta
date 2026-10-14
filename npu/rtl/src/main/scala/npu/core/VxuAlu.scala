package npu

import chisel3._
import chisel3.util._
import hardfloat._

class VxuAluIn(VL: Int) extends Bundle {
  val opc = UInt(8.W)
  val dt2 = UInt(4.W)
  val a = Vec(VL, UInt(32.W))
  val b = Vec(VL, UInt(32.W))
  val c = Vec(VL, UInt(32.W))
}

/** VL-lane elementwise ALU.  `io.in` is driven from the S2 pipeline register,
  * `io.out` is the S6 register (fixed latency of 4 cycles for every op).
  *   S2: recode + MulAdd pre-multiply (alignment); simple (non-FMA) ops
  *   S3: significand multiply-add
  *   S4: MulAdd post-multiply (normalisation)
  *   S5: rounding, IEEE repack, canonical NaN -> S6 register
  * ADD/SUB/MUL/FMA/FNMA all use the fused unit (a*1+b, a*1-b, a*b+(-0), a*b+c, c-a*b),
  * so every result is rounded exactly once (RNE, IEEE subnormals). */
class VxuAlu(VL: Int) extends Module {
  val io = IO(new Bundle {
    val in = Input(Valid(new VxuAluIn(VL)))
    val out = Output(Vec(VL, UInt(32.W)))
  })
  import VxuFp._
  val opc = io.in.bits.opc
  val en2 = io.in.valid
  val isAdd = opc === Isa.NPU_U_ADD.U || opc === Isa.NPU_U_SUB.U
  val isFma = isFmaOp(opc)
  val en3 = RegNext(en2, false.B)
  val en4 = RegNext(en3, false.B)
  val en5 = RegNext(en4, false.B)
  val fma3 = RegEnable(isFma, en2)
  val fma4 = RegEnable(fma3, en3)
  val fma5 = RegEnable(fma4, en4)
  val fop = Mux(opc === Isa.NPU_U_SUB.U, 1.U(2.W), Mux(opc === Isa.NPU_U_FNMA.U, 2.U(2.W), 0.U(2.W)))

  for (i <- 0 until VL) {
    val a = io.in.bits.a(i)
    val b = io.in.bits.b(i)
    val c = io.in.bits.c(i)
    val x = a
    val y = Mux(isAdd, ONE.U(32.W), b)
    val z = Mux(opc === Isa.NPU_U_MUL.U, NEGZERO.U(32.W), Mux(isAdd, b, c))
    val pre = Module(new MulAddRecFNToRaw_preMul(8, 24))
    pre.io.op := fop
    pre.io.a := recFNFromFN(8, 24, x)
    pre.io.b := recFNFromFN(8, 24, y)
    pre.io.c := recFNFromFN(8, 24, z)
    val simple3 = RegEnable(simpleOp(opc, a, b, c, io.in.bits.dt2), en2)
    // S3
    val mA = RegEnable(pre.io.mulAddA, en2)
    val mB = RegEnable(pre.io.mulAddB, en2)
    val mC = RegEnable(pre.io.mulAddC, en2)
    val tp3 = RegEnable(pre.io.toPostMul, en2)
    val prod4 = RegEnable((mA * mB) +& mC, en3)
    val tp4 = RegEnable(tp3, en3)
    val simple4 = RegEnable(simple3, en3)
    // S4
    val post = Module(new MulAddRecFNToRaw_postMul(8, 24))
    post.io.fromPreMul := tp4
    post.io.mulAddResult := prod4
    post.io.roundingMode := consts.round_near_even
    val raw5 = RegEnable(post.io.rawOut, en4)
    val inv5 = RegEnable(post.io.invalidExc, en4)
    val simple5 = RegEnable(simple4, en4)
    // S5
    val rnd = Module(new RoundRawFNToRecFN(8, 24, 0))
    rnd.io.invalidExc := inv5
    rnd.io.infiniteExc := false.B
    rnd.io.in := raw5
    rnd.io.roundingMode := consts.round_near_even
    rnd.io.detectTininess := consts.tininess_afterRounding
    val fmaRes = canon(fNFromRecFN(8, 24, rnd.io.out))
    io.out(i) := RegEnable(Mux(fma5, fmaRes, simple5), en5)
  }
}
