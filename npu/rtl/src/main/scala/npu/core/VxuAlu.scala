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
/** EXP2 pipeline state (see exp2_hw in npu/func/vxu_ops.h for the exact integer specification). */
class Exp2S extends Bundle {
  val nan = Bool()
  val inf = Bool()
  val zero = Bool()
  val n = SInt(10.W)    // floor(a)
  val f = UInt(30.W)    // fraction of a, Q30
  val t = UInt(24.W)    // 2^(i/64) * 2^23
  val uq = UInt(25.W)   // u (Q30), then c = 2^frac/T - 1 (Q30)
}

object Exp2 {
  val tab: Seq[Long] = Seq(8388608L, 8479954L, 8572295L, 8665641L, 8760003L, 8855394L, 8951823L, 9049301L, 9147842L,
    9247455L, 9348154L, 9449948L, 9552851L, 9656875L, 9762032L, 9868333L, 9975792L, 10084422L, 10194234L, 10305242L,
    10417458L, 10530897L, 10645571L, 10761494L, 10878679L, 10997140L, 11116891L, 11237946L, 11360319L, 11484025L,
    11609078L, 11735492L, 11863283L, 11992466L, 12123055L, 12255067L, 12388516L, 12523418L, 12659789L, 12797645L,
    12937002L, 13077877L, 13220286L, 13364245L, 13509772L, 13656884L, 13805598L, 13955931L, 14107901L, 14261526L,
    14416824L, 14573813L, 14732511L, 14892937L, 15055111L, 15219050L, 15384775L, 15552304L, 15721658L, 15892855L,
    16065917L, 16240863L, 16417715L, 16596492L)
  val ln2Q30 = 744261118L
}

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
  val isE2 = opc === Isa.NPU_U_EXP2.U
  val e2v3 = RegEnable(isE2, en2)
  val e2v4 = RegEnable(e2v3, en3)
  val e2v5 = RegEnable(e2v4, en4)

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
    // EXP2 (exp2_hw of npu/func/vxu_ops.h, bit-exact): S2 fixed-point split, S3 table + u, S4 polynomial,
    // S5 scale + pack
    val e2s2 = exp2Split(a)
    val e2s3 = RegEnable(e2s2, en2 && isE2)
    val e2s4 = RegEnable(exp2Table(e2s3), en3 && e2v3)
    val e2s5 = RegEnable(exp2Poly(e2s4), en4 && e2v4)
    val e2Res = exp2Pack(e2s5)
    io.out(i) := RegEnable(Mux(e2v5, e2Res, Mux(fma5, fmaRes, simple5)), en5)
  }
}
