package npu

import chisel3._
import chisel3.util._

/** Bit-exact IEEE format helpers mirroring npu/func/npusim.cpp
  * (f16_to_f32, f32_to_bf16, f32_to_f16) plus HardFloat glue. */
object MxuFp {
  val RNE = hardfloat.consts.round_near_even
  val TININESS = hardfloat.consts.tininess_afterRounding

  def f16ToF32(h: UInt): UInt = {
    val s = h(15)
    val e = h(14, 10)
    val m = h(9, 0)
    val lz = PriorityEncoder(Reverse(m)) // leading zeros in the 10-bit field
    val subM = (m << (lz +& 1.U))(9, 0)
    val subE = 112.U(8.W) - lz
    val exp = Mux(e === 0.U, Mux(m === 0.U, 0.U(8.W), subE), Mux(e === 31.U, 255.U(8.W), e +& 112.U))
    val man = Mux(e === 0.U, Mux(m === 0.U, 0.U(23.W), Cat(subM, 0.U(13.W))), Cat(m, 0.U(13.W)))
    Cat(s, exp(7, 0), man)
  }

  def bf16ToF32(h: UInt): UInt = Cat(h(15, 0), 0.U(16.W))

  def f32ToBf16(u: UInt): UInt = {
    val isNaN = u(30, 0) > "h7f800000".U
    val lsb = u(16)
    val r = (u +& "h7fff".U +& lsb)(31, 16)
    Mux(isNaN, u(31, 16) | "h0040".U, r)
  }

  def f32ToF16(u: UInt): UInt = {
    val s = Cat(u(31), 0.U(15.W))
    val a = u(30, 0)
    val e = a(30, 23).zext - 127.S // SInt
    val m = Cat(1.U(1.W), a(22, 0)) // 24 bits
    // subnormal path
    val sh = (-14.S - e + 13.S).asUInt(5, 0) // 14..24 when e < -14
    val rSub = (m >> sh)(10, 0)
    val remMask = ((1.U(25.W) << sh) - 1.U)(23, 0)
    val rem = m & remMask
    val half = (1.U(25.W) << (sh - 1.U))(23, 0)
    val rSubR = rSub + Mux(rem > half || (rem === half && rSub(0)), 1.U, 0.U)
    // normal path
    val rN = m(23, 13)
    val remN = m(12, 0)
    val rNR = rN +& Mux(remN > "h1000".U || (remN === "h1000".U && rN(0)), 1.U, 0.U) // 12 bits
    val ee = (e + 15.S).asUInt(5, 0)
    val ovf = rNR(11)
    val rFin = Mux(ovf, rNR >> 1, rNR)(9, 0)
    val eFin = ee + ovf
    val normal = Mux(eFin >= 31.U, s | "h7c00".U, s | Cat(eFin(4, 0), rFin))
    val sub = s | rSubR
    Mux(a > "h7f800000".U, s | "h7e00".U,
      Mux(a >= "h477ff000".U, s | "h7c00".U,
        Mux(a < "h33000001".U, s,
          Mux(e < -14.S, sub, normal))))
  }

  /** element bits of dtype `dt` (F32/BF16/F16) -> f32 bits */
  def toF32(raw: UInt, dt: UInt): UInt =
    Mux(dt === Isa.NPU_DT_F32.U, raw(31, 0), Mux(dt === Isa.NPU_DT_BF16.U, bf16ToF32(raw(15, 0)), f16ToF32(raw(15, 0))))

  def rec(f32: UInt): UInt = hardfloat.recFNFromFN(8, 24, f32)
  def unrec(r: UInt): UInt = hardfloat.fNFromRecFN(8, 24, r)
  def recOne: UInt = rec("h3f800000".U(32.W))
  def recNegZero: UInt = rec("h80000000".U(32.W))

  /** a * b + c (fused, RNE) on recoded fp32 */
  def fma(a: UInt, b: UInt, c: UInt): UInt = {
    val u = Module(new hardfloat.MulAddRecFN(8, 24))
    u.io.op := 0.U
    u.io.a := a
    u.io.b := b
    u.io.c := c
    u.io.roundingMode := RNE
    u.io.detectTininess := TININESS
    u.io.out
  }
  /** fma(a, b, c) with `regs` pipeline registers placed at HardFloat's internal boundaries
    * (preMul | multiply-add | postMul | round; the same composition as MulAddRecFN, so bit-identical),
    * so that single-pass synthesis closes timing without register retiming.  One register cuts after
    * the multiply, two also after preMul, three also after postMul; further ones trail the result.
    * Each stage loads only when its operation is valid (`en` travels with the data), which lets
    * synthesis clock-gate the pipeline while the engine idles. */
  def fmaP(a: UInt, b: UInt, c: UInt, regs: Int, en: Bool = true.B): UInt = {
    require(regs >= 1)
    var e = en
    def stage[T <: Data](xs: Seq[T]): Seq[T] = { val r = xs.map(x => RegEnable(x, e)); e = RegNext(e, false.B); r }
    val pre = Module(new hardfloat.MulAddRecFNToRaw_preMul(8, 24))
    pre.io.op := 0.U
    pre.io.a := a
    pre.io.b := b
    pre.io.c := c
    val Seq(mA, mB, mC) = if (regs >= 2) stage(Seq(pre.io.mulAddA, pre.io.mulAddB, pre.io.mulAddC))
                          else Seq(pre.io.mulAddA, pre.io.mulAddB, pre.io.mulAddC)
    val tp0 = if (regs >= 2) RegEnable(pre.io.toPostMul, en) else pre.io.toPostMul
    val tp = RegEnable(tp0, e)
    val prod = RegEnable((mA * mB) +& mC, e)
    e = RegNext(e, false.B)
    val post = Module(new hardfloat.MulAddRecFNToRaw_postMul(8, 24))
    post.io.fromPreMul := tp
    post.io.mulAddResult := prod
    post.io.roundingMode := RNE
    val rnd = Module(new hardfloat.RoundRawFNToRecFN(8, 24, 0))
    if (regs >= 3) {
      val inv = RegEnable(post.io.invalidExc, e)
      val raw = RegEnable(post.io.rawOut, e)
      e = RegNext(e, false.B)
      rnd.io.invalidExc := inv
      rnd.io.in := raw
    } else {
      rnd.io.invalidExc := post.io.invalidExc
      rnd.io.in := post.io.rawOut
    }
    rnd.io.infiniteExc := false.B
    rnd.io.roundingMode := RNE
    rnd.io.detectTininess := TININESS
    var out = rnd.io.out
    for (_ <- 0 until regs - 1 - (if (regs >= 2) 1 else 0) - (if (regs >= 3) 1 else 0)) out = stage(Seq(out)).head
    out
  }
  def addP(a: UInt, b: UInt, regs: Int, en: Bool = true.B): UInt = fmaP(recOne, a, b, regs, en)
  def mul(a: UInt, b: UInt): UInt = {
    val u = Module(new hardfloat.MulRecFN(8, 24))
    u.io.a := a
    u.io.b := b
    u.io.roundingMode := RNE
    u.io.detectTininess := TININESS
    u.io.out
  }
  def add(a: UInt, b: UInt): UInt = fma(recOne, a, b)
  def intToRec(x: SInt, w: Int): UInt = {
    val u = Module(new hardfloat.INToRecFN(w, 8, 24))
    u.io.signedIn := true.B
    u.io.in := x.asUInt
    u.io.roundingMode := RNE
    u.io.detectTininess := TININESS
    u.io.out
  }
}
