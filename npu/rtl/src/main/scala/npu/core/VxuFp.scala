package npu

import chisel3._
import chisel3.util._

/** Bit-exact IEEE-754 binary32 helpers for the VXU.  Every function mirrors
  * the corresponding C in npu/func/vxu_ops.h / npusim.cpp (the golden model).
  * All values are raw IEEE bit patterns (UInt(32.W)). */
object VxuFp {
  val QNAN: BigInt = BigInt(0x7fc00000L)
  val ONE: BigInt = BigInt(0x3f800000L)
  val NEGZERO: BigInt = BigInt(0x80000000L)
  val PINF: BigInt = BigInt(0x7f800000L)
  val NINF: BigInt = BigInt(0xff800000L)
  def qnan: UInt = QNAN.U(32.W)

  def isNaN(x: UInt): Bool = x(30, 23).andR && x(22, 0).orR
  def isInf(x: UInt): Bool = x(30, 23).andR && !x(22, 0).orR
  def isZero(x: UInt): Bool = !x(30, 0).orR
  def canon(x: UInt): UInt = Mux(isNaN(x), qnan, x)

  /** a < b, both assumed non-NaN (+0 == -0). */
  def ltNN(a: UInt, b: UInt): Bool = {
    val sa = a(31)
    val sb = b(31)
    val ma = a(30, 0)
    val mb = b(30, 0)
    val bothZero = !(ma.orR || mb.orR)
    !bothZero && Mux(sa =/= sb, sa, Mux(sa, ma > mb, ma < mb))
  }
  def lt(a: UInt, b: UInt): Bool = !isNaN(a) && !isNaN(b) && ltNN(a, b)
  def gt(a: UInt, b: UInt): Bool = lt(b, a)
  def eq(a: UInt, b: UInt): Bool = !isNaN(a) && !isNaN(b) && (a === b || (isZero(a) && isZero(b)))
  /** fmax_nan / fmin_nan: NaN if either is NaN, else (a > b ? a : b) / (a < b ? a : b). */
  def fmax(a: UInt, b: UInt): UInt = Mux(isNaN(a) || isNaN(b), qnan, Mux(ltNN(b, a), a, b))
  def fmin(a: UInt, b: UInt): UInt = Mux(isNaN(a) || isNaN(b), qnan, Mux(ltNN(a, b), a, b))
  /** arg_better(mx, l, r): l kept on ties, NaN counts as the extreme value. */
  def argBetter(mx: Bool, l: UInt, r: UInt): Bool =
    isNaN(l) || (!isNaN(r) && Mux(mx, !ltNN(l, r), !ltNN(r, l)))

  /** Unsigned integer magnitude (with sign) -> binary32, round to nearest even. */
  def uintToF32(mag: UInt, neg: Bool): UInt = {
    val w = math.max(mag.getWidth, 26)
    val m = mag.pad(w)
    val lz = PriorityEncoder(Reverse(m))
    val norm = (m << lz)(w - 1, 0)
    val exp = ((w - 1 + 127).U(9.W) - lz)(7, 0)
    val mant = norm(w - 2, w - 24)
    val guard = norm(w - 25)
    val sticky = norm(w - 26, 0).orR
    val up = guard && (sticky || mant(0))
    val res = (Cat(exp, mant) +& up.asUInt)(30, 0)
    Mux(m === 0.U, 0.U(32.W), Cat(neg, res))
  }
  /** Two's complement integer of width x.getWidth -> binary32 (RNE). */
  def sintToF32(x: UInt): UInt = {
    val w = x.getWidth
    val neg = x(w - 1)
    val mag = Mux(neg, (0.U(w.W) - x)(w - 1, 0), x)
    uintToF32(mag, neg)
  }

  /** Truncate toward zero, saturate to [lo, hi], NaN -> 0 (npusim.cpp sat_cast).
    * maxShift: largest unbiased exponent that is converted exactly (beyond -> saturate).
    * Returns the two's complement result in outW bits. */
  def f32ToIntSat(x: UInt, maxShift: Int, lo: BigInt, hi: BigInt, outW: Int): UInt = {
    val e = x(30, 23)
    val neg = x(31)
    val sig = Cat(1.U(1.W), x(22, 0))
    val sh = e -& 127.U // valid when e >= 127
    val small = e < 127.U
    val big = !small && sh > maxShift.U
    val shl = (sig << sh(log2Ceil(maxShift + 1) - 1, 0))(maxShift + 23, 0)
    val mag = (shl >> 23)(maxShift, 0) // < 2^(maxShift+1)
    val W = math.max(maxShift + 3, outW + 2)
    val v = Mux(neg, -(mag.pad(W).asSInt), mag.pad(W).asSInt)
    val loS = lo.S(W.W)
    val hiS = hi.S(W.W)
    val cl = Mux(v < loS, loS, Mux(v > hiS, hiS, v))
    val r = Mux(isNaN(x) || small, 0.S(W.W), Mux(big, Mux(neg, loS, hiS), cl))
    r.asUInt(outW - 1, 0)
  }

  def bf16ToF32(h: UInt): UInt = Cat(h(15, 0), 0.U(16.W))
  def f32ToBf16(u: UInt): UInt = {
    val nan = u(30, 0) > PINF.U(31.W)
    val r = (u +& 0x7fff.U +& u(16))(31, 16)
    Mux(nan, u(31, 16) | 0x40.U, r)
  }
  def f16ToF32(h: UInt): UInt = {
    val s = h(15)
    val e = h(14, 10)
    val m = h(9, 0)
    val lz = PriorityEncoder(Reverse(m)) // leading zeros of the 10-bit mantissa
    val sh = lz +& 1.U
    val subM = (m << sh)(9, 0)
    val subE = 113.U(8.W) - sh
    Mux(e === 0.U,
      Mux(m === 0.U, Cat(s, 0.U(31.W)), Cat(s, subE, subM, 0.U(13.W))),
      Mux(e === 31.U, Cat(s, 0xff.U(8.W), m, 0.U(13.W)), Cat(s, (e +& 112.U)(7, 0), m, 0.U(13.W))))
  }
  def f32ToF16(u: UInt): UInt = {
    val s = Cat(u(31), 0.U(15.W))
    val a = u(30, 0)
    val e = a(30, 23) // biased
    val m = Cat(1.U(1.W), a(22, 0)) // 24 bits
    // subnormal result: e in [102, 112] (unbiased -25..-15); sh = -1 - (e-127) = 126 - e  (14..24)
    val sh = (126.U(8.W) - e)(4, 0)
    val rS = (m >> sh)(10, 0)
    val remMask = ((1.U(25.W) << sh) - 1.U)(23, 0)
    val remS = m & remMask
    val halfS = (1.U(24.W) << (sh - 1.U))(23, 0)
    val upS = remS > halfS || (remS === halfS && rS(0))
    val subRes = s | (rS +& upS)
    // normal result
    val rN = m(23, 13) // 11 bits incl. hidden
    val remN = m(12, 0)
    val upN = remN > 0x1000.U || (remN === 0x1000.U && rN(0))
    val rN2 = rN +& upN // 12 bits
    val ee = (e.zext - 112.S)(8, 0).asSInt // e - 127 + 15
    val carry = rN2(11)
    val ee2 = ee + carry.asUInt.zext
    val mant = Mux(carry, rN2(10, 1), rN2(9, 0))
    val normRes = Mux(ee2 >= 31.S, s | 0x7c00.U, s | Cat(ee2(4, 0), mant))
    Mux(a > PINF.U(31.W), s | 0x7e00.U,
      Mux(a >= 0x477ff000L.U, s | 0x7c00.U,
        Mux(a < 0x33000001L.U, s,
          Mux(e < 113.U, subRes, normRes))))
  }

  /** floor (mode 0), trunc (mode 1), nearbyint-RNE (mode 2). */
  def roundInt(x: UInt, mode: Int): UInt = {
    val e = x(30, 23)
    val s = x(31)
    val m = x(22, 0)
    val signZero = Cat(s, 0.U(31.W))
    val small: UInt = mode match {
      case 0 => Mux(s && !isZero(x), BigInt(0xbf800000L).U(32.W), signZero)
      case 1 => signZero
      case _ => Mux(e === 126.U && m =/= 0.U, Cat(s, ONE.U(31.W)), signZero)
    }
    val fb = (150.U(8.W) - e)(4, 0) // 1..23 when 127 <= e < 150
    val mask = ((1.U(32.W) << fb) - 1.U)(31, 0)
    val frac = x & mask
    val tr = x & ~mask
    val inc: Bool = mode match {
      case 0 => s && frac =/= 0.U
      case 1 => false.B
      case _ =>
        val half = (1.U(32.W) << (fb - 1.U))(31, 0)
        frac > half || (frac === half && (x >> fb)(0))
    }
    val mid = tr + Mux(inc, (1.U(32.W) << fb)(31, 0), 0.U)
    Mux(isNaN(x), qnan, Mux(e >= 150.U, x, Mux(e < 127.U, small, mid)))
  }

  /** ldexp_ftz(a, b): a * 2^trunc(clamp(b,-400,400)), FTZ, overflow -> inf. */
  def ldexp(a: UInt, b: UInt): UInt = {
    val n = f32ToIntSat(b, 9, -400, 400, 11).asSInt // |b| < 1024 exact, else saturated
    val ea = a(30, 23)
    val ma = a(22, 0)
    val lz = PriorityEncoder(Reverse(ma))
    val subMant = (ma << (lz +& 1.U))(22, 0)
    val e0 = Mux(ea === 0.U, -127.S(12.W) - lz.zext, ea.zext - 127.S)
    val mant = Mux(ea === 0.U, subMant, ma)
    val E = e0 +& n
    val res = Mux(E < -126.S, Cat(a(31), 0.U(31.W)),
      Mux(E > 127.S, Cat(a(31), PINF.U(31.W)), Cat(a(31), (E + 127.S)(7, 0), mant)))
    Mux(isNaN(a) || isNaN(b), qnan, Mux(isInf(a) || isZero(a), a, res))
  }

  def getexp(a: UInt): UInt = {
    val e = a(30, 23)
    val v = e.zext - 127.S // -127..128
    val neg = v < 0.S
    val mag = Mux(neg, (-v).asUInt, v.asUInt)(7, 0)
    Mux(e === 0.U, BigInt(0xc2fe0000L).U(32.W), Mux(e === 255.U, BigInt(0x43000000L).U(32.W), uintToF32(mag, neg)))
  }
  def getmant(a: UInt): UInt = Cat(0x7f.U(9.W), a(22, 0))

  // seed tables (identical double arithmetic to vxu_ops.h; llround == floor(x+0.5) for x > 0)
  val rcpTab: Seq[Int] = (0 until 128).map(i => math.round(512.0 / (1.0 + (i + 0.5) / 128.0)).toInt)
  val rsqTab: Seq[Int] = (0 until 128).map { idx =>
    val p = idx >> 6
    val j = idx & 63
    val m = (1.0 + (j + 0.5) / 64.0) * (if (p != 0) 2.0 else 1.0)
    math.round(512.0 / math.sqrt(m)).toInt
  }
  def tblrcp(a: UInt): UInt = {
    val s = a(31)
    val e = a(30, 23)
    val m = a(22, 0)
    val t = VecInit(rcpTab.map(_.U(9.W)))(m(22, 16))
    val res = Cat(s, (253.U(8.W) - e)(7, 0), t(7, 0), 0.U(15.W))
    Mux(e === 255.U, Mux(m =/= 0.U, qnan, Cat(s, 0.U(31.W))),
      Mux(e === 0.U, Cat(s, PINF.U(31.W)),
        Mux(e > 252.U, Cat(s, 0.U(31.W)), res)))
  }
  def tblrsq(a: UInt): UInt = {
    val s = a(31)
    val e = a(30, 23)
    val m = a(22, 0)
    val p = !e(0)
    val t = VecInit(rsqTab.map(_.U(9.W)))(Cat(p, m(22, 17)))
    // eeven = e - 127 - p (even);  biased result exponent = 126 - eeven/2
    val eeven = e.zext - 127.S - p.asUInt.zext
    val be = (126.S - (eeven >> 1))(7, 0)
    val res = Cat(0.U(1.W), be, t(7, 0), 0.U(15.W))
    Mux(e === 255.U, Mux(m =/= 0.U || s, qnan, 0.U(32.W)),
      Mux(e === 0.U, PINF.U(32.W), Mux(s, qnan, res)))
  }
  // ---------------------------------------------------------------- EXP2 --
  /** S2: specials and X = floor(a * 2^30) -> n = X >> 30, f = X mod 2^30. */
  def exp2Split(a: UInt): Exp2S = {
    val o = Wire(new Exp2S)
    val s = a(31)
    val e = a(30, 23)
    val m = a(22, 0)
    val M = Mux(e === 0.U, 0.U(24.W), Cat(1.U(1.W), m))
    val big = e >= 134.U // |a| >= 128 (and inf / nan)
    val left = e >= 120.U
    val lsh = (M.pad(38) << (e - 120.U)(3, 0))(37, 0)
    val r = 120.U(8.W) - e // right shift when e < 120
    val rc = Mux(r >= 40.U, 40.U, r)(5, 0)
    val q = Mux(r >= 40.U, 0.U(38.W), (M >> rc).pad(38))
    val rem = Mux(r >= 40.U, M =/= 0.U, (M & ((1.U(41.W) << rc) - 1.U)(23, 0)) =/= 0.U)
    val mag = Mux(left, lsh, q +& Mux(s && rem, 1.U, 0.U))(38, 0)
    val X = Mux(s, -(mag.zext), mag.zext) // 40-bit signed
    val n = (X >> 30).asSInt
    o.nan := e === 255.U && m =/= 0.U
    o.inf := big && !s && !o.nan
    o.zero := (big && s && !o.nan) || (!big && n < -126.S)
    o.n := n(9, 0).asSInt
    o.f := X(29, 0).asUInt
    o.t := 0.U
    o.uq := 0.U
    o
  }
  /** S3: table entry and u = (f mod 2^24) * ln2 (Q30). */
  def exp2Table(i: Exp2S): Exp2S = {
    val o = WireDefault(i)
    o.t := VecInit(Exp2.tab.map(_.U(24.W)))(i.f(29, 24))
    o.uq := ((i.f(23, 0) * Exp2.ln2Q30.U(30.W)) >> 30).pad(25)
    o
  }
  /** S4: c = u + u^2/2 + ~u^3/6 (Q30). */
  def exp2Poly(i: Exp2S): Exp2S = {
    val o = WireDefault(i)
    val uh = i.uq >> 8
    val u2 = (uh * uh) >> 15
    val u3 = ((((u2 * uh) >> 22) * 21845.U(15.W)) >> 16)
    o.uq := (i.uq +& u2 +& u3)(24, 0)
    o
  }
  /** S5: P = T + round(T * c / 2^30), renormalise, pack. */
  def exp2Pack(i: Exp2S): UInt = {
    val P = (i.t +& ((i.t * i.uq + (BigInt(1) << 29).U) >> 30))(24, 0)
    val ovf = P(24)
    val mant = Mux(ovf, P(23, 1), P(22, 0))
    val nn = i.n +& Mux(ovf, 1.S, 0.S)
    Mux(i.nan, qnan, Mux(i.inf || (!i.zero && nn > 127.S), PINF.U(32.W),
      Mux(i.zero, 0.U(32.W), Cat(0.U(1.W), (nn + 127.S).asUInt(7, 0), mant))))
  }

  def rnddt(a: UInt, dt2: UInt): UInt = {
    val f16 = f16ToF32(f32ToF16(a))
    val bf = bf16ToF32(f32ToBf16(a))
    Mux(dt2 === Isa.NPU_DT_F16.U, f16, Mux(dt2 === Isa.NPU_DT_BF16.U, bf, a))
  }

  /** Lane-parallel non-FMA uops (vxu::alu), incl. canonical-NaN rule. */
  def simpleOp(opc: UInt, a: UInt, b: UInt, c: UInt, dt2: UInt): UInt = {
    def u(x: Int) = x.U(8.W)
    val one = ONE.U(32.W)
    val raw = MuxLookup(opc, 0.U(32.W))(Seq(
      u(Isa.NPU_U_MAX) -> fmax(a, b),
      u(Isa.NPU_U_MIN) -> fmin(a, b),
      u(Isa.NPU_U_CMPGT) -> Mux(gt(a, b), one, 0.U),
      u(Isa.NPU_U_CMPEQ) -> Mux(eq(a, b), one, 0.U),
      u(Isa.NPU_U_SEL) -> Mux(!isZero(a), b, c),
      u(Isa.NPU_U_ABS) -> Cat(0.U(1.W), a(30, 0)),
      u(Isa.NPU_U_NEG) -> Cat(!a(31), a(30, 0)),
      u(Isa.NPU_U_FLOOR) -> roundInt(a, 0),
      u(Isa.NPU_U_TRUNC) -> roundInt(a, 1),
      u(Isa.NPU_U_RNE) -> roundInt(a, 2),
      u(Isa.NPU_U_LDEXP) -> ldexp(a, b),
      u(Isa.NPU_U_GETEXP) -> getexp(a),
      u(Isa.NPU_U_GETMANT) -> getmant(a),
      u(Isa.NPU_U_TBLRCP) -> tblrcp(a),
      u(Isa.NPU_U_TBLRSQ) -> tblrsq(a),
      u(Isa.NPU_U_MOV) -> a,
      u(Isa.NPU_U_ISNAN) -> Mux(isNaN(a), one, 0.U),
      u(Isa.NPU_U_COPYSIGN) -> Cat(b(31), a(30, 0)),
      u(Isa.NPU_U_RNDDT) -> rnddt(a, dt2)
    ))
    val bitwise = opc === u(Isa.NPU_U_MOV) || opc === u(Isa.NPU_U_ABS) || opc === u(Isa.NPU_U_NEG) ||
      opc === u(Isa.NPU_U_COPYSIGN) || opc === u(Isa.NPU_U_SEL)
    Mux(bitwise, raw, canon(raw))
  }

  def isFmaOp(opc: UInt): Bool = opc >= Isa.NPU_U_ADD.U && opc <= Isa.NPU_U_FNMA.U

  // ------------------------------------------------------- element formats --
  def eszLog(dt: UInt): UInt = MuxLookup(dt, 2.U(2.W))(Seq(
    Isa.NPU_DT_F32.U -> 2.U, Isa.NPU_DT_BF16.U -> 1.U, Isa.NPU_DT_F16.U -> 1.U, Isa.NPU_DT_I8.U -> 0.U,
    Isa.NPU_DT_I32.U -> 2.U, Isa.NPU_DT_U8.U -> 0.U, Isa.NPU_DT_I64.U -> 3.U))
  def dtSupported(dt: UInt): Bool =
    dt === Isa.NPU_DT_F32.U || dt === Isa.NPU_DT_BF16.U || dt === Isa.NPU_DT_F16.U || dt === Isa.NPU_DT_I8.U ||
      dt === Isa.NPU_DT_I32.U || dt === Isa.NPU_DT_U8.U || dt === Isa.NPU_DT_I64.U
}
