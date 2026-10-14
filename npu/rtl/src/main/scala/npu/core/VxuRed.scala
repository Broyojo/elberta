package npu

import chisel3._
import chisel3.util._
import hardfloat._

class VxuRedIn(VL: Int) extends Bundle {
  val data = Vec(VL, UInt(32.W))
  val j = UInt(math.max(1, log2Ceil(256 / VL)).W) // beat index within the chunk
  val valid = UInt(9.W) // valid lanes of the chunk
  val dv = Bool() // beat carries data (false: empty chunk, flush only)
  val last = Bool()
}

class VxuSregWr extends Bundle {
  val idx = UInt(3.W)
  val data = UInt(32.W)
}

/** Chunk reductions RSUM / RMAX / RMIN / RARGMAX / RARGMIN with the exact
  * pairwise-tree order of vxu::tree_reduce / tree_arg over 256 lanes:
  *   - lane tree: pairwise over the VL lanes of a beat (registered per level),
  *   - beat tree: pairwise over the NB = 256/VL beat partials, evaluated by a
  *     level-pipelined binary counter (one node per level); after the last
  *     valid beat a flush token completes the tree as if the missing beats were
  *     identity subtrees (x op identity == x, except -0 + +0 = +0 for sums).
  * Then s = op(s, tree) is written back to the scalar register(s). */
class VxuRed(VL: Int) extends Module {
  val NB = 256 / VL
  val L1 = log2Ceil(VL)
  val L2 = log2Ceil(NB)
  require(L2 >= 1)
  val io = IO(new Bundle {
    val start = Input(Bool())
    val mode = Input(UInt(3.W)) // 0 sum, 1 max, 2 min, 3 argmax, 4 argmin
    val sIdx = Input(UInt(3.W))
    val base = Input(UInt(34.W))
    val in = Input(Valid(new VxuRedIn(VL)))
    val sregs = Input(Vec(8, UInt(32.W)))
    val busy = Output(Bool())
    val wr0 = Output(Valid(new VxuSregWr))
    val wr1 = Output(Valid(new VxuSregWr))
  })
  import VxuFp._

  val busy = RegInit(false.B)
  val mode = Reg(UInt(3.W))
  val sIdx = Reg(UInt(3.W))
  val base = Reg(UInt(34.W))
  when(io.start) {
    busy := true.B
    mode := io.mode
    sIdx := io.sIdx
    base := io.base
  }
  io.busy := busy
  val isSum = mode === 0.U
  val isMaxish = mode === 1.U || mode === 3.U
  val isArg = mode === 3.U || mode === 4.U

  class Nd extends Bundle {
    val v = UInt(33.W) // recoded (sum) or IEEE in [31:0] (compare modes)
    val i = UInt(8.W) // lane index within the chunk (arg modes)
  }
  def ident: Nd = {
    val n = Wire(new Nd)
    n.v := Mux(isSum, 0.U, Mux(isMaxish, NINF.U(33.W), PINF.U(33.W)))
    n.i := 0.U
    n
  }
  def node(a: Nd, b: Nd): Nd = {
    val add = Module(new AddRecFN(8, 24))
    add.io.subOp := false.B
    add.io.a := a.v
    add.io.b := b.v
    add.io.roundingMode := consts.round_near_even
    add.io.detectTininess := consts.tininess_afterRounding
    val av = a.v(31, 0)
    val bv = b.v(31, 0)
    val keepA = argBetter(mode === 3.U, av, bv)
    val r = Wire(new Nd)
    r.i := Mux(isArg && !keepA, b.i, a.i)
    r.v := MuxLookup(mode, 0.U)(Seq(
      0.U -> add.io.out,
      1.U -> fmax(av, bv),
      2.U -> fmin(av, bv),
      3.U -> Mux(keepA, a.v, b.v),
      4.U -> Mux(keepA, a.v, b.v)))
    r
  }
  // x op (identity subtree)
  def fix(x: Nd): Nd = {
    val r = WireDefault(x)
    when(isSum && x.v(31, 29) === 0.U) { r.v := Cat(0.U(1.W), x.v(31, 0)) } // -0 + +0 = +0
    r
  }

  // ------------------------------------------------------------ lane tree --
  val lvValid = RegInit(VecInit(Seq.fill(L1 + 1)(false.B)))
  val lvDv = Reg(Vec(L1 + 1, Bool()))
  val lvLast = Reg(Vec(L1 + 1, Bool()))
  val lv = (0 to L1).map(l => Reg(Vec(VL >> l, new Nd)))
  lvValid(0) := io.in.valid
  lvDv(0) := io.in.bits.dv
  lvLast(0) := io.in.bits.last
  when(io.in.valid) {
    for (k <- 0 until VL) {
      val gi = Cat(io.in.bits.j, k.U(L1.W))(7, 0)
      val ok = io.in.bits.dv && gi < io.in.bits.valid
      val d = io.in.bits.data(k)
      lv(0)(k).i := gi
      lv(0)(k).v := Mux(isSum, Mux(ok, recFNFromFN(8, 24, d), 0.U),
        Mux(ok, d, Mux(isMaxish, NINF.U(32.W), PINF.U(32.W))))
    }
  }
  for (l <- 1 to L1) {
    lvValid(l) := lvValid(l - 1)
    lvDv(l) := lvDv(l - 1)
    lvLast(l) := lvLast(l - 1)
    when(lvValid(l - 1)) {
      for (k <- 0 until (VL >> l)) lv(l)(k) := node(lv(l - 1)(2 * k), lv(l - 1)(2 * k + 1))
    }
  }

  // ------------------------------------------------------------ beat tree --
  class Ev extends Bundle {
    val flush = Bool()
    val cv = Bool()
    val x = new Nd
  }
  val lastD = RegNext(lvValid(L1) && lvLast(L1), false.B)
  val in0 = Wire(Valid(new Ev))
  in0.valid := (lvValid(L1) && lvDv(L1)) || lastD
  in0.bits.flush := lastD
  in0.bits.cv := false.B
  in0.bits.x := lv(L1)(0)

  val pend = Reg(Vec(L2, new Nd))
  val pv = RegInit(VecInit(Seq.fill(L2)(false.B)))
  val evR = Seq.fill(L2)(RegInit(0.U.asTypeOf(Valid(new Ev))))
  for (k <- 0 until L2) {
    val inp = if (k == 0) in0 else evR(k - 1)
    val out = WireDefault(0.U.asTypeOf(Valid(new Ev)))
    val nd = node(pend(k), inp.bits.x)
    when(inp.valid) {
      when(!inp.bits.flush) {
        when(pv(k)) {
          out.valid := true.B
          out.bits.x := nd
          pv(k) := false.B
        }.otherwise {
          pend(k) := inp.bits.x
          pv(k) := true.B
        }
      }.otherwise {
        out.valid := true.B
        out.bits.flush := true.B
        when(pv(k)) {
          out.bits.cv := true.B
          out.bits.x := Mux(inp.bits.cv, nd, fix(pend(k)))
        }.otherwise {
          out.bits.cv := inp.bits.cv
          out.bits.x := fix(inp.bits.x)
        }
        pv(k) := false.B
      }
    }
    evR(k) := out
  }

  // -------------------------------------------------------------- combine --
  val top = evR(L2 - 1)
  val gotData = RegInit(false.B)
  val dataRes = Reg(new Nd)
  when(io.start) { gotData := false.B }
  when(top.valid && !top.bits.flush) {
    gotData := true.B
    dataRes := top.bits.x
  }
  val t = Mux(top.bits.cv, top.bits.x, Mux(gotData, dataRes, ident))
  val s0 = io.sregs(sIdx)
  val s1 = io.sregs(sIdx + 1.U)
  val add = Module(new AddRecFN(8, 24))
  add.io.subOp := false.B
  add.io.a := recFNFromFN(8, 24, s0)
  add.io.b := t.v
  add.io.roundingMode := consts.round_near_even
  add.io.detectTininess := consts.tininess_afterRounding
  val tv = t.v(31, 0)
  val better = argBetter(mode === 3.U, s0, tv)
  val res0 = MuxLookup(mode, 0.U)(Seq(
    0.U -> canon(fNFromRecFN(8, 24, add.io.out)),
    1.U -> fmax(s0, tv),
    2.U -> fmin(s0, tv),
    3.U -> Mux(better, s0, tv),
    4.U -> Mux(better, s0, tv)))
  val res1 = Mux(better, s1, uintToF32(Cat(base(33, 8), t.i), false.B))
  val fin = top.valid && top.bits.flush
  io.wr0.valid := RegNext(fin, false.B)
  io.wr0.bits.idx := RegNext(sIdx)
  io.wr0.bits.data := RegNext(res0)
  io.wr1.valid := RegNext(fin && isArg, false.B)
  io.wr1.bits.idx := RegNext(sIdx + 1.U)
  io.wr1.bits.data := RegNext(res1)
  when(io.wr0.valid) { busy := false.B }
}
