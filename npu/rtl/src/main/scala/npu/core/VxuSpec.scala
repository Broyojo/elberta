package npu

import chisel3._
import chisel3.util._
import hardfloat._

/** Blocking multi-cycle uops that need cross-lane sequential semantics; the
  * sequencer drains the lane pipeline before starting one, so the unit owns
  * the VRF ports while busy.
  *   SCAN     : inclusive prefix sum, one element per cycle (vxu SCAN loop).
  *   SEG32MAX : sequential fmax_nan over each 32-lane segment (computed as a
  *              right-tie max tree, which is identical), d[j<8], rest 0.
  *   RMUL     : pairwise product tree over the 256 lanes, evaluated as a
  *              binary counter with one multiplier (x*1 == x, so identity
  *              leaves can be skipped); s = s * tree. */
class VxuSpec(VL: Int) extends Module {
  val NB = 256 / VL
  val L1 = log2Ceil(VL)
  val LNB = log2Ceil(NB)
  val io = IO(new Bundle {
    val start = Input(Bool())
    val op = Input(UInt(2.W)) // 0 scan, 1 seg32max, 2 rmul
    val srcVec = Input(Bool())
    val srcV = Input(UInt(4.W))
    val srcScalar = Input(UInt(32.W))
    val d = Input(UInt(4.W))
    val sIdx = Input(UInt(3.W))
    val sVal = Input(UInt(32.W))
    val nb = Input(UInt((LNB + 1).W))
    val valid = Input(UInt(9.W))
    val busy = Output(Bool())
    val rdEn = Output(Bool())
    val rdV = Output(UInt(4.W))
    val rdAddr = Output(UInt(LNB.W))
    val rdData = Input(Vec(VL, UInt(32.W))) // data of the read issued two cycles before (registered VRF read)
    val wrEn = Output(Bool())
    val wrV = Output(UInt(4.W))
    val wrAddr = Output(UInt(LNB.W))
    val wrData = Output(Vec(VL, UInt(32.W)))
    val sWr = Output(Valid(new VxuSregWr))
  })
  import VxuFp._

  val sIdle :: sRd :: sRdW :: sLatch :: sProc :: sWr :: sSegWr :: sMulFin :: sFin :: Nil = Enum(9)
  val st = RegInit(sIdle)
  val op = Reg(UInt(2.W))
  val srcVec = Reg(Bool())
  val srcV = Reg(UInt(4.W))
  val srcScalar = Reg(UInt(32.W))
  val d = Reg(UInt(4.W))
  val sIdx = Reg(UInt(3.W))
  val acc = Reg(UInt(32.W))
  val nb = Reg(UInt((LNB + 1).W))
  val valid = Reg(UInt(9.W))
  val j = Reg(UInt((LNB + 1).W))
  val k = Reg(UInt((L1 + 1).W))
  val buf = Reg(Vec(VL, UInt(32.W)))
  val obuf = Reg(Vec(VL, UInt(32.W)))
  io.busy := st =/= sIdle

  // SEG32MAX streams one beat per cycle: in sProc it reads beat j+1 while reducing beat j
  val segNext = st === sProc && op === 1.U && j + 1.U < nb
  io.rdEn := st === sRd || segNext
  io.rdV := srcV
  io.rdAddr := Mux(segNext, j + 1.U, j)(math.max(LNB, 1) - 1, 0)
  val segSrc = Mux(srcVec, io.rdData, VecInit(Seq.fill(VL)(srcScalar)))
  io.wrEn := false.B
  io.wrV := d
  io.wrAddr := j(math.max(LNB, 1) - 1, 0)
  io.wrData := obuf
  io.sWr.valid := false.B
  io.sWr.bits.idx := sIdx
  io.sWr.bits.data := acc

  when(io.start) {
    op := io.op
    srcVec := io.srcVec
    srcV := io.srcV
    srcScalar := io.srcScalar
    d := io.d
    sIdx := io.sIdx
    acc := io.sVal
    nb := io.nb
    valid := io.valid
    j := 0.U
    st := Mux(io.nb === 0.U, Mux(io.op === 2.U, sMulFin, sFin), sRd)
  }

  // ---------------------------------------------------------------- SCAN --
  def fadd(a: UInt, b: UInt): UInt = {
    val m = Module(new AddRecFN(8, 24))
    m.io.subOp := false.B
    m.io.a := recFNFromFN(8, 24, a)
    m.io.b := recFNFromFN(8, 24, b)
    m.io.roundingMode := consts.round_near_even
    m.io.detectTininess := consts.tininess_afterRounding
    canon(fNFromRecFN(8, 24, m.io.out))
  }
  val laneVal = buf(k(L1 - 1, 0))
  val gi = Cat(j(math.max(LNB, 1) - 1, 0), k(L1 - 1, 0))(7, 0)
  val inRange = k < VL.U && gi < valid
  val scanSum = fadd(acc, laneVal)

  // ------------------------------------------------------------ SEG32MAX --
  val g = math.min(32, VL)
  val segVal = Reg(Vec(8, UInt(32.W)))
  val segCnt = Reg(Vec(8, UInt(6.W)))
  val segFirst = Reg(Vec(8, UInt(32.W)))
  when(io.start) { segCnt.foreach(_ := 0.U) }
  // a beat streams SRAM read -> buf (latched) -> fmax tree into pTree -> merge into segVal, one stage per cycle
  // (with the tree right after the dual-port VRF macro's 0.74 ns read, P&R v9 missed 1 GHz by 0.16 ns)
  val nq = VL / g
  val segRV = RegNext((st === sRd && op === 1.U) || segNext, false.B) // the read of beat segRJ is in flight
  val segRJ = RegNext(Mux(segNext, j + 1.U, j))
  val segLV = RegNext(segRV, false.B) // io.rdData holds beat segLJ
  val segLJ = RegNext(segRJ)
  val segBV = RegNext(segLV, false.B) // buf holds beat segBJ
  val segBJ = RegEnable(segLJ, segLV)
  when(segLV) { buf := segSrc }
  val pV = RegInit(false.B)
  val pTree = Reg(Vec(nq, UInt(32.W)))
  val pCnt = Reg(Vec(nq, UInt(6.W)))
  val pSeg = Reg(Vec(nq, UInt(3.W)))
  val pFirst = Reg(Vec(nq, UInt(32.W)))
  pV := false.B
  when(segBV) {
    val bj = segBJ(math.max(LNB, 1) - 1, 0)
    for (q <- 0 until nq) {
      val leaves = (0 until g).map { i =>
        val gix = Cat(bj, (q * g + i).U(L1.W))(7, 0)
        Mux(gix < valid, buf(q * g + i), NINF.U(32.W))
      }
      val cnt = PopCount((0 until g).map(i => Cat(bj, (q * g + i).U(L1.W))(7, 0) < valid))
      pTree(q) := VecInit(leaves).reduceTree((a, b) => fmax(a, b))
      pCnt(q) := cnt
      pSeg(q) := (Cat(bj, (q * g).U(L1.W))(7, 0) >> 5)(2, 0)
      pFirst(q) := buf(q * g)
    }
    pV := true.B
  }
  when(pV) {
    for (q <- 0 until nq) {
      val seg = pSeg(q)
      when(segCnt(seg) === 0.U) {
        segVal(seg) := pTree(q)
        segFirst(seg) := pFirst(q)
      }.otherwise {
        segVal(seg) := fmax(segVal(seg), pTree(q))
      }
      segCnt(seg) := segCnt(seg) + pCnt(q)
    }
  }

  // --------------------------------------------------------------- RMUL ---
  val stk = Reg(Vec(16, UInt(32.W)))
  val lvl = Reg(Vec(16, UInt(4.W)))
  val sp = RegInit(0.U(4.W))
  when(io.start) { sp := 0.U }
  val mulA = WireDefault(stk(sp - 2.U))
  val mulB = WireDefault(stk(sp - 1.U))
  val mul = Module(new MulRecFN(8, 24))
  mul.io.a := recFNFromFN(8, 24, mulA)
  mul.io.b := recFNFromFN(8, 24, mulB)
  mul.io.roundingMode := consts.round_near_even
  mul.io.detectTininess := consts.tininess_afterRounding
  val prod = canon(fNFromRecFN(8, 24, mul.io.out))
  val canMerge = sp >= 2.U && lvl(sp - 1.U) === lvl(sp - 2.U)

  switch(st) {
    is(sRd) { st := Mux(op === 1.U, sProc, sRdW) }
    is(sRdW) { st := sLatch }
    is(sLatch) {
      buf := Mux(srcVec, io.rdData, VecInit(Seq.fill(VL)(srcScalar)))
      k := 0.U
      st := sProc
    }
    is(sProc) {
      switch(op) {
        is(0.U) { // SCAN: one lane per cycle
          when(inRange) {
            acc := scanSum
            obuf(k(L1 - 1, 0)) := scanSum
          }.otherwise {
            obuf(k(L1 - 1, 0)) := 0.U
          }
          k := k + 1.U
          when(k === (VL - 1).U) { st := sWr }
        }
        is(1.U) { // SEG32MAX: issue one beat read per cycle (the beats stream through buf / pTree above)
          j := j + 1.U
          when(j + 1.U === nb) {
            j := 0.U
            st := sSegWr
          }
        }
        is(2.U) { // RMUL: merge equal levels, else push the next valid lane
          when(canMerge) {
            stk(sp - 2.U) := prod
            lvl(sp - 2.U) := lvl(sp - 2.U) + 1.U
            sp := sp - 1.U
          }.elsewhen(inRange) {
            stk(sp) := laneVal
            lvl(sp) := 0.U
            sp := sp + 1.U
            k := k + 1.U
          }.otherwise {
            j := j + 1.U
            st := Mux(j + 1.U === nb, sMulFin, sRd)
          }
        }
      }
    }
    is(sWr) { // SCAN: write the finished beat
      io.wrEn := true.B
      j := j + 1.U
      st := Mux(j + 1.U === nb, sFin, sRd)
    }
    is(sSegWr) { // after the last beat has left the stream (latched, reduced, merged)
      val segBusy = segRV || segLV || segBV || pV
      io.wrEn := !segBusy
      for (i <- 0 until VL) {
        if (i < 8) {
          val r = Mux(segCnt(i) === 0.U, 0.U, Mux(segCnt(i) === 1.U, segFirst(i), segVal(i)))
          io.wrData(i) := Mux(j === 0.U, r, 0.U)
        } else io.wrData(i) := 0.U
      }
      when(!segBusy) {
        j := j + 1.U
        when(j + 1.U === nb) { st := sIdle }
      }
    }
    is(sMulFin) {
      when(sp >= 2.U) {
        stk(sp - 2.U) := prod
        sp := sp - 1.U
      }.otherwise {
        mulA := acc
        mulB := Mux(sp === 1.U, stk(0), ONE.U(32.W))
        acc := prod
        st := sFin
      }
    }
    is(sFin) { // SCAN / RMUL: write the scalar
      io.sWr.valid := op =/= 1.U
      st := sIdle
    }
  }
}
