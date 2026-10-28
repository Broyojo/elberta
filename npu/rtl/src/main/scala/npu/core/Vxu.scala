package npu

import chisel3._
import chisel3.util._

/** Row control-flow state of the microprogram interpreter (npusim_vec.cpp). */
class VxuFlow extends Bundle {
  val pc = UInt(8.W)
  val ps = UInt(8.W) // pass_start
  val base = UInt(34.W) // chunk base (elements)
  val n = UInt(33.W) // pass range
  val valid = UInt(9.W) // valid lanes of the chunk
  val skip = Bool() // scanning for ENDPASS after an empty PASS
}

object VxuFlow {
  /** Next state after PASS / ENDPASS / a skipped uop; any other uop: pc+1. */
  def step(f: VxuFlow, u: UInt, cols: UInt): VxuFlow = {
    val nf = WireDefault(f)
    val opc = u(7, 0)
    val k = u(63, 32)
    nf.pc := f.pc + 1.U
    when(f.skip) {
      when(opc === Isa.NPU_U_ENDPASS.U) { nf.skip := false.B }
    }.elsewhen(opc === Isa.NPU_U_PASS.U) {
      val n = Mux(k === 0.U, cols.pad(33), Mux(k === 1.U, (cols >> 1).pad(33),
        Mux(k === 2.U, ((cols +& 31.U) >> 5).pad(33), 1.U(33.W))))
      nf.n := n
      nf.base := 0.U
      nf.valid := Mux(n > 256.U, 256.U, n)
      nf.ps := f.pc + 1.U
      nf.skip := n === 0.U
    }.elsewhen(opc === Isa.NPU_U_ENDPASS.U) {
      val nb = f.base + 256.U
      nf.base := nb
      when(nb < f.n) {
        val rem = f.n - nb
        nf.valid := Mux(rem > 256.U, 256.U, rem)
        nf.pc := f.ps
      }
    }
    nf
  }
}

/** Control of one beat travelling from issue (S0) to operand read (S1). */
class VxuS1(VL: Int) extends Bundle {
  val LNB = log2Ceil(256 / VL)
  val opc = UInt(8.W) // ALU function
  val wen = Bool() // result written at S6
  val uni = Bool() // ... into the uniform-value register instead of the VRF
  val d = UInt(4.W)
  val j = UInt(LNB.W) // beat within the chunk
  val sel = Vec(3, UInt(5.W))
  val vec = Vec(3, Bool()) // operand read from its VRF bank
  val zero = Vec(3, Bool()) // operand is a vreg not yet written in this row (= 0)
  val k = UInt(32.W)
  val ld = Bool()
  val iota = Bool()
  val expand = Bool()
  val st = Bool()
  val red = Bool()
  val redDv = Bool()
  val redLast = Bool()
  val set = Bool()
  val sIdx = UInt(3.W)
  val valid = UInt(9.W)
  val baseF = UInt(32.W)
  val memo = Bool()
  val pc = UInt(7.W)
}

class VxuWb(VL: Int) extends Bundle {
  val uni = Bool()
  val d = UInt(4.W)
  val j = UInt(log2Ceil(256 / VL).W)
  val memo = Bool() // record (pc, operand values, result) in the uniform-op memo
  val pc = UInt(7.W)
  val src = Vec(3, UInt(32.W))
}

class VxuMemoEnt extends Bundle {
  val tag = UInt(7.W)
  val src = Vec(3, UInt(32.W))
  val res = UInt(32.W)
}

/** Vector unit (VXU): executes a VEC descriptor's microprogram over
  * rows x cols (x batch) of up to three input and two output streams.
  *
  * Micro-architecture
  *  - The 1 KB microprogram is fetched once per descriptor (rd(3)).
  *  - A prefetch walker re-runs the (data-independent) PASS/ENDPASS/LD flow
  *    ahead of execution and issues one DMA read per LD chunk on rd(0..2); a
  *    per-stream converter turns the byte stream into binary32 lane-words in a
  *    staging FIFO (2 chunks).
  *  - The sequencer issues one uop at a time, VL lanes per beat, ceil(valid/VL)
  *    beats per chunk uop.  Vregs whose value is the same in every lane
  *    ("uniform": scalars, row constants, never-written regs) are tracked by
  *    a flag + one 32-bit value and computed in a single beat.
  *  - VRF: 16 banks (one per vreg) of NB = 256/VL words x VL lanes, 1R1W
  *    SyncReadMem.  Pipeline S0 issue/bank read, SR bank output registered, S1 operand select, S2..S5 lane
  *    ALU (HardFloat fused multiply-add split over 4 stages), S6 write-back.
  *    A dependent uop may start 7 cycles after its producer started; beats of a
  *    uop issue back to back, so back-to-back chunk uops do not stall.
  *  - Reductions feed a pipelined pairwise tree unit; SCAN, SEG32MAX and RMUL
  *    run in a blocking sequential unit.  ST lanes go through a FIFO to the
  *    store converter / packer and the write ports. */
class VxuEngine(np: NpuParams) extends Module {
  val io = IO(new EngineIO(4, 2))
  // npu.cfg TLB_FLUSH (address-space switch, any kernel TLB flush): resident programs are tagged by virtual
  // address, so they are dropped with the translations
  val progFlush = IO(Input(Bool()))
  EngineIO.idle(io)
  import VxuFp._
  val VL = np.vlanes
  require(isPow2(VL) && VL >= 8 && VL <= 64, "VXU: vlanes must be a power of two in [8, 64]")
  val NB = 256 / VL
  val L1 = log2Ceil(VL)
  val LNB = log2Ceil(NB)
  val STAGE_DEPTH = 2 * NB
  val ST_DEPTH = 2 * NB
  val HAZ = 4 // producer start -> dependent start >= HAZ + 1 cycles (S6/S7 bypass into S1)

  def U8(x: Int) = x.U(8.W)

  io.macs := 0.U
  val vecElems = RegInit(0.U(64.W))
  io.vecElems := vecElems

  // ------------------------------------------------------------ descriptor --
  val cmd = Reg(new EngineCmd)
  val sIdle :: sStart :: sFetch :: sRun :: sDrain :: Nil = Enum(5)
  val state = RegInit(sIdle)
  val err = RegInit(false.B)
  io.error := err
  io.done := false.B
  io.cmd.ready := state === sIdle

  val xs = NPU_D.x(cmd.s(0))
  val dtIn = VecInit(xs(3, 0), xs(7, 4), xs(15, 12))
  val dtOut = VecInit(xs(11, 8), xs(15, 12))
  val dt2 = xs(15, 12)
  val rowsN = cmd.s(2)
  val cols = cmd.s(3)
  val batchN = Mux(cmd.s(5) === 0.U, 1.U, cmd.s(5))
  val inBase = VecInit(cmd.addr(6), cmd.addr(8), cmd.addr(12))
  val outBase = VecInit(cmd.addr(10), cmd.addr(12))
  val inRs = VecInit(cmd.s(14), cmd.s(15), cmd.s(17))
  val outRs = VecInit(cmd.s(16), cmd.s(17))
  val inCs = VecInit(cmd.s(18), cmd.s(19), cmd.s(21))
  val outCs = VecInit(cmd.s(20), cmd.s(21))
  val inBs = VecInit(cmd.s(25), cmd.s(26), cmd.s(28))
  val outBs = VecInit(cmd.s(27), cmd.s(28))
  val imm = VecInit(cmd.s(22), cmd.s(23), cmd.s(24), cmd.s(29))
  val progAddr = cmd.addr(30)
  def sext(x: UInt): UInt = Cat(Fill(32, x(31)), x)
  val inPresent = VecInit(inBase.map(_ =/= 0.U))
  val outPresent = VecInit(outBase.map(_ =/= 0.U))
  val inEszL = VecInit(dtIn.map(eszLog))
  val outEszL = VecInit(dtOut.map(eszLog))
  val outI4 = VecInit(dtOut.map(_ === Isa.NPU_DT_I4.U))  // packed int4 output: unit stride, even column count
  val mod3 = VecInit((0 until 32).map(i => (i % 3).U(2.W)))

  // ------------------------------------------------------- program fetch --
  // Resident-program cache (np.vprogs entries of 128 uops): microprograms are
  // immutable while resident (ISA rule), so a descriptor naming a program that
  // is already loaded skips the 1 KB fetch.  A decode step cycles through a
  // handful of programs per layer, so a few entries hit in steady state.
  val NPROG = np.vprogs
  val prog = Reg(Vec(NPROG * 128, UInt(64.W)))
  val progValid = RegInit(VecInit(Seq.fill(NPROG)(false.B)))
  val progTag = Reg(Vec(NPROG, UInt(64.W)))
  val progCur = RegInit(0.U(log2Ceil(NPROG max 2).W))
  val progVictim = RegInit(0.U(log2Ceil(NPROG max 2).W))
  val progHits = RegInit(0.U(32.W))
  val fetchReqSent = RegInit(false.B)
  val fetchBeats = RegInit(0.U(5.W))
  io.rd(3).req.valid := state === sFetch && !fetchReqSent
  io.rd(3).req.bits.addr := progAddr
  io.rd(3).req.bits.bytes := (Isa.NPU_UPROG_MAX * 8).U
  io.rd(3).resp.ready := state === sFetch && fetchReqSent
  when(io.rd(3).req.fire) { fetchReqSent := true.B }
  when(io.rd(3).resp.fire) {
    for (i <- 0 until 8) prog(Cat(progCur, fetchBeats(3, 0), i.U(3.W))) := io.rd(3).resp.bits.data(64 * i + 63, 64 * i)
    fetchBeats := fetchBeats + 1.U
  }

  // ------------------------------------------------------------- state ----
  val exActive = RegInit(false.B)
  val wkActive = RegInit(false.B)
  val exF = Reg(new VxuFlow)
  val wkF = Reg(new VxuFlow)
  // The walker's uop comes from a register (wuR = prog(pc) when wuV), refilled with prog(pc + 1) as the pc
  // steps; a jump (END, ENDPASS) costs one refill cycle.  This keeps the program-array read out of the
  // pc -> decode -> pc loop.
  val wuR = Reg(UInt(64.W))
  val wuV = RegInit(false.B)
  val wAdv = WireDefault(false.B)
  val wJump = WireDefault(false.B)
  val wuNext = prog(Cat(progCur, Mux(wuV, wkF.pc(6, 0) + 1.U, wkF.pc(6, 0))))
  when(!wuV) { wuR := wuNext; wuV := true.B }
    .elsewhen(wJump) { wuV := false.B }
    .elsewhen(wAdv) { wuR := wuNext }
  val exR = Reg(UInt(32.W))
  val exB = Reg(UInt(32.W))
  val wkR = Reg(UInt(32.W))
  val wkB = Reg(UInt(32.W))
  val outRow = Reg(Vec(2, UInt(64.W)))
  val outBat = Reg(Vec(2, UInt(64.W)))
  val inRow = Reg(Vec(3, UInt(64.W)))
  val inBat = Reg(Vec(3, UInt(64.W)))
  val rowF = Reg(UInt(32.W))
  val batchF = Reg(UInt(32.W))
  val colsF = Reg(UInt(32.W))
  val sregs = Reg(Vec(8, UInt(32.W)))
  val sBusy = RegInit(VecInit(Seq.fill(8)(false.B)))
  val written = RegInit(VecInit(Seq.fill(16)(false.B)))
  val uni = Reg(Vec(16, Bool()))
  val vlen = Reg(Vec(16, UInt((LNB + 1).W)))
  val rdy = RegInit(VecInit(Seq.fill(16)(0.U(3.W)))) // beat j of the last writer readable at start + j
  val rdyAll = RegInit(VecInit(Seq.fill(16)(0.U(6.W)))) // every beat of the last writer readable
  val uval = Reg(Vec(16, UInt(32.W)))
  // Uniform-op memo: loop bodies recompute the same scalar chains every chunk
  // (e.g. rsqrt of the row statistic).  A uniform uop whose current operand
  // values equal those recorded for its pc completes in one cycle with the
  // recorded result (exact: same opcode, same inputs).
  val MEMO = 32
  val memoV = RegInit(VecInit(Seq.fill(MEMO)(false.B)))
  val memoT = Reg(Vec(MEMO, new VxuMemoEnt))
  val inflW = Wire(Vec(16, Bool())) // a pipeline write to this vreg is in flight
  val setPend = Wire(Vec(8, Bool())) // a SET in SR / S1 will write this sreg (not yet visible to a memo match)

  when(io.cmd.fire) {
    cmd := io.cmd.bits
    err := false.B
    memoV.foreach(_ := false.B)
    state := sStart
  }
  when(state === sStart) {
    val badIn = (0 until 3).map(k => inPresent(k) && (!dtSupported(dtIn(k)) || inCs(k) > 1.U)).reduce(_ || _)
    val badOut = (0 until 2).map(o => outPresent(o) && (outCs(o) > 1.U ||
      Mux(outI4(o), outCs(o) =/= 1.U || cols(0), !dtSupported(dtOut(o))))).reduce(_ || _)
    when(badIn || badOut) {
      err := true.B
      state := sDrain
    }.elsewhen(rowsN === 0.U) {
      state := sDrain
    }.otherwise {
      state := sFetch
      val hits = VecInit((0 until NPROG).map(e => progValid(e) && progTag(e) === progAddr))
      val hit = hits.asUInt.orR
      fetchReqSent := hit
      fetchBeats := Mux(hit, 16.U, 0.U)
      progCur := Mux(hit, PriorityEncoder(hits.asUInt), progVictim)
      when(hit) { progHits := progHits + 1.U }
        .otherwise { progValid(progVictim) := false.B; progVictim := progVictim + 1.U }
    }
  }
  // WFENCE counters (see the prefetch walker): fences executed / passed by the walker
  val xFence = RegInit(0.U(16.W))
  val wFence = RegInit(0.U(16.W))
  when(state === sFetch && fetchBeats === 16.U) {
    xFence := 0.U
    wFence := 0.U
    progValid(progCur) := true.B
    progTag(progCur) := progAddr
    state := sRun
    exActive := true.B
    wkActive := true.B
    exF := 0.U.asTypeOf(new VxuFlow)
    wkF := 0.U.asTypeOf(new VxuFlow)
    wuV := false.B
    exR := 0.U
    exB := 0.U
    wkR := 0.U
    wkB := 0.U
    outRow := outBase
    outBat := outBase
    inRow := inBase
    inBat := inBase
    rowF := 0.U
    batchF := 0.U
    colsF := uintToF32(cols, false.B)
    sregs.foreach(_ := 0.U)
    written.foreach(_ := false.B)
  }

  // ---------------------------------------------------- prefetch walker ----
  // WFENCE: the walker (which issues loads ahead of execution) stops at a fence
  // until execution has executed the same fence and every store before it has
  // been written (store path empty, write ports done).  The walker never passes
  // a fence execution has not reached.
  val storesDone = WireDefault(false.B)
  val recQ = Seq.fill(3)(Module(new Queue(new VxuLdRec, 8)))
  val wu = wuR
  val wopc = wu(7, 0)
  val wfl = wu(31, 28)
  val wk = mod3(wu(17, 13))
  val wDo = inPresent(wk) && wkF.valid =/= 0.U
  // flags bit2 (NPU_CAPS_LDOFF): + (const & 15) x cols elements, e.g. row t + j of a [rows][cols] window read as one row
  val wOff = wkF.base +& Mux(wfl(0), cols >> 1, 0.U) +& Mux(wfl(2), cols * wu(35, 32), 0.U)
  val wAddr = inRow(wk) + Mux(inCs(wk) === 1.U, wOff << inEszL(wk), 0.U)
  val wBytes = Mux(inCs(wk) === 1.U, wkF.valid << inEszL(wk), 1.U << inEszL(wk))
  val wIsLd = wkActive && wuV && !wkF.pc(7) && !wkF.skip && wopc === U8(Isa.NPU_U_LD)
  // DMA requests: consecutive LD accesses of a stream that are contiguous in
  // memory are merged into one request (a contiguous access only after one that
  // ends on a 64-byte boundary, so each access still starts a fresh beat;
  // broadcast elements pack naturally).  A request is issued as soon as fewer
  // than RD_OUT requests of its stream are in flight; while the DMA is busy,
  // further accesses accumulate into it (up to RD_MAX bytes).
  val RD_OUT = 4
  val RD_MAX = 4096
  val opn = RegInit(VecInit(Seq.fill(3)(false.B)))
  val opnAddr = Reg(Vec(3, UInt(64.W)))
  val opnBytes = Reg(Vec(3, UInt(13.W)))
  val opnBc = Reg(Vec(3, Bool()))
  val opnAl = Reg(Vec(3, Bool()))
  val outst = RegInit(VecInit(Seq.fill(3)(0.U(4.W))))
  val wAccept = WireDefault(false.B)
  for (k <- 0 until 3) {
    io.rd(k).req.valid := opn(k) && outst(k) < RD_OUT.U
    io.rd(k).req.bits.addr := opnAddr(k)
    io.rd(k).req.bits.bytes := opnBytes(k)
    val issued = io.rd(k).req.fire
    val bc = inCs(k) === 0.U
    val mine = wIsLd && wDo && wk === k.U
    val merge = opn(k) && !issued && opnBc(k) === bc && (bc || opnAl(k)) &&
      wAddr === opnAddr(k) + opnBytes(k) && opnBytes(k) +& wBytes <= RD_MAX.U
    recQ(k).io.enq.valid := mine && (merge || !opn(k) || issued)
    recQ(k).io.enq.bits.v := wkF.valid
    recQ(k).io.enq.bits.bcast := bc
    when(issued) { opn(k) := false.B }
    when(recQ(k).io.enq.fire) {
      wAccept := true.B
      opn(k) := true.B
      opnBc(k) := bc
      opnAl(k) := wBytes(5, 0) === 0.U
      when(merge) {
        opnBytes(k) := opnBytes(k) + wBytes
      }.otherwise {
        opnAddr(k) := wAddr
        opnBytes(k) := wBytes
      }
    }
    val got = io.rd(k).resp.fire && io.rd(k).resp.bits.last
    outst(k) := outst(k) + issued.asUInt - got.asUInt
  }
  when(wkActive) {
    when(wkF.pc(7)) {
      wkActive := false.B
    }.elsewhen(!wuV) {
    }.elsewhen(!wkF.skip && wopc === U8(Isa.NPU_U_END)) {
      val lastRow = wkR === rowsN - 1.U
      wkF := 0.U.asTypeOf(new VxuFlow)
      wJump := true.B
      when(lastRow) {
        wkR := 0.U
        wkB := wkB + 1.U
        when(wkB === batchN - 1.U) { wkActive := false.B }
        for (k <- 0 until 3) {
          inBat(k) := inBat(k) + inBs(k)
          inRow(k) := inBat(k) + inBs(k)
        }
      }.otherwise {
        wkR := wkR + 1.U
        for (k <- 0 until 3) inRow(k) := inRow(k) + sext(inRs(k))
      }
    }.elsewhen(wIsLd) {
      when(!wDo || wAccept) { wkF.pc := wkF.pc + 1.U; wAdv := true.B }
    }.elsewhen(!wkF.skip && wopc === U8(Isa.NPU_U_WFENCE)) {
      when(xFence =/= wFence && storesDone) {
        wFence := wFence + 1.U
        wkF.pc := wkF.pc + 1.U
        wAdv := true.B
      }
    }.otherwise {
      wkF := VxuFlow.step(wkF, wu, cols)
      when(!wkF.skip && wopc === U8(Isa.NPU_U_ENDPASS)) { wJump := true.B }.otherwise { wAdv := true.B }
    }
  }

  // ------------------------------------------------- input conversion ----
  val conv = Seq.fill(3)(Module(new VxuLoadConv(VL)))
  val stage = Seq.fill(3)(Module(new SramFifo(Vec(VL, UInt(32.W)), STAGE_DEPTH)))
  for (k <- 0 until 3) {
    conv(k).io.dt := dtIn(k)
    conv(k).io.rec <> recQ(k).io.deq
    conv(k).io.beat <> io.rd(k).resp
    stage(k).io.enq <> conv(k).io.out
    stage(k).io.deq.ready := false.B
  }

  // ------------------------------------------------------------ units -----
  val red = Module(new VxuRed(VL))
  val spec = Module(new VxuSpec(VL))
  val alu = Module(new VxuAlu(VL))
  val stData = Module(new SramFifo(Vec(VL, UInt(32.W)), ST_DEPTH))
  val stRecQ = Module(new Queue(new VxuStRec, 8))
  val wrReqQ = Module(new Queue(new VxuWrReq, 8))
  val drain = Module(new VxuStoreDrain(VL))
  drain.io.dt := dtOut
  drain.io.rec <> stRecQ.io.deq
  drain.io.data <> stData.io.deq
  for (o <- 0 until 2) {
    io.wr(o).data.valid := drain.io.out(o).valid
    io.wr(o).data.bits.data := drain.io.out(o).bits
    io.wr(o).data.bits.bytes := 64.U
    io.wr(o).data.bits.last := false.B
    drain.io.out(o).ready := io.wr(o).data.ready
    io.wr(o).req.valid := wrReqQ.io.deq.valid && wrReqQ.io.deq.bits.o === o.U
    io.wr(o).req.bits.addr := wrReqQ.io.deq.bits.addr
    io.wr(o).req.bits.bytes := wrReqQ.io.deq.bits.bytes
  }
  wrReqQ.io.deq.ready := Mux(wrReqQ.io.deq.bits.o === 0.U, io.wr(0).req.ready, io.wr(1).req.ready)
  storesDone := stRecQ.io.count === 0.U && stData.io.count === 0.U && wrReqQ.io.count === 0.U && drain.io.idle &&
    io.wr.map(_.done).reduce(_ && _)
  val stCredits = RegInit(ST_DEPTH.U(8.W))

  // --------------------------------------------------------- sequencer ----
  val issuing = RegInit(false.B)
  val cur = Reg(new VxuS1(VL))
  val curLeft = Reg(UInt((LNB + 1).W))
  val curLdK = Reg(UInt(2.W))
  val specWait = RegInit(false.B)

  val u = prog(Cat(progCur, exF.pc(6, 0)))
  val opc = u(7, 0)
  val dd = u(12, 8)
  val aa = u(17, 13)
  val bb = u(22, 18)
  val cc = u(27, 23)
  val fl = u(31, 28)
  val kk = u(63, 32)
  val nb = (exF.valid +& (VL - 1).U) >> L1 // beats of a chunk uop, 0..NB

  def is(x: Int) = opc === U8(x)
  val isEnd = is(Isa.NPU_U_END)
  val isPass = is(Isa.NPU_U_PASS)
  val isEndPass = is(Isa.NPU_U_ENDPASS)
  val isFence = is(Isa.NPU_U_WFENCE)
  val isCtl = isEnd || isPass || isEndPass || isFence
  val isLd = is(Isa.NPU_U_LD)
  val isSt = is(Isa.NPU_U_ST)
  val isArg = is(Isa.NPU_U_RARGMAX) || is(Isa.NPU_U_RARGMIN)
  val isRed = is(Isa.NPU_U_RSUM) || is(Isa.NPU_U_RMAX) || is(Isa.NPU_U_RMIN) || isArg
  val isRMul = is(Isa.NPU_U_RMUL)
  val isSeg = is(Isa.NPU_U_SEG32MAX)
  val isExp = is(Isa.NPU_U_EXPAND32)
  val isScan = is(Isa.NPU_U_SCAN)
  val isSet = is(Isa.NPU_U_SET)
  val isIota = is(Isa.NPU_U_IOTA)
  val binOps = Seq(Isa.NPU_U_ADD, Isa.NPU_U_SUB, Isa.NPU_U_MUL, Isa.NPU_U_MAX, Isa.NPU_U_MIN, Isa.NPU_U_CMPGT,
    Isa.NPU_U_CMPEQ, Isa.NPU_U_LDEXP, Isa.NPU_U_COPYSIGN)
  val terOps = Seq(Isa.NPU_U_FMA, Isa.NPU_U_FNMA, Isa.NPU_U_SEL)
  val unOps = Seq(Isa.NPU_U_ABS, Isa.NPU_U_NEG, Isa.NPU_U_FLOOR, Isa.NPU_U_TRUNC, Isa.NPU_U_RNE, Isa.NPU_U_GETEXP,
    Isa.NPU_U_GETMANT, Isa.NPU_U_TBLRCP, Isa.NPU_U_TBLRSQ, Isa.NPU_U_MOV, Isa.NPU_U_ISNAN, Isa.NPU_U_RNDDT,
    Isa.NPU_U_EXP2)
  val isBin = binOps.map(is).reduce(_ || _)
  val isTer = terOps.map(is).reduce(_ || _)
  val isUn = unOps.map(is).reduce(_ || _)
  val specZero = (isScan || isSeg) && nb === 0.U // empty chunk: d = 0 everywhere (SCAN: s unchanged)
  val isAlu = !(isCtl || isLd || isSt || isRed || isRMul || isSeg || isExp || isScan || isSet || isIota) || specZero
  val isSpecial = ((isScan || isSeg) && !specZero) || isRMul
  val knownAlu = isBin || isTer || isUn
  val useA = (isAlu && knownAlu) || isSt || isRed || isRMul || isSet || ((isScan || isSeg) && !specZero) || isExp
  val useB = isAlu && (isBin || isTer)
  val useC = isAlu && isTer
  val sels = Seq(aa, bb, cc)
  val uses = Seq(useA, useB, useC)
  def vecSrc(sel: UInt): Bool = !sel(4) && written(sel(3, 0)) && !uni(sel(3, 0))
  def zeroSrc(sel: UInt): Bool = !sel(4) && !written(sel(3, 0))
  // a column-stride-0 ST reads beat stJ in its first cycle: wait for all beats of the producer
  def busySrc(sel: UInt): Bool =
    (!sel(4) && Mux(isSt && stSingle, rdyAll(sel(3, 0)) =/= 0.U, rdy(sel(3, 0)) =/= 0.U)) ||
      (sel >= 24.U && sBusy(sel(2, 0)))
  // LD / ST specifics
  val ldK = mod3(aa)
  val ldDo = inPresent(ldK) && exF.valid =/= 0.U
  val stO = dd(0)
  val seg32 = fl(1)
  val stCnt = Mux(seg32, (exF.valid +& 31.U) >> 5, exF.valid)
  val stDo = outPresent(stO) && stCnt =/= 0.U
  val stSingle = outCs(stO) === 0.U
  val stJ = Mux(stSingle, (stCnt - 1.U) >> L1, 0.U)
  val stBeats = Mux(stSingle || seg32, 1.U, nb)
  val stOff = Mux(seg32, exF.base >> 5, exF.base +& Mux(fl(0), cols >> 1, 0.U) +& Mux(fl(2), cols * kk(3, 0), 0.U))
  val stAddr = outRow(stO) + Mux(outCs(stO) === 1.U, Mux(outI4(stO), stOff >> 1, stOff << outEszL(stO)), 0.U)
  val stBytes = Mux(stSingle, 1.U << outEszL(stO), Mux(outI4(stO), (stCnt +& 1.U) >> 1, stCnt << outEszL(stO)))

  val anyVec = sels.zip(uses).map { case (s, us) => us && vecSrc(s) }.reduce(_ || _)
  val srcBusy = sels.zip(uses).map { case (s, us) => us && busySrc(s) }.reduce(_ || _)

  val resUni = Mux(isLd, !ldDo, Mux(isIota, false.B, Mux(isExp, !vecSrc(aa), !anyVec)))
  val beats = MuxCase(nb, Seq(
    isCtl -> 0.U,
    isSpecial -> 0.U,
    ((isAlu || isExp || isLd) && resUni) -> 1.U,
    isSt -> Mux(stDo, stBeats, 0.U),
    isRed -> Mux(nb === 0.U, 1.U, nb),
    isSet -> 1.U))
  val writesV = (isAlu || isIota || isExp || isLd || isScan || isSeg) && !dd(4)
  // lanes of a non-uniform source that this uop needs (beats); error if never computed
  val need = Mux(isExp || isSet || (isSt && (seg32 || stSingle)), Mux(isSt && stSingle, stJ + 1.U, 1.U), nb)
  val vlenBad = sels.zip(uses).map { case (s, us) => us && vecSrc(s) && vlen(s(3, 0)) < need }.reduce(_ || _) &&
    !(isAlu && resUni) && !(isSt && !stDo)

  val pipeEmpty = Wire(Bool())
  val sRvW = Wire(Bool()) // a beat is in SR
  val srReadsW = Wire(Vec(16, Bool())) // the beat in SR takes an operand from this vreg
  val ready = MuxCase(!srcBusy, Seq(
    // END changes the row scalars (row, cols, batch) and resets the sregs at issue: wait until the uop issued last
    // cycle has left SR (its scalar operands are read in S1)
    isEnd -> (!sBusy.asUInt.orR && !red.io.busy && !sRvW),
    (isPass || isEndPass || isFence) -> true.B,
    isLd -> (!ldDo || stage.zipWithIndex.map { case (q, i) => ldK === i.U && q.io.count >= nb && q.io.primed }.reduce(_ || _)),
    isSt -> (!srcBusy && (!stDo || (stCredits >= stBeats && stRecQ.io.enq.ready && wrReqQ.io.enq.ready))),
    isRed -> (!srcBusy && !red.io.busy && !sBusy(dd(2, 0)) && (!isArg || !sBusy(dd(2, 0) + 1.U))),
    isSet -> (!srcBusy && !sBusy(dd(2, 0))),
    isSpecial -> (!srcBusy && pipeEmpty && Mux(isScan, !sBusy(cc(2, 0)), Mux(isRMul, !sBusy(dd(2, 0)), true.B)))
  ))
  val canStart = state === sRun && exActive && !issuing && !specWait
  val memoCand = (isAlu || isExp) && resUni && !dd(4)
  val mIdx = exF.pc(4, 0)
  val ment = memoT(mIdx)
  val mTag = memoV(mIdx) && ment.tag === exF.pc(6, 0)
  def srcAvail(sel: UInt): Bool = Mux(!sel(4), zeroSrc(sel) || !inflW(sel(3, 0)),
    Mux(sel >= 24.U, !sBusy(sel(2, 0)) && !setPend(sel(2, 0)), true.B))
  // a memo hit writes uval at issue: not while the uop in SR (which reads its scalar operands in S1, next cycle)
  // takes an operand from the destination
  val mAvail = sels.zip(uses).map { case (sl, us) => !us || srcAvail(sl) }.reduce(_ && _) && !inflW(dd(3, 0)) &&
    !srReadsW(dd(3, 0))
  val mMatch = sels.zip(uses).zipWithIndex.map { case ((sl, us), o) =>
    !us || scalarOf(sl, zeroSrc(sl), kk) === ment.src(o) }.reduce(_ && _)
  val memoHit = memoCand && mTag && mAvail && mMatch
  val memoWait = memoCand && mTag && !mAvail // a hit is possible once the operands settle
  val pcOv = exF.pc(7)
  val fire = canStart && !pcOv && !exF.skip && ready && !memoWait

  // scalar operand values (row constants are register-stable around END)
  def scalarOf(sel: UInt, zero: Bool, k: UInt): UInt = Mux(zero, 0.U, MuxLookup(sel, 0.U(32.W))(
    (0 until 16).map(i => i.U -> uval(i)) ++ (0 until 4).map(i => (16 + i).U -> imm(i)) ++
      Seq(20.U -> k, 21.U -> rowF, 22.U -> colsF, 23.U -> batchF) ++ (0 until 8).map(i => (24 + i).U -> sregs(i))))

  // beat issued this cycle (S0)
  val s0v = WireDefault(false.B)
  val s0 = Wire(new VxuS1(VL))
  val s0LdK = WireDefault(ldK)
  val c = Wire(new VxuS1(VL))
  c.opc := Mux(isLd, Mux(ldDo, U8(Isa.NPU_U_MOV), 0.U), Mux(isExp, U8(Isa.NPU_U_MOV), Mux(isIota, U8(Isa.NPU_U_ADD),
    Mux(isAlu && knownAlu && !specZero, opc, 0.U))))
  c.wen := writesV
  c.uni := resUni
  c.d := dd(3, 0)
  c.j := Mux(isSt, stJ, 0.U)
  for (o <- 0 until 3) {
    c.sel(o) := sels(o)
    c.vec(o) := uses(o) && vecSrc(sels(o))
    c.zero(o) := zeroSrc(sels(o))
  }
  c.k := kk
  c.ld := isLd && ldDo
  c.iota := isIota
  c.expand := isExp
  c.st := isSt && stDo
  c.red := isRed
  c.redDv := nb =/= 0.U
  c.redLast := beats === 1.U
  c.set := isSet
  c.sIdx := dd(2, 0)
  c.valid := exF.valid
  c.baseF := uintToF32(exF.base, false.B)
  c.memo := memoCand
  c.pc := exF.pc(6, 0)
  s0 := c

  // staging read for LD beats
  val ldDeq = VecInit(stage.map(_.io.deq.bits))(s0LdK)
  when(s0v && s0.ld) {
    for (k <- 0 until 3) when(s0LdK === k.U) { stage(k).io.deq.ready := true.B }
  }

  for (v <- 0 until 16) {
    when(rdy(v) =/= 0.U) { rdy(v) := rdy(v) - 1.U }
    when(rdyAll(v) =/= 0.U) { rdyAll(v) := rdyAll(v) - 1.U }
  }
  val stDeqFire = stData.io.deq.fire
  val stTake = WireDefault(0.U(8.W))
  stCredits := stCredits - stTake + stDeqFire.asUInt

  red.io.start := false.B
  red.io.mode := MuxLookup(opc, 0.U)(Seq(U8(Isa.NPU_U_RMAX) -> 1.U, U8(Isa.NPU_U_RMIN) -> 2.U,
    U8(Isa.NPU_U_RARGMAX) -> 3.U, U8(Isa.NPU_U_RARGMIN) -> 4.U))
  red.io.sIdx := dd(2, 0)
  red.io.base := exF.base
  spec.io.start := false.B
  spec.io.op := Mux(isScan, 0.U, Mux(isSeg, 1.U, 2.U))
  spec.io.srcVec := vecSrc(aa)
  spec.io.srcV := aa(3, 0)
  spec.io.srcScalar := scalarOf(aa, zeroSrc(aa), kk)
  spec.io.d := dd(3, 0)
  spec.io.sIdx := Mux(isScan, cc(2, 0), dd(2, 0))
  spec.io.sVal := sregs(Mux(isScan, cc(2, 0), dd(2, 0)))
  spec.io.nb := nb
  spec.io.valid := exF.valid
  stRecQ.io.enq.valid := false.B
  stRecQ.io.enq.bits.o := stO
  stRecQ.io.enq.bits.cnt := stCnt
  stRecQ.io.enq.bits.single := stSingle
  stRecQ.io.enq.bits.lane := (stCnt - 1.U)(L1 - 1, 0)
  wrReqQ.io.enq.valid := false.B
  wrReqQ.io.enq.bits.o := stO
  wrReqQ.io.enq.bits.addr := stAddr
  wrReqQ.io.enq.bits.bytes := stBytes

  val rowEnd = WireDefault(false.B)
  when(issuing) {
    s0v := true.B
    s0 := cur
    s0.j := cur.j
    s0.redLast := curLeft === 1.U
    s0LdK := curLdK
    cur.j := cur.j + 1.U
    curLeft := curLeft - 1.U
    when(curLeft === 1.U) { issuing := false.B }
  }.elsewhen(canStart && pcOv) {
    err := true.B
    exActive := false.B
  }.elsewhen(canStart && !pcOv && !exF.skip && memoHit) {
    vecElems := vecElems + 256.U
    exF.pc := exF.pc + 1.U
    val d = dd(3, 0)
    written(d) := true.B
    uni(d) := true.B
    vlen(d) := NB.U
    rdy(d) := 0.U
    rdyAll(d) := 0.U
    uval(d) := ment.res
  }.elsewhen(canStart && exF.skip) {
    exF := VxuFlow.step(exF, u, cols)
  }.elsewhen(fire) {
    vecElems := vecElems + 256.U
    when(vlenBad) { err := true.B }
    when(isCtl) {
      exF := VxuFlow.step(exF, u, cols)
    }.otherwise {
      exF.pc := exF.pc + 1.U
    }
    when(beats =/= 0.U) {
      s0v := true.B
      when(beats > 1.U) {
        issuing := true.B
        cur := c
        cur.j := c.j + 1.U
        curLeft := beats - 1.U
        curLdK := ldK
      }
    }
    when(writesV) {
      val d = dd(3, 0)
      written(d) := true.B
      uni(d) := resUni && !isSpecial
      vlen(d) := Mux(resUni && !isSpecial, NB.U, nb)
      when(beats =/= 0.U) {
        rdy(d) := HAZ.U
        rdyAll(d) := HAZ.U +& beats - 1.U
      }
    }
    when(isRed) {
      red.io.start := true.B
      sBusy(dd(2, 0)) := true.B
      when(isArg) { sBusy(dd(2, 0) + 1.U) := true.B }
    }
    when(isSt && stDo) {
      stRecQ.io.enq.valid := true.B
      wrReqQ.io.enq.valid := true.B
      stTake := stBeats
    }
    when(isSpecial) {
      spec.io.start := true.B
      specWait := true.B
    }
    when(isEnd) { rowEnd := true.B }
    when(isFence) { xFence := xFence + 1.U }
  }
  when(specWait && !spec.io.start && !spec.io.busy) { specWait := false.B }

  // END: next row (scalars reset, vregs read as 0 until written)
  when(rowEnd) {
    val lastRow = exR === rowsN - 1.U
    exF := 0.U.asTypeOf(new VxuFlow)
    when(lastRow) {
      exR := 0.U
      exB := exB + 1.U
      rowF := 0.U
      batchF := uintToF32(exB + 1.U, false.B)
      when(exB === batchN - 1.U) { exActive := false.B }
      for (o <- 0 until 2) {
        outBat(o) := outBat(o) + outBs(o)
        outRow(o) := outBat(o) + outBs(o)
      }
    }.otherwise {
      exR := exR + 1.U
      rowF := uintToF32(exR + 1.U, false.B)
      for (o <- 0 until 2) outRow(o) := outRow(o) + sext(outRs(o))
    }
  }

  // --------------------------------------------------------------- VRF ----
  val vrf = Seq.fill(16)(SyncReadMem(NB, Vec(VL, UInt(32.W))))
  val bankOut = Wire(Vec(16, Vec(VL, UInt(32.W))))
  // SR: the VRF banks' outputs are registered next to the macros (bankReg) before the operand select in S1: the
  // dual-port macro's 0.73 ns clock-to-Q, the wire to the operand registers and the 16:1 bank + bypass select did
  // not fit one 1 GHz cycle (P&R v10: reg->reg -0.26 ns, every failing endpoint after a VRF macro).  Producer
  // write-back and consumer operand select both move one cycle later, so HAZ and the S6 / S7 bypasses are unchanged:
  // a bank register misses only the write of the cycle it is loaded in (hit7) and S1's own cycle (hit6).
  val sRv = RegNext(s0v, false.B)
  sRvW := sRv
  val sR = RegNext(s0)
  val sRLd = RegNext(ldDeq)
  for (v <- 0 until 16)
    srReadsW(v) := sRv && (0 until 3).map(o => !sR.sel(o)(4) && !sR.zero(o) && sR.sel(o)(3, 0) === v.U).reduce(_ || _)
  val s1v = RegNext(sRv, false.B)
  val s1 = RegNext(sR)
  val s1Ld = RegNext(sRLd)

  // S2..S6 control (only beats that produce a vector/uniform result)
  val s2v = RegNext(s1v && s1.wen, false.B)
  val wb2 = Reg(new VxuWb(VL))
  val v3 = RegNext(s2v, false.B)
  val v4 = RegNext(v3, false.B)
  val v5 = RegNext(v4, false.B)
  val v6 = RegNext(v5, false.B)
  val wb3 = RegEnable(wb2, s2v)
  val wb4 = RegEnable(wb3, v3)
  val wb5 = RegEnable(wb4, v4)
  val wb6 = RegEnable(wb5, v5)
  val s2st = RegInit(false.B) // store / reduction beat held in S2 (see stData below)
  val s2redV = RegInit(false.B)
  pipeEmpty := !sRv && !s1v && !s2v && !v3 && !v4 && !v5 && !v6 && !s2st && !s2redV
  val aluOut = alu.io.out

  val renV = Wire(Vec(16, Bool()))
  for (v <- 0 until 16) {
    val raddr = Mux(spec.io.busy, spec.io.rdAddr, s0.j)
    // a bank is read only for an issuing uop that takes an operand from it, or for the speculative unit: with the
    // read always enabled the 16 banks' SRAMs were accessed every cycle (gate-level SAIF of the SoC: 0.50 of its
    // 0.66 W at 1 GHz, VRF macros enabled 100 % of the time while the VXU had nothing to do)
    val ren = (spec.io.busy && spec.io.rdV === v.U) ||
      (!spec.io.busy && s0v && (0 until 3).map(o => s0.vec(o) && s0.sel(o)(3, 0) === v.U).reduce(_ || _))
    bankOut(v) := vrf(v).read(raddr, ren)
    renV(v) := ren
    val wPipe = v6 && !wb6.uni && wb6.d === v.U
    val wSpec = spec.io.wrEn && spec.io.wrV === v.U
    when(wPipe || wSpec) {
      vrf(v).write(Mux(wSpec, spec.io.wrAddr, wb6.j), Mux(wSpec, spec.io.wrData, aluOut))
    }
  }
  when(v6 && wb6.uni) { uval(wb6.d) := aluOut(0) }
  when(v6 && wb6.memo) {
    memoV(wb6.pc(4, 0)) := true.B
    memoT(wb6.pc(4, 0)).tag := wb6.pc
    memoT(wb6.pc(4, 0)).src := wb6.src
    memoT(wb6.pc(4, 0)).res := aluOut(0)
  }
  val bankReg = VecInit((0 until 16).map(v => RegEnable(bankOut(v), RegNext(renV(v), false.B))))
  for (v <- 0 until 16) {
    inflW(v) := (sRv && sR.wen && sR.d === v.U) || (s1v && s1.wen && s1.d === v.U) || (s2v && wb2.d === v.U) || (v3 && wb3.d === v.U) ||
      (v4 && wb4.d === v.U) || (v5 && wb5.d === v.U) || (v6 && wb6.d === v.U)
  }
  for (i <- 0 until 8) setPend(i) := (sRv && sR.set && sR.sIdx === i.U) || (s1v && s1.set && s1.sIdx === i.U)
  spec.io.rdData := bankReg(RegNext(RegNext(spec.io.rdV)))

  // ---------------------------------------------------- S1: operands ------
  // bypass: results in S6 (being written) and S7 (written last cycle) override
  // the VRF read / the uniform-value register
  val v7 = RegNext(v6, false.B)
  val wb7 = RegEnable(wb6, v6)
  val out7 = RegEnable(aluOut, v6)
  val opv = (0 until 3).map { o =>
    val sel = s1.sel(o)(3, 0)
    val sc = scalarOf(s1.sel(o), s1.zero(o), s1.k)
    val uHit6 = v6 && wb6.uni && wb6.d === sel && !s1.sel(o)(4) && !s1.zero(o)
    val scB = Mux(uHit6, aluOut(0), sc)
    val hit6 = v6 && !wb6.uni && wb6.d === sel && wb6.j === s1.j
    val hit7 = v7 && !wb7.uni && wb7.d === sel && wb7.j === s1.j
    val vv = Mux(hit6, aluOut, Mux(hit7, out7, bankReg(sel)))
    Mux(s1.vec(o), vv, VecInit(Seq.fill(VL)(scB)))
  }
  val laneIdxF = VecInit((0 until VL).map(l => uintToF32(Cat(s1.j, l.U(L1.W)), false.B)))
  // EXPAND32 only needs lanes 0..7 of beat 0: latch them (in-place safe)
  val expLatch = Reg(Vec(8, UInt(32.W)))
  val expSrc = Mux(s1.j === 0.U, VecInit(opv(0).take(8)), expLatch)
  when(s1v && s1.expand && s1.j === 0.U) { expLatch := VecInit(opv(0).take(8)) }
  val expA = VecInit((0 until VL).map(l => expSrc((Cat(s1.j, l.U(L1.W)) >> 5)(2, 0))))
  val opA = Mux(s1.ld, s1Ld, Mux(s1.iota, VecInit(Seq.fill(VL)(s1.baseF)), Mux(s1.expand, expA, opv(0))))
  val opB = Mux(s1.iota, laneIdxF, opv(1))
  val opC = opv(2)

  val aluIn = Reg(new VxuAluIn(VL))
  when(s1v && s1.wen) {
    aluIn.opc := s1.opc
    aluIn.dt2 := dt2
    aluIn.a := opA
    aluIn.b := opB
    aluIn.c := opC
    wb2.uni := s1.uni
    wb2.d := s1.d
    wb2.j := s1.j
    wb2.memo := s1.memo && s1.uni
    wb2.pc := s1.pc
    for (o <- 0 until 3) wb2.src(o) := opv(o)(0)
  }
  alu.io.in.valid := s2v
  alu.io.in.bits := aluIn

  // S2 for stores and reductions: operand A (a dual-port VRF macro read, 0.74 ns, + the bank / bypass mux) is
  // registered before it is written into the store FIFO's SRAM or recoded by the reduction tree (P&R v9: both were
  // 0.15 ns over at 1 GHz).  The store record is queued at issue and the drain waits for its data, so fences and
  // the idle check still cover a beat held here; a reduction is covered by red.io.busy.
  s2st := s1v && s1.st
  s2redV := s1v && s1.red
  val s2a = RegEnable(opA, s1v && (s1.st || s1.red))
  val s2j = RegEnable(s1.j, s1v && s1.red)
  val s2valid = RegEnable(s1.valid, s1v && s1.red)
  val s2dv = RegEnable(s1.redDv, s1v && s1.red)
  val s2last = RegEnable(s1.redLast, s1v && s1.red)
  stData.io.enq.valid := s2st
  stData.io.enq.bits := s2a

  red.io.in.valid := s2redV
  red.io.in.bits.j := s2j
  red.io.in.bits.valid := s2valid
  red.io.in.bits.dv := s2dv
  red.io.in.bits.last := s2last
  red.io.in.bits.data := s2a
  red.io.sregs := sregs

  // scalar register writes (row reset last: it wins)
  when(s1v && s1.set) { sregs(s1.sIdx) := opA(0) }
  when(red.io.wr0.valid) {
    sregs(red.io.wr0.bits.idx) := red.io.wr0.bits.data
    sBusy(red.io.wr0.bits.idx) := false.B
  }
  when(red.io.wr1.valid) {
    sregs(red.io.wr1.bits.idx) := red.io.wr1.bits.data
    sBusy(red.io.wr1.bits.idx) := false.B
  }
  when(spec.io.sWr.valid) { sregs(spec.io.sWr.bits.idx) := spec.io.sWr.bits.data }
  when(rowEnd) {
    sregs.foreach(_ := 0.U)
    written.foreach(_ := false.B)
  }

  // ------------------------------------------------------------- finish ----
  when(state === sRun && !exActive) { state := sDrain }
  val allIdle = !exActive && !wkActive && !opn.asUInt.orR && outst.map(_ === 0.U).reduce(_ && _) && pipeEmpty && !issuing && !red.io.busy && !spec.io.busy && !specWait &&
    conv.map(_.io.idle).reduce(_ && _) && stage.map(_.io.count === 0.U).reduce(_ && _) &&
    stData.io.count === 0.U && !stRecQ.io.deq.valid && !wrReqQ.io.deq.valid && drain.io.idle
  when(state === sDrain && allIdle) {
    io.done := true.B
    state := sIdle
  }
  // program-cache flush, after every fill (last connect wins): a program cached under one address space must never
  // hit under another, where the same virtual address holds other data (suspected cause of PyTorch kernels going
  // wrong on the FPGA SoC after other NPU processes had run)
  when(progFlush) { progValid.foreach(_ := false.B) }
}
