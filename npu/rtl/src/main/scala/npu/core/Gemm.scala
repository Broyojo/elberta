package npu

import chisel3._
import chisel3.util._

/** GEMM engine with the MXU.
  *
  * Loop nest (identical in the B prefetcher and the compute sequencer):
  *   for b < batch; for mBlock (mres*mt resident rows); for nGroup (nt*fmaLat cols);
  *     for chunk (512 B of every B row)  -> compute ; epilogue(nGroup)
  * A rows (+ SA) of the resident block are loaded once per (b, mBlock); every
  * B chunk is reused by all resident m-tiles.  Each cycle the MXU processes
  * one (m-tile t, n-subtile s, k-block j) triple on mt x nt lanes:
  *   int:  dot = sum_{32} a*b (exact) ; acc = fma(float(dot), sa*sb, acc)
  *   fp:   acc = fma(a_k, b_k, acc)
  * The fp32 FMA is pipelined fmaLat deep; the (t, s) rotation guarantees an
  * accumulator is not touched again before its previous update retired.
  * Semantics are bit-exact with npu/func/npusim.cpp.
  *
  * DMA ports: rd0 = A rows, rd1 = SA rows, rd2 = B chunks, rd3 = SB chunks,
  *            rd4 = epilogue (bias, C for beta accumulation); wr0 = C rows.
  */
class GemmEngine(np: NpuParams) extends Module {
  val io = IO(new EngineIO(5, 1))
  EngineIO.idle(io)

  val MT = np.mt
  val NT = np.nt
  val P = np.fmaLat
  val R = np.mres
  val NG = NT * P
  val MR = R * MT
  val AW = np.abufBytes / 64        // A words (64 B) per row
  val SAW = np.abufBytes / 32 * 4 / 64 // SA words per row (fp32 scales worst case)
  val CHB = 512                      // B chunk bytes per row
  val CHW = CHB / 64
  val NS = np.bSlots
  val SLB = log2Ceil(NS)
  val E = NT min 16          // epilogue columns per cycle (<= 64 B of fp32 output)
  val G = NT / E             // epilogue steps per n-subtile
  require(NT % E == 0)
  require(isPow2(P) && isPow2(NT) && isPow2(MT) && isPow2(R))

  // ------------------------------------------------------- descriptor ----
  val d = Reg(new EngineCmd)
  val s0 = d.s(0)
  val fl = NPU_D.flags(s0)
  val xx = NPU_D.x(s0)
  val dtA = xx(3, 0)
  val dtB = xx(7, 4)
  val dtC = xx(11, 8)
  val dtS0 = xx(15, 12)
  val dtS = Mux(dtS0 === Isa.NPU_DT_NONE.U, Isa.NPU_DT_F16.U, dtS0)
  val M = d.s(2)
  val N = d.s(3)
  val K = d.s(4)
  val BATCH = Mux(d.s(5) === 0.U, 1.U, d.s(5))
  val aA = d.addr(6); val aSA = d.addr(8); val aB = d.addr(10); val aSB = d.addr(12); val aC = d.addr(14)
  val lda = d.s(16); val ldb = d.s(17); val ldc = d.s(18); val ldsa = d.s(19); val ldsb = d.s(20)
  val bsA = d.s(21); val bsB = d.s(22); val bsC = d.s(23); val bsSA = d.s(24); val bsSB = d.s(25)
  val aBias = d.addr(26)
  val alpha = d.s(28); val beta = d.s(29)
  val BDIV = Mux(d.s(30) === 0.U, 1.U, d.s(30))
  val kn = fl(0)
  val accum = fl(1)
  val sbRow = fl(2)
  val saRow = fl(3)
  val intMode = dtA === Isa.NPU_DT_I8.U
  val bI4 = dtB === Isa.NPU_DT_I4.U
  def esh(dt: UInt): UInt = Mux(dt === Isa.NPU_DT_F32.U, 2.U, Mux(dt === Isa.NPU_DT_I8.U, 0.U, 1.U)) // log2 bytes
  val shA = esh(dtA)
  val shB = esh(dtB)
  val shC = esh(dtC)
  val shS = esh(dtS)
  // elements per chunk: I4 1024, I8 512, 16-bit 256, F32 128
  val epcLog = Mux(bI4, 10.U, 9.U - shB)
  val epc = 1.U << epcLog
  val bpc = epc >> 5
  val nChunks = (K + epc - 1.U) >> epcLog
  val nBlk = (K + 31.U) >> 5
  val rowBytesB = Mux(bI4, (K + 1.U) >> 1, K << shB)
  val hasSA = aSA =/= 0.U
  val hasSB = aSB =/= 0.U
  val km = fl(6)                     // A stored K x M (NPU_GF_A_KM): float A, no SA
  val aVec = fl(4)                   // alpha per batch from the vector at slots 26,27
  val bVec = fl(5)                   // beta per batch from that vector
  val sVec = aVec || bVec
  val sStride = Mux(d.s(31) === 0.U, 4.U, d.s(31))
  val hasBias = aBias =/= 0.U && !sVec

  val sIdle :: sRun :: sDone :: Nil = Enum(3)
  val state = RegInit(sIdle)
  val err = RegInit(false.B)
  io.error := err
  io.done := false.B
  io.cmd.ready := state === sIdle
  val macs = RegInit(0.U(64.W))
  io.macs := macs
  io.vecElems := 0.U

  // validity of the descriptor
  val cmdS0 = io.cmd.bits.s(0)
  val cx = NPU_D.x(cmdS0)
  val cDtA = cx(3, 0); val cDtB = cx(7, 4); val cDtC = cx(11, 8); val cDtS = cx(15, 12)
  def isFp(dt: UInt) = dt === Isa.NPU_DT_F32.U || dt === Isa.NPU_DT_BF16.U || dt === Isa.NPU_DT_F16.U
  val cInt = cDtA === Isa.NPU_DT_I8.U
  val cKm = NPU_D.flags(cmdS0)(6)
  val cOk = Mux(cInt, cDtB === Isa.NPU_DT_I8.U || cDtB === Isa.NPU_DT_I4.U, isFp(cDtA) && isFp(cDtB)) &&
    isFp(cDtC) && (isFp(cDtS) || cDtS === Isa.NPU_DT_NONE.U) &&
    ((io.cmd.bits.s(4) << esh(cDtA)) <= np.abufBytes.U) && io.cmd.bits.s(4) =/= 0.U &&
    !(cKm && (cInt || io.cmd.bits.addr(8) =/= 0.U))  // A_KM: float A without scales
  val empty = io.cmd.bits.s(2) === 0.U || io.cmd.bits.s(3) === 0.U
  when(io.cmd.fire) {
    d := io.cmd.bits
    err := !cOk
    state := Mux(!cOk || empty, sDone, sRun)
  }
  when(state === sDone) {
    io.done := true.B
    state := sIdle
  }

  // ------------------------------------------------------------ buffers --
  val aBank = Seq.fill(MR)(SyncReadMem(AW, Vec(64, UInt(8.W))))
  val saBank = Seq.fill(MR)(SyncReadMem(SAW, Vec(64, UInt(8.W))))
  val bBank = Seq.fill(NG)(new ByteBank(NS * CHW))
  val sbBank = Seq.fill(NG)(SyncReadMem(NS * 2, Vec(64, UInt(8.W)))) // NS slots x 2 words (<= 32 fp32 scales)

  // ------------------------------------------------------- loop helper ---
  class Loop extends Bundle {
    val b = UInt(32.W)
    val gb = UInt(32.W)
    val bd = UInt(32.W)   // b mod bdiv
    val m = UInt(32.W)    // mBlock base row
    val n = UInt(32.W)    // nGroup base col
    val c = UInt(32.W)    // chunk
  }
  def loopInit(l: Loop): Unit = { l.b := 0.U; l.gb := 0.U; l.bd := 0.U; l.m := 0.U; l.n := 0.U; l.c := 0.U }
  /** advance chunk -> nGroup -> mBlock -> batch; returns (endOfNGroup, endOfAll) */
  def loopNext(l: Loop): (Bool, Bool) = {
    val lastC = l.c === nChunks - 1.U
    val lastN = l.n + NG.U >= N
    val lastM = l.m + MR.U >= M
    val lastB = l.b === BATCH - 1.U
    l.c := l.c + 1.U
    when(lastC) {
      l.c := 0.U
      l.n := l.n + NG.U
      when(lastN) {
        l.n := 0.U
        l.m := l.m + MR.U
        when(lastM) {
          l.m := 0.U
          l.b := l.b + 1.U
          val bdLast = l.bd === BDIV - 1.U
          l.bd := Mux(bdLast, 0.U, l.bd + 1.U)
          when(bdLast) { l.gb := l.gb + 1.U }
        }
      }
    }
    (lastC, lastC && lastN && lastM && lastB)
  }

  // ------------------------------------------------- address arithmetic --
  // A DMA request address is base(loop indices) + row * stride.  The row term
  // is accumulated with one add per request.  The base needs 32x32 products of
  // loop indices and strides; it goes through BASE_LAT registers (which
  // retiming spreads into the multipliers) and a request waits until its base
  // has been stable that long: a few idle cycles after each loop step, never
  // per request.  The descriptor epoch is part of every key.
  val BASE_LAT = 3
  val epoch = RegInit(false.B)
  when(io.cmd.fire) { epoch := !epoch }
  def slowBase(v: UInt, deps: UInt*): (UInt, Bool) = {
    val key = Cat(deps :+ epoch.asUInt)
    val changed = key =/= RegNext(key)
    val cnt = RegInit(0.U(2.W))
    cnt := Mux(changed, 0.U, Mux(cnt === (BASE_LAT - 1).U, cnt, cnt + 1.U))
    (ShiftRegister(v, BASE_LAT), !changed && cnt === (BASE_LAT - 1).U)
  }

  // ===================================================== B/SB prefetcher ==
  val pf = Reg(new Loop)
  val pfActive = RegInit(false.B)
  val slotFull = RegInit(VecInit(Seq.fill(NS)(false.B)))
  val slotIssued = RegInit(VecInit(Seq.fill(NS)(false.B)))
  val pfSlot = RegInit(0.U(SLB.W))
  val pfRow = RegInit(0.U(32.W))   // NK: row index in group;  KN: k index in chunk
  val pfSbRow = RegInit(0.U(32.W))
  val pfIssuedB = RegInit(false.B) // all B requests of the slot issued
  val pfIssuedSB = RegInit(false.B)
  val pfPendBeats = RegInit(0.U(32.W)) // beats still to arrive for this slot (B + SB)
  val pfNcols = Mux(N - pf.n > NG.U, NG.U, N - pf.n)
  val pfKlo = pf.c << epcLog
  val pfKcnt = Mux(K - pfKlo > epc, epc, K - pfKlo)
  val needSB = intMode && hasSB
  // metadata for routing response beats
  class BMeta extends Bundle { val row = UInt(16.W); val beats = UInt(8.W); val slot = UInt(SLB.W) }
  // one entry per B request in flight: a K x N operand (attention P.V over the V cache) is one short request per
  // K row, so 16 entries capped it at 16 rows per memory latency (~0.36 rows/cycle at 44 cycles, 0.1 at 150), 64 at
  // 0.57 rows/cycle at 112 cycles (one-line rows: int4, or a 32-column n-group)
  val bMetaQ = Module(new Queue(new BMeta, (np.dmaReadSlots max 16) min 128))
  val sbMetaQ = Module(new Queue(new BMeta, 16))
  bMetaQ.io.enq.valid := false.B
  bMetaQ.io.enq.bits := DontCare
  sbMetaQ.io.enq.valid := false.B
  sbMetaQ.io.enq.bits := DontCare

  val gbB = pf.gb
  // B request
  val bReqBytesNK = Mux(rowBytesB - (pf.c << 9) > CHB.U, CHB.U, rowBytesB - (pf.c << 9))
  // NK: row pf.n + pfRow, byte offset of the chunk;  KN: row pfKlo + pfRow, column offset pf.n
  val (bBase, bBaseOk) = slowBase(aB + gbB * bsB + Mux(kn, pfKlo, pf.n) * ldb + Mux(kn, Mux(bI4, pf.n >> 1, pf.n << shB), pf.c << 9),
    pf.gb, pf.n, pf.c)
  val bRowOff = RegInit(0.U(64.W))  // pfRow * ldb
  val bReqBytesKN = Mux(bI4, (pfNcols + 1.U) >> 1, pfNcols << shB)  // int4 rows: two columns per byte
  val bRowsToIssue = Mux(kn, pfKcnt, pfNcols)
  val canPf = state === sRun && pfActive && !slotFull(pfSlot) && !slotIssued(pfSlot)
  io.rd(2).req.valid := canPf && !pfIssuedB && bMetaQ.io.enq.ready && bBaseOk
  io.rd(2).req.bits.addr := bBase + bRowOff
  io.rd(2).req.bits.bytes := Mux(kn, bReqBytesKN, bReqBytesNK)
  val bBeats = (Mux(kn, bReqBytesKN, bReqBytesNK) + 63.U) >> 6
  when(io.rd(2).req.fire) {
    bMetaQ.io.enq.valid := true.B
    bMetaQ.io.enq.bits.row := pfRow
    bMetaQ.io.enq.bits.beats := bBeats
    bMetaQ.io.enq.bits.slot := pfSlot
    pfRow := pfRow + 1.U
    bRowOff := bRowOff + ldb
    when(pfRow === bRowsToIssue - 1.U) { pfIssuedB := true.B }
  }
  // SB request (one per column row)
  val sbFirstBlk = pf.c << (epcLog - 5.U)  // pf.c * bpc
  val sbNb = Mux(nBlk - sbFirstBlk > bpc, bpc, nBlk - sbFirstBlk)
  val sbBytes = Mux(sbRow, 1.U << shS, sbNb << shS)
  val (sbBase, sbBaseOk) = slowBase(aSB + gbB * bsSB + pf.n * ldsb + Mux(sbRow, 0.U, sbFirstBlk << shS), pf.gb, pf.n, pf.c)
  val sbRowOff = RegInit(0.U(64.W))  // pfSbRow * ldsb
  io.rd(3).req.valid := canPf && needSB && !pfIssuedSB && sbMetaQ.io.enq.ready && sbBaseOk
  io.rd(3).req.bits.addr := sbBase + sbRowOff
  io.rd(3).req.bits.bytes := sbBytes
  when(io.rd(3).req.fire) {
    sbMetaQ.io.enq.valid := true.B
    sbMetaQ.io.enq.bits.row := pfSbRow
    sbMetaQ.io.enq.bits.beats := (sbBytes + 63.U) >> 6
    sbMetaQ.io.enq.bits.slot := pfSlot
    pfSbRow := pfSbRow + 1.U
    sbRowOff := sbRowOff + ldsb
    when(pfSbRow === pfNcols - 1.U) { pfIssuedSB := true.B }
  }
  // beats arriving / leaving for the current prefetch slot
  val bBeatIdx = RegInit(0.U(8.W))
  val sbBeatIdx = RegInit(0.U(8.W))
  val reqBeats = Mux(io.rd(2).req.fire, bBeats, 0.U) + Mux(io.rd(3).req.fire, (sbBytes + 63.U) >> 6, 0.U)
  // Slot completion is tracked per slot: count requested beats and received beats.
  val slotBeatsReq = RegInit(VecInit(Seq.fill(NS)(0.U(32.W))))
  val slotBeatsGot = RegInit(VecInit(Seq.fill(NS)(0.U(32.W))))
  when(io.rd(2).req.fire || io.rd(3).req.fire) { slotBeatsReq(pfSlot) := slotBeatsReq(pfSlot) + reqBeats }
  // B beat routing
  bMetaQ.io.deq.ready := false.B
  io.rd(2).resp.ready := bMetaQ.io.deq.valid
  val bm = bMetaQ.io.deq.bits
  when(io.rd(2).resp.fire) {
    val beat = io.rd(2).resp.bits.data
    val bytes = VecInit((0 until 64).map(i => beat(8 * i + 7, 8 * i)))
    when(!kn) {
      for (i <- 0 until NG) {
        when(bm.row === i.U) { bBank(i).write((bm.slot << log2Ceil(CHW)) +& bBeatIdx, bytes) }
      }
    }.otherwise {
      // KN: row k arrives as beats of column elements (en = 2^shN nibbles each, int4 two per byte, low nibble
      // first); column i's element goes to nibble k*en of its bank's chunk.  The write is element aligned, so
      // each bank takes its column's element replicated across the word and a nibble mask picks the slot.
      val shN = Mux(bI4, 0.U, shB +& 1.U)(1, 0)  // log2 nibbles per element
      val nibs = VecInit((0 until 128).map(j => beat(4 * j + 3, 4 * j)))
      val kNib = bm.row << shN
      val word = (bm.slot << log2Ceil(CHW)) +& (kNib >> 7)
      val off = kNib(6, 0)
      val mask = (0 until 128).map(j => (j.U >= off) && (j.U < off +& (1.U << shN)))
      for (i <- 0 until NG) {
        val inBeat = VecInit((0 to 3).map(sh => (((i << sh) >> 7).U === bBeatIdx)))(shN)
        val elem = VecInit((0 until 8).map(t => VecInit((0 to 3).map(sh => nibs(((i << sh) + t % (1 << sh)) % 128)))(shN)))
        val data = VecInit((0 until 128).map(j => elem(j % 8)))
        when(inBeat && i.U < pfNcolsAt(bm)) { bBank(i).writeNibbles(word, data, mask) }
      }
    }
    bBeatIdx := bBeatIdx + 1.U
    when(bBeatIdx === bm.beats - 1.U) { bBeatIdx := 0.U; bMetaQ.io.deq.ready := true.B }
  }
  def pfNcolsAt(m: BMeta): UInt = NG.U // columns beyond N are never read back; write them harmlessly
  // SB beat routing
  sbMetaQ.io.deq.ready := false.B
  io.rd(3).resp.ready := sbMetaQ.io.deq.valid
  val sm = sbMetaQ.io.deq.bits
  when(io.rd(3).resp.fire) {
    val beat = io.rd(3).resp.bits.data
    val bytes = VecInit((0 until 64).map(i => beat(8 * i + 7, 8 * i)))
    for (i <- 0 until NG) { when(sm.row === i.U) { sbBank(i).write((sm.slot << 1) +& sbBeatIdx, bytes) } }
    sbBeatIdx := sbBeatIdx + 1.U
    when(sbBeatIdx === sm.beats - 1.U) { sbBeatIdx := 0.U; sbMetaQ.io.deq.ready := true.B }
  }
  for (sl <- 0 until NS) {
    val inc = (io.rd(2).resp.fire && bm.slot === sl.U).asUInt +& (io.rd(3).resp.fire && sm.slot === sl.U).asUInt
    when(inc =/= 0.U) { slotBeatsGot(sl) := slotBeatsGot(sl) + inc }
  }
  // slot issue completion -> advance the prefetch loop
  val pfAllIssued = pfIssuedB && (pfIssuedSB || !needSB)
  when(state === sRun && pfActive && pfAllIssued) {
    slotIssued(pfSlot) := true.B
    pfIssuedB := false.B
    pfIssuedSB := false.B
    pfRow := 0.U
    pfSbRow := 0.U
    bRowOff := 0.U
    sbRowOff := 0.U
    pfSlot := pfSlot + 1.U
    val (_, endAll) = loopNext(pf)
    when(endAll) { pfActive := false.B }
  }
  for (sl <- 0 until NS) {
    when(slotIssued(sl) && slotBeatsGot(sl) === slotBeatsReq(sl)) {
      slotFull(sl) := true.B
      slotIssued(sl) := false.B
    }
  }

  // ========================================================= A loader ====
  val cl = Reg(new Loop)            // compute loop position
  val aLoaded = RegInit(false.B)
  val aRowReq = RegInit(0.U(16.W))
  val saRowReq = RegInit(0.U(16.W))
  val aRowsRes = Mux(M - cl.m > MR.U, MR.U, M - cl.m)
  val aBeatsWanted = RegInit(0.U(32.W))
  val aBeatsGot = RegInit(0.U(32.W))
  val aLoading = RegInit(false.B)
  val aRowBytes = K << shA
  val saBytes = Mux(saRow, 1.U << shS, nBlk << shS)
  class AMeta extends Bundle { val row = UInt(16.W); val beats = UInt(16.W) }
  // one entry per A / SA row request in flight: a whole resident block (MR rows), so that loading it takes about one
  // memory latency rather than one per 8 rows (a DeltaNet update's A rows are 4-16 bytes, one request each)
  val aMetaQ = Module(new Queue(new AMeta, MR max 8))
  val saMetaQ = Module(new Queue(new AMeta, MR max 8))
  aMetaQ.io.enq.valid := false.B
  aMetaQ.io.enq.bits := DontCare
  saMetaQ.io.enq.valid := false.B
  saMetaQ.io.enq.bits := DontCare
  val (aBase, aBaseOk) = slowBase(aA + cl.b * bsA + Mux(km, cl.m << shA, cl.m * lda), cl.b, cl.m)
  // A prefetch: the next mBlock's rows (same batch, no SA) load during the epilogue of this mBlock's last column
  // group, when the compute no longer reads the A banks; the block switch then goes straight to its compute
  val aPf = RegInit(false.B)
  val aPfX = RegInit(false.B)        // the prefetch is the next batch's first mBlock (cross-batch, below)
  val aPfM = cl.m + MR.U
  val aBatchBase = RegEnable(aBase, aBaseOk && cl.m === 0.U)  // A base of this batch's first mBlock
  val aPfRows = Mux(aPfX, Mux(M > MR.U, MR.U, M), Mux(M - aPfM > MR.U, MR.U, M - aPfM))
  val aPfBase = RegNext(Mux(aPfX, aBatchBase + bsA, aBase + Mux(km, MR.U << shA, lda << log2Ceil(MR))))  // A_KM: MR elements on
  // (aPfBase is registered: valid once aPfX, set when the prefetch starts, has been stable for a cycle)
  val aPfBaseOk = aBaseOk && RegNext(aBaseOk, false.B) && RegNext(aPfX, false.B) === aPfX
  val aRowsL = Mux(aPf, aPfRows, aRowsRes)       // rows of the A block being loaded
  val (saBase, saBaseOk) = slowBase(aSA + cl.b * bsSA + cl.m * ldsa, cl.b, cl.m)
  val aRowOff = RegInit(0.U(64.W))   // aRowReq * lda
  val saRowOff = RegInit(0.U(64.W))  // saRowReq * ldsa
  // A_KM: one request per k for the block's rows (M contiguous elements); a beat carries 64 >> shA elements of
  // consecutive rows, each written into its row bank at word k >> (6 - shA) under a byte mask (below)
  val aReqN = Mux(km, K, aRowsL)
  val aReqBytes = Mux(km, aRowsL << shA, aRowBytes)
  val aReqBeats = (aReqBytes + 63.U) >> 6
  io.rd(0).req.valid := aLoading && aRowReq < aReqN && aMetaQ.io.enq.ready && Mux(aPf, aPfBaseOk, aBaseOk)
  io.rd(0).req.bits.addr := Mux(aPf, aPfBase, aBase) + aRowOff
  io.rd(0).req.bits.bytes := aReqBytes
  when(io.rd(0).req.fire) {
    aRowReq := aRowReq + 1.U
    aRowOff := aRowOff + lda
    aMetaQ.io.enq.valid := true.B
    aMetaQ.io.enq.bits.row := aRowReq
    aMetaQ.io.enq.bits.beats := aReqBeats
  }
  val saNeeded = intMode && hasSA
  io.rd(1).req.valid := aLoading && saNeeded && saRowReq < aRowsRes && saMetaQ.io.enq.ready && saBaseOk
  io.rd(1).req.bits.addr := saBase + saRowOff
  io.rd(1).req.bits.bytes := saBytes
  when(io.rd(1).req.fire) {
    saRowReq := saRowReq + 1.U
    saRowOff := saRowOff + ldsa
    saMetaQ.io.enq.valid := true.B
    saMetaQ.io.enq.bits.row := saRowReq
    saMetaQ.io.enq.bits.beats := (saBytes + 63.U) >> 6
  }
  val aBeat = RegInit(0.U(16.W))
  aMetaQ.io.deq.ready := false.B
  io.rd(0).resp.ready := aMetaQ.io.deq.valid
  when(io.rd(0).resp.fire) {
    val bytes = VecInit((0 until 64).map(i => io.rd(0).resp.bits.data(8 * i + 7, 8 * i)))
    val kIdx = aMetaQ.io.deq.bits.row
    val f32 = shA === 2.U
    val kWord = Mux(f32, kIdx >> 4, kIdx >> 5)
    for (i <- 0 until MR) {  // one (masked) write port per row bank in both layouts
      val kmHit = Mux(f32, aBeat === (i / 16).U, aBeat === (i / 32).U)
      val kmData = VecInit((0 until 64).map(j => Mux(f32, bytes((i % 16) * 4 + j % 4), bytes((i % 32) * 2 + j % 2))))
      val kmMask = (0 until 64).map(j => Mux(f32, (j / 4).U === kIdx(3, 0), (j / 2).U === kIdx(4, 0)))
      when(Mux(km, kmHit, kIdx === i.U)) {
        aBank(i).write(Mux(km, kWord, aBeat), Mux(km, kmData, bytes), kmMask.map(m => !km || m))
      }
    }
    aBeat := aBeat + 1.U
    when(aBeat === aMetaQ.io.deq.bits.beats - 1.U) { aBeat := 0.U; aMetaQ.io.deq.ready := true.B }
  }
  val saBeat = RegInit(0.U(16.W))
  saMetaQ.io.deq.ready := false.B
  io.rd(1).resp.ready := saMetaQ.io.deq.valid
  when(io.rd(1).resp.fire) {
    val bytes = VecInit((0 until 64).map(i => io.rd(1).resp.bits.data(8 * i + 7, 8 * i)))
    for (i <- 0 until MR) { when(saMetaQ.io.deq.bits.row === i.U) { saBank(i).write(saBeat, bytes) } }
    saBeat := saBeat + 1.U
    when(saBeat === saMetaQ.io.deq.bits.beats - 1.U) { saBeat := 0.U; saMetaQ.io.deq.ready := true.B }
  }
  val aRowsResN = aRowsL(log2Ceil(MR + 1) - 1, 0)  // <= MR rows: keeps these products small
  val aBeatsAll = Mux(km, K * aReqBeats, aRowsResN * ((aRowBytes + 63.U) >> 6)) +
    Mux(saNeeded, aRowsResN * ((saBytes + 63.U) >> 6), 0.U)
  when(io.rd(0).resp.fire || io.rd(1).resp.fire) {
    aBeatsGot := aBeatsGot + io.rd(0).resp.fire.asUInt + io.rd(1).resp.fire.asUInt
  }
  when(aLoading && aRowReq === aReqN && (saRowReq === aRowsL || !saNeeded) && aBeatsGot === aBeatsAll) {
    aLoading := false.B
    aLoaded := true.B
  }

  // ===================================================== compute issue ===
  val cSlot = RegInit(0.U(SLB.W))
  val cJ = RegInit(0.U(32.W))      // local block (int) or element (fp) index in chunk
  val cT = RegInit(0.U(log2Ceil(R max 2).W))
  val cS = RegInit(0.U(log2Ceil(P max 2).W))
  val cNcols = Mux(N - cl.n > NG.U, NG.U, N - cl.n)
  val cKlo = cl.c << epcLog
  val cKcnt = Mux(K - cKlo > epc, epc, K - cKlo)
  val cItems = Mux(intMode, (cKcnt + 31.U) >> 5, cKcnt) // issue steps in this chunk
  val cTiles = (aRowsRes + (MT - 1).U) >> log2Ceil(MT)
  // column groups issued per (k, row tile): those holding columns below N, but at least ceil(P / cTiles) so an
  // accumulator (t, s) is not updated again within the FMA latency (cTiles x groups >= P).  Narrow-N GEMMs with
  // several row tiles (e.g. the DeltaNet chunk's dot products over 4 pairs per batch entry) no longer issue P - 1
  // empty column groups per k; groups past N are never read by the epilogue.  Combinational: a registered copy is a
  // cycle stale when a new column group starts, and cS could then wrap past it.
  val needS = (cNcols + (NT - 1).U) >> log2Ceil(NT)
  val sActive = PriorityMux((1 to P).map(k => ((k.U * cTiles >= P.U) && (k.U >= needS), k.U)) :+ (true.B, P.U))
  val sLast = (sActive - 1.U)(log2Ceil(P max 2) - 1, 0)
  val sCompute :: sDrain :: sEpi :: sNextA :: Nil = Enum(4)
  val cstate = RegInit(sNextA)
  val drainCnt = RegInit(0.U(8.W))
  val startRun = io.cmd.fire && cOk && !empty
  when(startRun) {
    loopInit(cl)
    loopInit(pf)
    pfActive := true.B
    pfSlot := 0.U
    cSlot := 0.U
    slotFull.foreach(_ := false.B)
    slotIssued.foreach(_ := false.B)
    slotBeatsReq.foreach(_ := 0.U)
    slotBeatsGot.foreach(_ := 0.U)
    pfIssuedB := false.B; pfIssuedSB := false.B; pfRow := 0.U; pfSbRow := 0.U; bRowOff := 0.U; sbRowOff := 0.U
    cstate := sNextA
    aLoaded := false.B
    cJ := 0.U; cT := 0.U; cS := 0.U
  }
  // begin loading A for the current (b, mBlock)
  when(state === sRun && cstate === sNextA && !aLoading) {
    aLoading := true.B
    aLoaded := false.B
    aRowReq := 0.U
    saRowReq := 0.U
    aRowOff := 0.U
    saRowOff := 0.U
    aBeatsGot := 0.U
    cstate := sCompute
  }
  val issue = state === sRun && cstate === sCompute && aLoaded && slotFull(cSlot)
  val globalItem = Mux(intMode, (cl.c << (epcLog - 5.U)) + cJ, cKlo + cJ) // global block j (c * bpc + j) or element k
  val firstK = cl.c === 0.U && cJ === 0.U
  val lastStepOfChunk = cJ === cItems - 1.U && cT === cTiles - 1.U && cS === sLast
  when(issue) {
    cS := cS + 1.U
    when(cS === sLast) {
      cS := 0.U
      cT := cT + 1.U
      when(cT === cTiles - 1.U) {
        cT := 0.U
        cJ := cJ + 1.U
      }
    }
    when(lastStepOfChunk) {
      cJ := 0.U
      slotFull(cSlot) := false.B
      slotBeatsReq(cSlot) := 0.U
      slotBeatsGot(cSlot) := 0.U
      cSlot := cSlot + 1.U
      when(cl.c === nChunks - 1.U) { cstate := sDrain; drainCnt := 0.U }
        .otherwise { cl.c := cl.c + 1.U }
    }
    macs := macs + Mux(intMode, (MT * NT * 32).U, (MT * NT).U)
  }

  // ---------------------------------------------------- MXU datapath -----
  // stage 0: SRAM reads
  // A step uses one row tile (cT) of the MR A / SA banks and one column group (cS) of the NG B / SB banks, and a
  // 64-byte word serves several steps (A: 2 int8 blocks, B: 4 int4 blocks, scales: 16-32 blocks).  A bank is read
  // only on its tile / group's step, for rows below M, and when its word changes; between reads its output holds
  // (macro Q, BRAM output, SyncReadMem with the enable low).  A held word stays valid while nothing writes it:
  // A / SA are written only while loading the next row block, a B slot only after its chunk is consumed.
  val aWord = Mux(intMode, globalItem >> 1, (globalItem << shA) >> 6)(log2Ceil(AW) - 1, 0)
  val saByte = Mux(saRow, 0.U, globalItem << shS)
  val saWord = (saByte >> 6)(log2Ceil(SAW) - 1, 0)
  val bByteInChunk = Mux(intMode, Mux(bI4, cJ << 4, cJ << 5), cJ << shB)
  val bWord = (cSlot << log2Ceil(CHW)) +& (bByteInChunk >> 6)
  val sbByte = Mux(sbRow, 0.U, cJ << shS)
  val sbWord = (cSlot << 1) +& (sbByte >> 6)
  def held[T <: Data](n: Int, w: T) = (Reg(Vec(n, chiselTypeOf(w))), RegInit(VecInit(Seq.fill(n)(false.B))))
  val (lastA, hA) = held(R, aWord); val (lastSA, hSA) = held(R, saWord)
  val (lastB, hB) = held(P, bWord); val (lastSB, hSB) = held(P, sbWord)
  val rowOk = VecInit((0 until MR).map(i => i.U < aRowsRes))
  val aRen = Wire(Vec(R, Bool())); val saRen = Wire(Vec(R, Bool()))
  val bRen = Wire(Vec(P, Bool())); val sbRen = Wire(Vec(P, Bool()))
  for (t <- 0 until R) {
    val on = issue && cT === t.U
    aRen(t) := on && !(hA(t) && lastA(t) === aWord)
    saRen(t) := on && !(hSA(t) && lastSA(t) === saWord)
    when(on) { lastA(t) := aWord; hA(t) := true.B; lastSA(t) := saWord; hSA(t) := true.B }
  }
  for (s <- 0 until P) {
    val on = issue && cS === s.U
    bRen(s) := on && !(hB(s) && lastB(s) === bWord)
    sbRen(s) := on && !(hSB(s) && lastSB(s) === sbWord)
    when(on) { lastB(s) := bWord; hB(s) := true.B; lastSB(s) := sbWord; hSB(s) := true.B }
  }
  when(aLoading || startRun) { hA.foreach(_ := false.B); hSA.foreach(_ := false.B) }
  when((issue && lastStepOfChunk) || startRun) { hB.foreach(_ := false.B); hSB.foreach(_ := false.B) }
  val aRd = aBank.zipWithIndex.map { case (m, i) => m.read(aWord, aRen(i / MT) && rowOk(i)) }
  val saRd = saBank.zipWithIndex.map { case (m, i) => m.read(saWord, saRen(i / MT) && rowOk(i)) }
  val bRd = bBank.zipWithIndex.map { case (m, i) => m.read(bWord, bRen(i / NT)) }
  val sbRd = sbBank.zipWithIndex.map { case (m, i) => m.read(sbWord, sbRen(i / NT)) }
  val rowOk1 = RegNext(VecInit((0 until MT).map(r => (cT << log2Ceil(MT)) +& r.U < aRowsRes)))
  // stage 1 control
  val v1 = RegNext(issue, false.B)
  val t1 = RegNext(cT)
  val s1 = RegNext(cS)
  val item1 = RegNext(globalItem)
  val first1 = RegNext(firstK)
  val aOff1 = RegNext(Mux(intMode, (globalItem(0) << 5), ((globalItem << shA)(5, 0))))
  val bOff1 = RegNext(bByteInChunk(5, 0))
  val saOff1 = RegNext(saByte(5, 0))
  val sbOff1 = RegNext(sbByte(5, 0))

  def pick(bytes: Vec[UInt], off: UInt, n: Int): Vec[UInt] = VecInit((0 until n).map(i => bytes((off + i.U)(5, 0))))
  def le(bs: Seq[UInt]): UInt = Cat(bs.reverse)
  val hasSA1 = hasSA; val hasSB1 = hasSB

  // per-lane stage-1 compute -> stage-2 registers
  val laneA = Wire(Vec(MT, Vec(32, SInt(9.W))))
  val laneAf = Wire(Vec(MT, UInt(32.W)))
  val laneSA = Wire(Vec(MT, UInt(32.W)))
  for (r <- 0 until MT) {
    val rowBytes = VecInit((0 until R).map(t => aRd(t * MT + r)))(t1)
    val blk = pick(rowBytes, aOff1, 32)
    for (e <- 0 until 32) {
      val kIdx = (item1 << 5) + e.U
      laneA(r)(e) := Mux(kIdx < K && rowOk1(r), blk(e).asSInt, 0.S)
    }
    laneAf(r) := Mux(rowOk1(r), MxuFp.toF32(le(pick(rowBytes, aOff1, 4)), dtA), 0.U)
    val saBytes = VecInit((0 until R).map(t => saRd(t * MT + r)))(t1)
    laneSA(r) := Mux(hasSA1, MxuFp.toF32(le(pick(saBytes, saOff1, 4)), dtS), "h3f800000".U)
  }
  val laneB = Wire(Vec(NT, Vec(32, SInt(9.W))))
  val laneBf = Wire(Vec(NT, UInt(32.W)))
  val laneSB = Wire(Vec(NT, UInt(32.W)))
  for (c <- 0 until NT) {
    val colBytes = VecInit((0 until P).map(s => bRd(s * NT + c)))(s1)
    val blk8 = pick(colBytes, bOff1, 32)
    val blk4 = pick(colBytes, bOff1, 16)
    for (e <- 0 until 32) {
      val nib = if (e % 2 == 0) blk4(e / 2)(3, 0) else blk4(e / 2)(7, 4)
      val i4 = Cat(Fill(5, nib(3)), nib).asSInt
      val kIdx = (item1 << 5) + e.U
      laneB(c)(e) := Mux(kIdx < K, Mux(bI4, i4, blk8(e).asSInt), 0.S)
    }
    laneBf(c) := MxuFp.toF32(le(pick(colBytes, bOff1, 4)), dtB)
    val sbBytes = VecInit((0 until P).map(s => sbRd(s * NT + c)))(s1)
    laneSB(c) := Mux(hasSB1, MxuFp.toF32(le(pick(sbBytes, sbOff1, 4)), dtS), "h3f800000".U)
  }
  // stage 1b: register the selected operands, so the SRAM macro access (+ bank select and byte pick) and the
  // 32-term dot product are in different cycles (post-route, macro clock-to-Q into the adder tree missed 1 GHz)
  val v1b = RegNext(v1, false.B)
  val t1b = RegNext(t1)
  val s1b = RegNext(s1)
  val first1b = RegNext(first1)
  val laneAr = RegEnable(laneA, v1)
  val laneBr = RegEnable(laneB, v1)
  val laneAfr = RegEnable(laneAf, v1)
  val laneSAr = RegEnable(laneSA, v1)
  val laneSBr = RegEnable(laneSB, v1)
  val laneBfr = RegEnable(laneBf, v1)
  // stage 2: integer dot products and operand conversion
  val v2 = RegNext(v1b, false.B)
  val t2 = RegNext(t1b)
  val s2 = RegNext(s1b)
  val first2 = RegNext(first1b)
  val dot2 = Reg(Vec(MT, Vec(NT, SInt(24.W))))
  val x2 = Reg(Vec(MT, Vec(NT, UInt(33.W))))
  val saR2 = RegEnable(VecInit(laneSAr.map(MxuFp.rec)), v1b)
  val sbR2 = RegEnable(VecInit(laneSBr.map(MxuFp.rec)), v1b)
  val bfR2 = RegEnable(VecInit(laneBfr.map(MxuFp.rec)), v1b)
  for (r <- 0 until MT; c <- 0 until NT) {
    val prods = (0 until 32).map(e => laneAr(r)(e) * laneBr(c)(e))
    when(v1b) {
      dot2(r)(c) := VecInit(prods).reduceTree(_ +& _)
      x2(r)(c) := MxuFp.rec(laneAfr(r))
    }
  }
  // stage 3: block-scale product sa*sb (FP32 multiply); the other operands wait a cycle
  val v3 = RegNext(v2, false.B)
  val t3 = RegNext(t2)
  val s3 = RegNext(s2)
  val first3 = RegNext(first2)
  val dot3 = RegEnable(dot2, v2)
  val x3 = RegEnable(x2, v2)
  val y3 = Reg(Vec(MT, Vec(NT, UInt(33.W))))
  for (r <- 0 until MT; c <- 0 until NT)
    when(v2) { y3(r)(c) := Mux(intMode, MxuFp.mul(saR2(r), sbR2(c)), bfR2(c)) }
  // stage 4: fp32 FMA into the interleaved accumulators (fmaLat deep)
  val acc = Reg(Vec(R * P, Vec(MT, Vec(NT, UInt(33.W)))))
  val accIdx3 = t3 * P.U + s3
  val fmaPipe = Wire(Vec(MT, Vec(NT, UInt(33.W))))
  for (r <- 0 until MT; c <- 0 until NT) {
    val a = Mux(intMode, MxuFp.intToRec(dot3(r)(c), 24), x3(r)(c))
    val old = Mux(first3, 0.U(33.W), acc(accIdx3)(r)(c))
    fmaPipe(r)(c) := MxuFp.fmaP(a, y3(r)(c), old, P - 1, v3)
  }
  val vW = ShiftRegister(v3, P - 1, false.B, true.B)
  val idxW = ShiftRegister(accIdx3, P - 1)
  when(vW) { acc(idxW) := fmaPipe }
  val pipeDepth = 5 + P

  // drain then epilogue
  when(cstate === sDrain) {
    drainCnt := drainCnt + 1.U
    when(drainCnt === (pipeDepth + 1).U) { cstate := sEpi }
  }

  // ========================================================== epilogue ===
  val eRow = RegInit(0.U(16.W))       // resident row index
  val eS = RegInit(0.U(log2Ceil((P * G) max 2).W))  // epilogue step: (subtile, column group)
  val ePhase = RegInit(0.U(3.W))      // 0 bias req / scale check, 1 bias wait, 2 row start, 3 cold wait, 4 out
  // per-batch alpha/beta (NPU_GF_ALPHA_VEC / BETA_VEC): fetched once per batch on the epilogue read client
  // while it is otherwise idle (A load / compute of the batch's first block), so the epilogue rarely waits
  val sVal = Reg(UInt(32.W))
  val sValB = Reg(UInt(32.W))         // batch whose scale sVal holds
  val sHave = RegInit(false.B)
  val sReqOut = RegInit(false.B)
  val sReqB = Reg(UInt(32.W))
  val (sAddr, sAddrOk) = slowBase(aBias + cl.b * sStride, cl.b)
  when(io.cmd.fire) { sHave := false.B }
  val sNeed = state === sRun && sVec && !sReqOut && !(sHave && sValB === cl.b)
  when(cstate =/= sEpi && sNeed) {
    io.rd(4).req.valid := sAddrOk
    io.rd(4).req.bits.addr := sAddr
    io.rd(4).req.bits.bytes := 4.U
    when(io.rd(4).req.fire) { sReqOut := true.B; sReqB := cl.b }
  }
  when(sReqOut) {
    io.rd(4).resp.ready := true.B
    when(io.rd(4).resp.fire) { sVal := io.rd(4).resp.bits.data(31, 0); sValB := sReqB; sHave := true.B; sReqOut := false.B }
  }
  val biasBuf = Reg(Vec(NG, UInt(32.W)))
  // Old C rows (accumulate) go through a ring that holds the block's resident rows: rows are read in order, as far
  // ahead as the ring has room, from the start of the block's compute when nothing else uses the epilogue read client
  // (no bias, the batch's alpha/beta already here), else from the start of its epilogue.  A K-small accumulate GEMM
  // (the DeltaNet rank-1 state update S += k d^T) so waits for about one memory latency per block, not per row
  // (with one row read ahead, 38 cycles per 32-column row on the FPGA SoC).
  val CQ = MR max 2
  val cRing = Reg(Vec(CQ, Vec(NG, UInt(32.W))))
  val cReqRow = RegInit(0.U(16.W))    // rows whose old-C read was issued
  val cReqOff = RegInit(0.U(64.W))    // cReqRow * ldc
  val cFillRow = RegInit(0.U(16.W))   // rows fully received
  val cFillBeat = RegInit(0.U(8.W))
  def coldWrite(slot: UInt, beat: UInt): Unit = {
    val per = 64.U >> shC
    for (i <- 0 until NG) {
      val rel = i.U - beat * per
      when(i.U >= beat * per && rel < per) {
        val raw = (io.rd(4).resp.bits.data >> (rel << (shC +& 3.U)))(31, 0)
        cRing(slot)(i) := MxuFp.toF32(raw, dtC)
      }
    }
  }
  val eBeat = RegInit(0.U(8.W))
  val eWrReqSent = RegInit(false.B)
  val (cBase, cBaseOk) = slowBase(aC + cl.b * bsC + cl.m * ldc + (cl.n << shC), cl.b, cl.m, cl.n)
  val cRowOff = RegInit(0.U(64.W))  // eRow * ldc
  val rowAddrC = cBase + cRowOff
  val rowBytesC = cNcols << shC
  // packer
  val pk = Reg(Vec(128, UInt(8.W)))
  val pkCnt = RegInit(0.U(8.W))
  val epiIssuedB = RegInit(0.U(32.W)) // bytes of the issue row's epilogue steps already issued
  val pkSent = RegInit(0.U(32.W))      // bytes already emitted for the emit row
  val eRowE = RegInit(0.U(16.W))       // emit row: the packer completes rows in order behind the issue row eRow
  // per block: ring and row counters (also before the block's compute, where the early old-C reads start)
  def epiReset(): Unit = {
    cReqRow := 0.U; cReqOff := 0.U; cFillRow := 0.U; cFillBeat := 0.U
    eRow := 0.U; eRowE := 0.U; eS := 0.U; cRowOff := 0.U; epiIssuedB := 0.U; pkSent := 0.U; eWrReqSent := false.B
  }
  when(startRun) { epiReset() }
  val rowsPhase = cstate === sEpi && ePhase === 2.U
  // old-C reads into the ring
  val earlyC = (cstate === sCompute || cstate === sDrain) && !hasBias && (!sVec || (sHave && sValB === cl.b && !sReqOut))
  val cReqWant = accum && cBaseOk && cReqRow < aRowsRes && cReqRow < eRow +& CQ.U && (rowsPhase || earlyC)
  // The next block's old C rows (same batch: blocks of one batch never overlap in C, and no scale fetch comes
  // between them) are read during this block's epilogue rows, each into the ring slot of a row already written out
  // (not just issued: the reads then interleave with the block's C writes instead of delaying them on a shared port):
  // rows past aRowsRes in cReqRow / cFillRow belong to the next block and carry over at the block switch.  Its base
  // follows from this block's (n + NG, or the next MR rows from column 0), so no multiplier.
  val nxLastN = cl.n + NG.U >= N
  val nxLastBlk = nxLastN && cl.m + MR.U >= M    // this batch's last block
  // Cross-batch: during a batch's last block, the next batch's first block's old C rows (and its alpha / beta
  // scale first, then nothing else is on the epilogue read client) and A rows are read the same way, when the
  // batches' C regions cannot overlap (bsC >= ldc x 2^ceil(log2 M)) and there is no bias
  val mPow = Mux(M <= 1.U, 0.U, Log2(M - 1.U) + 1.U)
  val xbOk = accum && !hasBias && cl.b =/= BATCH - 1.U && bsC >= (ldc << mPow)
  val cBatchBase = RegEnable(cBase, cBaseOk && cl.m === 0.U && cl.n === 0.U)  // C base of this batch's first block
  val xs = RegInit(0.U(2.W))          // next batch's scale: 0 none, 1 requested, 2 here (sValN)
  val sValN = Reg(UInt(32.W))
  val xbC = nxLastBlk && xbOk && (!sVec || xs === 2.U)
  val nxHas = (!nxLastBlk && !hasBias) || xbC
  val nxM = Mux(nxLastBlk, 0.U, Mux(nxLastN, cl.m + MR.U, cl.m))
  val nxRows = Mux(M - nxM > MR.U, MR.U, M - nxM)
  val nxCols = Mux(nxLastN, Mux(N > NG.U, NG.U, N), Mux(N - cl.n - NG.U > NG.U, NG.U, N - cl.n - NG.U))
  val nxBase = RegNext(Mux(nxLastBlk, cBatchBase + bsC,
    Mux(nxLastN, cBase - (cl.n << shC) + (ldc << log2Ceil(MR)), cBase + (NG.U << shC))))
  val nxBaseOk = cBaseOk && RegNext(cBaseOk, false.B)
  val nxReqOff = RegInit(0.U(64.W))
  when(startRun) { nxReqOff := 0.U; xs := 0.U }
  // the next batch's scale, once this block's own old C rows are all in (nothing else is then in flight on rd(4))
  val xsReq = state === sRun && rowsPhase && nxLastBlk && xbOk && sVec && xs === 0.U && !sReqOut &&
    cReqRow === aRowsRes && cFillRow === cReqRow && sAddrOk
  when(xsReq) {
    io.rd(4).req.valid := true.B
    io.rd(4).req.bits.addr := sAddr + sStride
    io.rd(4).req.bits.bytes := 4.U
    when(io.rd(4).req.fire) { xs := 1.U }
  }
  when(xs === 1.U) {
    io.rd(4).resp.ready := true.B
    when(io.rd(4).resp.fire) { sValN := io.rd(4).resp.bits.data(31, 0); xs := 2.U }
  }
  // A prefetch for the next mBlock (A loader above): from this mBlock's last column group's epilogue rows on
  when(state === sRun && rowsPhase && nxLastN && (cl.m + MR.U < M || xbOk) && !saNeeded && !aLoading && !aPf) {
    aPf := true.B
    aPfX := cl.m + MR.U >= M
    aLoading := true.B
    aLoaded := false.B
    aRowReq := 0.U
    aRowOff := 0.U
    aBeatsGot := 0.U
  }
  when(startRun) { aPf := false.B; aPfX := false.B }
  val nxRow = cReqRow - aRowsRes
  val nxWant = accum && nxHas && nxBaseOk && rowsPhase && cReqRow >= aRowsRes && nxRow < nxRows && nxRow < eRowE
  when(cReqWant) {
    io.rd(4).req.valid := true.B
    io.rd(4).req.bits.addr := cBase + cReqOff
    io.rd(4).req.bits.bytes := rowBytesC
    when(io.rd(4).req.fire) { cReqRow := cReqRow + 1.U; cReqOff := cReqOff + ldc }
  }.elsewhen(nxWant) {
    io.rd(4).req.valid := true.B
    io.rd(4).req.bits.addr := nxBase + nxReqOff
    io.rd(4).req.bits.bytes := nxCols << shC
    when(io.rd(4).req.fire) { cReqRow := cReqRow + 1.U; nxReqOff := nxReqOff + ldc }
  }
  val nxFire = io.rd(4).req.fire && !cReqWant && nxWant
  val cReqFire = io.rd(4).req.fire && (cReqWant || nxWant)
  val fillFire = cFillRow < cReqRow && !sReqOut && io.rd(4).resp.fire
  val fillLast = fillFire && io.rd(4).resp.bits.last
  val fillSlot = Mux(cFillRow < aRowsRes, cFillRow, cFillRow - aRowsRes)
  when(cFillRow < cReqRow && !sReqOut) {
    io.rd(4).resp.ready := true.B
    when(io.rd(4).resp.fire) {
      coldWrite(fillSlot(log2Ceil(CQ) - 1, 0), cFillBeat)
      cFillBeat := cFillBeat + 1.U
      when(io.rd(4).resp.bits.last) { cFillRow := cFillRow + 1.U; cFillBeat := 0.U }
    }
  }
  when(cstate === sEpi) {
    switch(ePhase) {
      is(0.U) {
        when(sVec) {
          // the batch's scale (prefetched); no other rd(4) traffic may be in flight when the epilogue starts
          when(sHave && sValB === cl.b && !sReqOut) { ePhase := 2.U }
        }.elsewhen(hasBias) {
          io.rd(4).req.valid := true.B
          io.rd(4).req.bits.addr := aBias + (cl.n << 2)
          io.rd(4).req.bits.bytes := cNcols << 2
          when(io.rd(4).req.fire) { ePhase := 1.U; eBeat := 0.U }
        }.otherwise { ePhase := 2.U }
      }
      is(1.U) {
        io.rd(4).resp.ready := true.B
        when(io.rd(4).resp.fire) {
          for (i <- 0 until NG) {
            when((eBeat << 4) <= i.U && i.U < ((eBeat + 1.U) << 4)) {
              biasBuf(i) := io.rd(4).resp.bits.data >> ((i.U - (eBeat << 4)) << 5)
            }
          }
          eBeat := eBeat + 1.U
          when(io.rd(4).resp.bits.last) { ePhase := 2.U }
        }
      }
    }
  }
  // issue side: row eRow's write request, then its steps once its old C row is in the ring
  val issuingRow = rowsPhase && eRow < aRowsRes
  io.wr(0).req.valid := issuingRow && !eWrReqSent && cBaseOk
  io.wr(0).req.bits.addr := rowAddrC
  io.wr(0).req.bits.bytes := rowBytesC
  when(io.wr(0).req.fire) { eWrReqSent := true.B }
  val coldReady = !accum || cFillRow > eRow
  // Epilogue pipeline (one step = E output columns of row eRow):
  //   issue: capture acc lanes, C and bias columns -> alpha*acc, beta*C -> (+ beta*C) -> (+ bias)
  //   -> unrecode and round to dtC -> epiQ -> packer.
  // A step is issued only when epiQ is sure to have room for it, so the stages never stall;
  // a row completes only after all its bytes were emitted, so the pipeline is empty between rows.
  val EPI_STAGES = 8
  // each FP stage takes two cycles: HardFloat's FMA/add is cut after preMul and after the multiply
  def R2[T <: Data](x: T): T = RegNext(RegNext(x))
  val tE = eRow >> log2Ceil(MT)
  val rE = eRow(log2Ceil(MT max 2) - 1, 0)
  val eSub = if (G > 1) eS >> log2Ceil(G) else eS
  val eGrp = if (G > 1) eS(log2Ceil(G) - 1, 0) else 0.U
  val accSel = acc((tE * P.U + eSub)(log2Ceil(R * P max 2) - 1, 0))
  val colsLeft = cNcols - eS * E.U
  val stepCols = Mux(colsLeft > E.U, E.U, colsLeft)
  val stepBytes = stepCols << shC
  val totalRowBytes = rowBytesC
  class EpiStep extends Bundle { val data = Vec(E * 4, UInt(8.W)); val bytes = UInt(8.W) }
  val epiQ = Module(new Queue(new EpiStep, EPI_STAGES + 2))
  val epiInflight = RegInit(0.U(5.W))
  val epiIssue = issuingRow && (eWrReqSent || io.wr(0).req.fire) && coldReady &&
    (epiInflight +& epiQ.io.count) < (EPI_STAGES + 2).U
  when(epiIssue) {
    eS := eS + 1.U
    epiIssuedB := epiIssuedB + stepBytes
    when(epiIssuedB + stepBytes >= totalRowBytes) { // the row's last step: the next row may start at once
      eS := 0.U
      epiIssuedB := 0.U
      eRow := eRow + 1.U
      cRowOff := cRowOff + ldc
      eWrReqSent := false.B
    }
  }
  // stage 1: operands
  val av1 = RegEnable(VecInit((0 until E).map { c =>
    val lane = eGrp * E.U + c.U
    VecInit((0 until MT).map(r => accSel(r)(lane)))(if (MT > 1) rE else 0.U)
  }), epiIssue)
  val cold1 = RegEnable(VecInit((0 until E).map(c => cRing(eRow(log2Ceil(CQ) - 1, 0))(eS * E.U + c.U))), epiIssue)
  val bias1 = RegEnable(VecInit((0 until E).map(c => biasBuf(eS * E.U + c.U))), epiIssue)
  val ev1 = RegNext(epiIssue, false.B)
  val bytes1 = RegEnable(stepBytes, epiIssue)
  // stage 2: alpha*acc, beta*C
  val alphaE = Mux(aVec, sVal, alpha)
  val betaE = Mux(bVec, sVal, beta)
  val o1_2 = VecInit(av1.map(a => MxuFp.fmaP(MxuFp.rec(alphaE), a, MxuFp.recNegZero, 2, ev1)))
  val bc_2 = VecInit(cold1.map(cv => MxuFp.fmaP(MxuFp.rec(betaE), MxuFp.rec(cv), MxuFp.recNegZero, 2, ev1)))
  val bias2 = R2(bias1)
  val ev2 = RegNext(RegNext(ev1, false.B), false.B)
  val bytes2 = R2(bytes1)
  // stage 3: + beta*C
  val o2_3 = VecInit((0 until E).map(c => Mux(R2(accum), MxuFp.addP(o1_2(c), bc_2(c), 2, ev2), R2(o1_2(c)))))
  val bias3 = R2(bias2)
  val ev3 = RegNext(RegNext(ev2, false.B), false.B)
  val bytes3 = R2(bytes2)
  // stage 4: + bias
  val o3_4 = VecInit((0 until E).map(c => Mux(R2(hasBias), MxuFp.addP(o2_3(c), MxuFp.rec(bias3(c)), 2, ev3), R2(o2_3(c)))))
  val ev4 = RegNext(RegNext(ev3, false.B), false.B)
  val bytes4 = R2(bytes3)
  // stage 5: unrecode, round to the output type -> epiQ
  val outBytes = Wire(Vec(E * 4, UInt(8.W)))
  val out16 = Wire(Vec(E * 2, UInt(8.W)))
  for (c <- 0 until E) {
    val f = MxuFp.unrec(o3_4(c))
    val h = Mux(dtC === Isa.NPU_DT_BF16.U, MxuFp.f32ToBf16(f), MxuFp.f32ToF16(f))
    for (b <- 0 until 4) outBytes(c * 4 + b) := f(8 * b + 7, 8 * b)
    out16(c * 2) := h(7, 0)
    out16(c * 2 + 1) := h(15, 8)
  }
  epiQ.io.enq.valid := RegNext(ev4, false.B)
  epiQ.io.enq.bits.data := RegNext(Mux(dtC === Isa.NPU_DT_F32.U, outBytes, VecInit(out16 ++ Seq.fill(E * 2)(0.U(8.W)))))
  epiQ.io.enq.bits.bytes := RegNext(bytes4)
  epiInflight := epiInflight + epiIssue.asUInt - epiQ.io.enq.fire.asUInt
  val stepData = epiQ.io.deq.bits.data
  // emit a beat when >= 64 bytes buffered, or the row's tail
  val tailLeft = totalRowBytes - pkSent
  val emitFull = pkCnt >= 64.U
  val emitTail = pkCnt =/= 0.U && pkCnt >= tailLeft
  val emitting = rowsPhase && eRowE < aRowsRes
  io.wr(0).data.valid := emitting && (emitFull || emitTail)
  io.wr(0).data.bits.data := Cat((0 until 64).reverse.map(i => pk(i)))
  io.wr(0).data.bits.bytes := Mux(emitFull, 64.U, pkCnt)
  io.wr(0).data.bits.last := pkSent + 64.U >= totalRowBytes
  val emitted = io.wr(0).data.fire
  // The packer takes a step in the same cycle a beat leaves (one beat per 64 bytes of steps, not one more cycle), and
  // a row ends with its last beat, when the next row's first step may already come in: rows of steps that fill
  // whole beats then leave at the step rate (it was 3 cycles per 2 fp32 steps of 8 columns, plus a cycle per row).
  val emitN = Mux(emitted, Mux(emitFull, 64.U, pkCnt), 0.U)
  val kept = pkCnt - emitN                  // bytes left in the packer after this cycle's beat
  val rowEnds = emitted && tailLeft === emitN
  val canAccept = emitting && epiQ.io.deq.valid && kept <= 64.U && (pkCnt < tailLeft || rowEnds)
  epiQ.io.deq.ready := canAccept
  when(emitted) {
    for (i <- 0 until 64) { pk(i) := pk(i + 64) }
    pkSent := Mux(rowEnds, 0.U, pkSent + emitN)
  }
  val nbA = Mux(canAccept, epiQ.io.deq.bits.bytes, 0.U)
  when(canAccept) {
    for (i <- 0 until 128) {
      val rel = i.U - kept
      when(i.U >= kept && rel < nbA) { pk(i) := stepData(rel(log2Ceil(E * 4) - 1, 0)) }
    }
  }
  pkCnt := kept + nbA
  if (sys.env.contains("NPU_GEMM_DEBUG")) {
    val cyc = RegInit(0.U(32.W)); cyc := cyc + 1.U
    when(state === sRun && pfActive && pfAllIssued) { printf(cf"[$cyc] PF slot $pfSlot issued for m=${pf.m} n=${pf.n} c=${pf.c} req=${slotBeatsReq(pfSlot)}\n") }
    for (sl <- 0 until 2) { when(slotIssued(sl) && slotBeatsGot(sl) === slotBeatsReq(sl)) { printf(cf"[$cyc] slot $sl FULL\n") } }
    when(v1 && kn) { printf(cf"[$cyc] B rd bank0 off=$bOff1 bytes0-3=${Cat(bRd(0)(3),bRd(0)(2),bRd(0)(1),bRd(0)(0))}%x\n") }
    when(issue && lastStepOfChunk) { printf(cf"[$cyc] CMP consumed slot $cSlot m=${cl.m} n=${cl.n} c=${cl.c}\n") }
    when(io.rd(2).resp.fire && kn) { printf(cf"[$cyc]   KN beat slot ${bm.slot} k ${bm.row} beatIdx $bBeatIdx d0=${io.rd(2).resp.bits.data(31,0)}%x\n") }
    when(io.rd(3).resp.fire) { printf(cf"[$cyc]   sb beat slot ${sm.slot} row ${sm.row}\n") }
  }
  // emit row done when all its bytes were emitted; the block is done with its last row
  val rowDone = rowEnds
  when(rowDone) {
    eRowE := eRowE + 1.U
    when(eRowE === aRowsRes - 1.U) {
      // n-group finished: advance the compute loop; old C rows already read for the next block carry over
      ePhase := 0.U
      epiReset()
      when(accum) {  // (with this cycle's request / response, which may belong to the next block)
        cReqRow := cReqRow + cReqFire.asUInt - aRowsRes
        cFillRow := cFillRow + fillLast.asUInt - aRowsRes
        cFillBeat := Mux(fillFire, Mux(fillLast, 0.U, cFillBeat + 1.U), cFillBeat)
        cReqOff := nxReqOff + Mux(nxFire, ldc, 0.U)
      }
      nxReqOff := 0.U
      val lastN = cl.n + NG.U >= N
      val lastM = cl.m + MR.U >= M
      val lastB = cl.b === BATCH - 1.U
      cl.c := 0.U
      cl.n := cl.n + NG.U
      cstate := sCompute
      when(lastN) {
        cl.n := 0.U
        cl.m := cl.m + MR.U
        cstate := Mux(aPf, sCompute, sNextA)  // a prefetched (or still loading) A block: compute waits on aLoaded
        aPf := false.B
        aPfX := false.B
        when(lastM) {
          cl.m := 0.U
          // the next batch's scale: here, or its response still to come (then the ordinary outstanding fetch)
          val xsResp = xs === 1.U && io.rd(4).resp.fire  // (taken by the xs path above this cycle)
          when(xs === 2.U || xsResp) {
            sVal := Mux(xsResp, io.rd(4).resp.bits.data(31, 0), sValN); sValB := cl.b + 1.U; sHave := true.B
          }.elsewhen(xs === 1.U) { sReqOut := true.B; sReqB := cl.b + 1.U }
          xs := 0.U
          cl.b := cl.b + 1.U
          val bdLast = cl.bd === BDIV - 1.U
          cl.bd := Mux(bdLast, 0.U, cl.bd + 1.U)
          when(bdLast) { cl.gb := cl.gb + 1.U }
          when(lastB) { state := sDone }
        }
      }
    }
  }
}
