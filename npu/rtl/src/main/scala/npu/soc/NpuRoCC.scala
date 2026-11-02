package npu

import chisel3._
import chisel3.util._
import org.chipsalliance.cde.config.Parameters
import freechips.rocketchip.diplomacy._
import freechips.rocketchip.tilelink._
import freechips.rocketchip.tile._
import freechips.rocketchip.rocket.MStatus

/** The NPU as a RoCC accelerator (custom-0, "Xnpu").  DMA traffic leaves the
  * tile through the dedicated `tlNode` port into the system bus, so it is
  * coherent with the CPU caches through the inclusive L2: tensors are shared
  * with the CPU in place (unified memory, virtual addresses). */
class NpuRoCC(opcodes: OpcodeSet)(implicit p: Parameters) extends LazyRoCC(opcodes, nPTWPorts = 1) {
  val np = p(NpuKey).getOrElse(NpuParams())
  // physical DMA clients: rd0 = descriptor stream, rd1 = LOADR, rd2..6 = engines; wr0 = frontend, wr1..2 = engines.
  // Every further VXU engine (NpuParams.vengines) has its own three read streams and two write streams, and they all
  // share one more read client for microprogram fetches (one short request, always accepted: nothing can block it).
  val nEngRd = 5
  val nEngWr = 2
  val xV = np.vengines - 1
  val nVRd = if (xV > 0) 3 * xV + 1 else 0
  val nVWr = 2 * xV
  // physical read client 4 = engine port 2 = the GEMM B stream (one short request per K x N row: deep request queue)
  val dma = LazyModule(new NpuDma(2 + nEngRd + nVRd, 1 + nEngWr + nVWr, np, deepRead = Seq(4)))
  val idNode = TLIdentityNode()
  idNode := TLWidthWidget(Dma.lineBytes) := TLBuffer() := dma.node
  override val tlNode = idNode
  override lazy val module = new NpuRoCCImp(this)
}

class NpuRoCCImp(val outer: NpuRoCC)(implicit p: Parameters) extends LazyRoCCModuleImp(outer) {
  val np = outer.np
  val dma = outer.dma.module
  dma.io.ptw <> io.ptw(0)

  // ------------------------------------------------------------ engines --
  val copyE = Module(new CopyEngine)
  val gemmE = Module(new GemmEngine(np))
  val vxus = Seq.fill(np.vengines)(Module(new VxuEngine(np)))
  val vxuE = vxus.head  // shares the engine DMA clients with the GEMM and copy engines
  val engines = Seq(copyE.io, gemmE.io, vxuE.io)
  val eCopy = 0; val eGemm = 1; val eVxu = 2
  val active = RegInit(0.U(2.W))
  // DMA port muxing: engine port i -> physical client 1+i
  for (i <- 0 until outer.nEngRd) {
    val phys = dma.io.rd(2 + i)
    phys.req.valid := false.B
    phys.req.bits := DontCare
    phys.resp.ready := false.B
    engines.zipWithIndex.foreach { case (e, ei) =>
      if (i < e.nRd) {
        e.rd(i).req.ready := false.B
        e.rd(i).resp.valid := false.B
        e.rd(i).resp.bits := phys.resp.bits
        when(active === ei.U) {
          phys.req <> e.rd(i).req
          e.rd(i).resp <> phys.resp
        }
      }
    }
  }
  for (i <- 0 until outer.nEngWr) {
    val phys = dma.io.wr(1 + i)
    phys.req.valid := false.B
    phys.req.bits := DontCare
    phys.data.valid := false.B
    phys.data.bits := DontCare
    engines.zipWithIndex.foreach { case (e, ei) =>
      if (i < e.nWr) {
        e.wr(i).req.ready := false.B
        e.wr(i).data.ready := false.B
        e.wr(i).done := phys.done
        when(active === ei.U) {
          phys.req <> e.wr(i).req
          phys.data <> e.wr(i).data
        }
      }
    }
  }

  // the other VXU engines: their own streams; program fetches share one client, answered in request order
  if (outer.xV > 0) {
    val rd0V = 2 + outer.nEngRd
    val wr0V = 1 + outer.nEngWr
    for (e <- 1 until np.vengines) {
      for (i <- 0 until 3) dma.io.rd(rd0V + 3 * (e - 1) + i) <> vxus(e).io.rd(i)
      for (i <- 0 until 2) dma.io.wr(wr0V + 2 * (e - 1) + i) <> vxus(e).io.wr(i)
    }
    val fetch = dma.io.rd(rd0V + 3 * outer.xV)
    val arb = Module(new RRArbiter(new DmaReadReq, outer.xV))
    val owner = Module(new Queue(UInt(log2Ceil(np.vengines).W), np.vengines))
    for (e <- 1 until np.vengines) arb.io.in(e - 1) <> vxus(e).io.rd(3).req
    fetch.req.valid := arb.io.out.valid && owner.io.enq.ready
    fetch.req.bits := arb.io.out.bits
    arb.io.out.ready := fetch.req.ready && owner.io.enq.ready
    owner.io.enq.valid := arb.io.out.valid && fetch.req.ready
    owner.io.enq.bits := arb.io.chosen
    fetch.resp.ready := false.B
    owner.io.deq.ready := fetch.resp.fire && fetch.resp.bits.last
    for (e <- 1 until np.vengines) {
      val p = vxus(e).io.rd(3)
      val mine = owner.io.deq.valid && owner.io.deq.bits === (e - 1).U
      p.resp.valid := fetch.resp.valid && mine
      p.resp.bits := fetch.resp.bits
      when(mine) { fetch.resp.ready := p.resp.ready }
    }
  }

  // ----------------------------------------------------- command queue --
  class Cmd extends Bundle {
    val funct = UInt(7.W)
    val a = UInt(64.W)
    val b = UInt(64.W)
    val rd = UInt(5.W)
  }
  val cmdQ = Module(new Queue(new Cmd, np.cmdQueue))
  val status = Reg(new MStatus)
  dma.io.status := status
  val pregs = Reg(Vec(Isa.NPU_NUM_PREGS, UInt(64.W)))
  val err = RegInit(0.U(16.W))
  val perfBusy = RegInit(0.U(64.W))
  val perfDescs = RegInit(0.U(64.W))
  val macBase = RegInit(0.U(64.W))

  // immediate (non-queued) instructions: STATUS, CFG, PERF
  val f = io.cmd.bits.inst.funct
  val isImm = f === Isa.NPU_F_STATUS.U || f === Isa.NPU_F_CFG.U || f === Isa.NPU_F_PERF.U
  val respQ = Module(new Queue(new RoCCResponse, 2))
  io.resp <> respQ.io.deq
  val seqResp = Wire(Decoupled(new RoCCResponse))
  val immResp = Wire(Decoupled(new RoCCResponse))
  val respArb = Module(new Arbiter(new RoCCResponse, 2))
  respArb.io.in(0) <> seqResp
  respArb.io.in(1) <> immResp
  respQ.io.enq <> respArb.io.out

  cmdQ.io.enq.valid := io.cmd.valid && !isImm
  cmdQ.io.enq.bits.funct := f
  cmdQ.io.enq.bits.a := io.cmd.bits.rs1
  cmdQ.io.enq.bits.b := io.cmd.bits.rs2
  cmdQ.io.enq.bits.rd := io.cmd.bits.inst.rd
  val immNeedsResp = f =/= Isa.NPU_F_CFG.U
  io.cmd.ready := Mux(isImm, !immNeedsResp || immResp.ready, cmdQ.io.enq.ready)
  when(io.cmd.fire && f === Isa.NPU_F_EXEC.U) { status := io.cmd.bits.status }

  val flushTlb = WireDefault(false.B)
  dma.io.flushTlb := flushTlb
  vxus.foreach(_.progFlush := flushTlb)
  val perfReset = WireDefault(false.B)

  val seqBusy = Wire(Bool())
  val perfVals = VecInit(Seq(
    perfBusy, dma.io.bytesRd, dma.io.bytesWr,
    engines.map(_.macs).reduce(_ + _), 0.U(64.W),
    (engines ++ vxus.tail.map(_.io)).map(_.vecElems).reduce(_ + _), perfDescs, dma.io.tlbMisses))
  // NPU_PERF_CAPS: what software needs to size its work (npu_caps_make in npu_isa.h)
  val caps = (BigInt(Isa.NPU_CAPS_MAGIC) << 48) | (BigInt(np.vengines - 1) << 40) | (BigInt(15) << 32) |
    (BigInt(np.vlanes) << 24) | (BigInt(np.nt) << 16) |
    (BigInt(np.mt) << 8) | BigInt(log2Ceil(np.abufBytes))
  immResp.valid := io.cmd.valid && isImm && immNeedsResp
  immResp.bits.rd := io.cmd.bits.inst.rd
  immResp.bits.data := Mux(f === Isa.NPU_F_STATUS.U,
    Cat(err, 0.U(15.W), seqBusy, cmdQ.io.count.pad(32)),
    Mux(io.cmd.bits.rs1 === Isa.NPU_PERF_CAPS.U, caps.U(64.W), perfVals(io.cmd.bits.rs1(2, 0))))
  when(io.cmd.fire && f === Isa.NPU_F_CFG.U) {
    when(io.cmd.bits.rs2 === Isa.NPU_CFG_PERF_RESET.U) { perfReset := true.B }
    when(io.cmd.bits.rs2 === Isa.NPU_CFG_TLB_FLUSH.U) { flushTlb := true.B }
  }
  when(perfReset) { perfBusy := 0.U; perfDescs := 0.U }

  // ---------------------------------------------------------- sequencer --
  val sIdle :: sFetch :: sDecode :: sLoadR :: sStoreR :: sWaitR :: sEngine :: sEngineDrain :: sReply :: Nil = Enum(9)
  val state = RegInit(sIdle)
  val cur = Reg(new Cmd)
  val descPtr = Reg(UInt(64.W))
  val descLeft = Reg(UInt(64.W))
  val desc = Reg(Vec(32, UInt(32.W)))
  val dsPending = RegInit(false.B)
  // VEC descriptors marked NPU_VF_ASYNC: the sequencer moves on once an engine has taken one.  vBusy: engines running;
  // vAsync: an async descriptor has run since everything last drained
  val vBusy = RegInit(VecInit(Seq.fill(np.vengines)(false.B)))
  val vAsync = RegInit(false.B)
  val vRunning = vBusy.asUInt.orR
  seqBusy := state =/= sIdle || cmdQ.io.deq.valid || vRunning
  io.busy := seqBusy || !dma.io.writesIdle
  io.interrupt := false.B
  when(state =/= sIdle) { perfBusy := perfBusy + 1.U }

  cmdQ.io.deq.ready := state === sIdle
  seqResp.valid := false.B
  seqResp.bits.rd := cur.rd
  seqResp.bits.data := 0.U

  val rd0 = dma.io.rd(0)   // descriptor stream
  val rdL = dma.io.rd(1)   // LOADR
  rdL.req.valid := false.B
  rdL.req.bits := DontCare
  rdL.resp.ready := false.B
  val wr0 = dma.io.wr(0)
  rd0.req.valid := false.B
  rd0.req.bits := DontCare
  rd0.resp.ready := false.B
  wr0.req.valid := false.B
  wr0.req.bits := DontCare
  wr0.data.valid := false.B
  wr0.data.bits := DontCare

  // the descriptor stream (rd0) may legitimately run ahead; everything else must be quiet
  val allIdle = dma.io.writesIdle && dma.io.readIdle.asUInt(dma.io.readIdle.length - 1, 1).andR && !vRunning
  when(cmdQ.io.deq.fire) {
    cur := cmdQ.io.deq.bits
    val c = cmdQ.io.deq.bits
    switch(c.funct) {
      is(Isa.NPU_F_EXEC.U) {
        descPtr := c.a
        descLeft := c.b
        dsPending := c.b =/= 0.U
        state := Mux(c.b === 0.U, sIdle, sFetch)
      }
      is(Isa.NPU_F_SETR.U) { pregs(c.b(5, 0)) := c.a }
      is(Isa.NPU_F_GETR.U) { state := sReply }
      is(Isa.NPU_F_FENCE.U) { state := sReply }
    }
  }
  // fetch a 128-byte descriptor
  // Descriptor stream: one DMA read covers all descriptors of the exec; the
  // DMA's flow control makes it a prefetch that runs ahead of execution.
  rd0.req.valid := dsPending
  rd0.req.bits.addr := descPtr
  rd0.req.bits.bytes := descLeft << log2Ceil(Isa.NPU_DESC_BYTES)
  when(rd0.req.fire) { dsPending := false.B }
  val dq = Module(new Queue(Vec(32, UInt(32.W)), 4))
  val half = Reg(Vec(16, UInt(32.W)))
  val dsBeat = RegInit(0.U(1.W))
  dq.io.enq.valid := rd0.resp.valid && dsBeat === 1.U
  dq.io.enq.bits := VecInit(half ++ (0 until 16).map(i => rd0.resp.bits.data(32 * i + 31, 32 * i)))
  rd0.resp.ready := dsBeat === 0.U || dq.io.enq.ready
  when(rd0.resp.fire) {
    when(dsBeat === 0.U) { for (i <- 0 until 16) half(i) := rd0.resp.bits.data(32 * i + 31, 32 * i) }
    dsBeat := ~dsBeat
  }
  dq.io.deq.ready := state === sFetch
  when(dq.io.deq.fire) {
    desc := dq.io.deq.bits
    state := sDecode
  }

  // indirect resolution: address slots take all 64 bits of the P register
  val opc = NPU_D.opcode(desc(0))
  def addrSlots(o: UInt): UInt = {
    val m = WireDefault(0.U(32.W))
    def bits(xs: Seq[Int]) = xs.map(i => (BigInt(1) << i)).sum.U(32.W)
    switch(o) {
      is(Isa.NPU_OP_GEMM.U) { m := bits(Seq(6, 8, 10, 12, 14, 26)) }
      is(Isa.NPU_OP_VEC.U) { m := bits(Seq(6, 8, 10, 12, 30)) }
      is(Isa.NPU_OP_GATHER.U) { m := bits(Seq(6, 8, 10)) }
      is(Isa.NPU_OP_COPY2D.U) { m := bits(Seq(6, 10)) }
      is(Isa.NPU_OP_LOADR.U) { m := bits(Seq(6)) }
      is(Isa.NPU_OP_STORER.U) { m := bits(Seq(6)) }
      is(Isa.NPU_OP_WAITR.U) { m := bits(Seq(6)) }
    }
    m
  }
  val ind = desc(1)
  val am = addrSlots(opc)
  val resolved = Wire(new EngineCmd)
  for (i <- 0 until 32) {
    val pv = pregs(desc(i)(5, 0))
    val hiFromPrev = if (i >= 3) am(i - 1) && ind(i - 1) else false.B
    val prevP = if (i >= 3) pregs(desc(i - 1)(5, 0)) else 0.U
    resolved.s(i) := Mux(i.U >= 2.U && ind(i), pv(31, 0), Mux(hiFromPrev, prevP(63, 32), desc(i)))
  }
  val engIdx = Mux(opc === Isa.NPU_OP_GEMM.U, eGemm.U, Mux(opc === Isa.NPU_OP_VEC.U, eVxu.U, eCopy.U))

  // GEMM K split: a GEMM whose A row (K * elemsize(A)) exceeds the A buffer runs as chunks of
  // kc = abufBytes / elemsize(A) K elements (whole scale blocks), each drained before the next reads C.  The
  // first applies beta (or its vector) and the bias; later ones add onto C (ACCUM, beta 1, no bias; an
  // ALPHA_VEC vector stays).  The K-indexed operand addresses advance by one chunk each time.
  def eshOf(dt: UInt): UInt = Mux(dt === Isa.NPU_DT_F32.U, 2.U, Mux(dt === Isa.NPU_DT_I8.U, 0.U, 1.U))
  val gx = resolved.s(0)(31, 16)
  val gFlags = resolved.s(0)(15, 8)
  val gDtA = gx(3, 0); val gDtB = gx(7, 4)
  val gDtS = Mux(gx(15, 12) === Isa.NPU_DT_NONE.U, Isa.NPU_DT_F16.U, gx(15, 12))
  val kLong = (resolved.s(4).pad(35) << eshOf(gDtA)) > np.abufBytes.U && !gFlags(6)  // A_KM: no split (rejected)
  val kcSh = log2Ceil(np.abufBytes).U - eshOf(gDtA)       // log2 kc
  val kc = (1.U << kcSh)(log2Ceil(np.abufBytes), 0)
  val kSplit = RegInit(false.B)
  val kFirst = Reg(Bool())
  val kRem = Reg(UInt(32.W))
  val kA = Reg(UInt(64.W)); val kSA = Reg(UInt(64.W)); val kB = Reg(UInt(64.W)); val kSB = Reg(UInt(64.W))
  val dScale = (1.U << (kcSh - 5.U + eshOf(gDtS)))(log2Ceil(np.abufBytes), 0)  // kc / 32 scales
  val dB = Mux(gFlags(0), resolved.s(17).pad(64) << kcSh,                         // B_KN: kc rows of ldb
    Mux(gDtB === Isa.NPU_DT_I4.U, kc >> 1, kc << eshOf(gDtB)))
  def kCmd(): EngineCmd = {
    val c = WireDefault(resolved)
    val fl = Mux(kFirst, gFlags, (gFlags | Isa.NPU_GF_ACCUM.U) & ~Isa.NPU_GF_BETA_VEC.U(8.W))
    c.s(0) := Cat(resolved.s(0)(31, 16), fl(7, 0), resolved.s(0)(7, 0))
    c.s(4) := Mux(kRem > kc, kc, kRem)
    for ((i, r) <- Seq(6 -> kA, 8 -> kSA, 10 -> kB, 12 -> kSB)) { c.s(i) := r(31, 0); c.s(i + 1) := r(63, 32) }
    when(!kFirst) {
      c.s(29) := "h3f800000".U
      when(!gFlags(4)) { c.s(26) := 0.U; c.s(27) := 0.U }  // the bias (no ALPHA_VEC vector)
    }
    c
  }
  val engCmd = Mux(kSplit, kCmd(), resolved)
  engines.foreach { e => e.cmd.valid := false.B; e.cmd.bits := engCmd }
  vxus.tail.foreach { v => v.io.cmd.valid := false.B; v.io.cmd.bits := engCmd }
  val pidx = desc(2)(5, 0)

  def nextDesc(): Unit = {
    perfDescs := perfDescs + 1.U
    descPtr := descPtr + Isa.NPU_DESC_BYTES.U
    descLeft := descLeft - 1.U
    state := Mux(descLeft === 1.U, sIdle, sFetch)
  }

  // after async descriptors only more VEC descriptors and P-register moves go ahead (a split's address fix-ups run
  // between its parts); anything else sees all their results and writes
  val vHold = vAsync && !allIdle && !(opc === Isa.NPU_OP_VEC.U || opc === Isa.NPU_OP_SETR.U || opc === Isa.NPU_OP_ADDR.U ||
    opc === Isa.NPU_OP_NOP.U || opc === Isa.NPU_OP_BARRIER.U)
  when(vAsync && allIdle) { vAsync := false.B }
  when(state === sDecode && !vHold) {
    switch(opc) {
      is(Isa.NPU_OP_NOP.U, Isa.NPU_OP_BARRIER.U) { nextDesc() }
      is(Isa.NPU_OP_SETR.U) { pregs(pidx) := Cat(desc(7), desc(6)); nextDesc() }
      is(Isa.NPU_OP_ADDR.U) { pregs(pidx) := pregs(pidx) + Cat(desc(7), desc(6)); nextDesc() }
      is(Isa.NPU_OP_LOADR.U) { state := sLoadR }
      is(Isa.NPU_OP_STORER.U) { state := sStoreR }
      is(Isa.NPU_OP_WAITR.U) { state := sWaitR }
      is(Isa.NPU_OP_GEMM.U, Isa.NPU_OP_VEC.U, Isa.NPU_OP_GATHER.U, Isa.NPU_OP_COPY2D.U) {
        active := engIdx
        state := sEngine
        when(opc === Isa.NPU_OP_GEMM.U && kLong) {
          kSplit := true.B; kFirst := true.B; kRem := resolved.s(4)
          kA := resolved.addr(6); kSA := resolved.addr(8); kB := resolved.addr(10); kSB := resolved.addr(12)
        }
      }
    }
    when(!(opc === Isa.NPU_OP_NOP.U || opc === Isa.NPU_OP_BARRIER.U || opc === Isa.NPU_OP_SETR.U ||
      opc === Isa.NPU_OP_ADDR.U || opc === Isa.NPU_OP_LOADR.U || opc === Isa.NPU_OP_STORER.U ||
      opc === Isa.NPU_OP_WAITR.U || opc === Isa.NPU_OP_GEMM.U || opc === Isa.NPU_OP_VEC.U || opc === Isa.NPU_OP_GATHER.U ||
      opc === Isa.NPU_OP_COPY2D.U)) {
      err := err | 1.U
      nextDesc()
    }
  }
  // LOADR: 8-byte read
  val lrSent = RegInit(false.B)
  when(state === sLoadR) {
    rdL.req.valid := !lrSent
    rdL.req.bits.addr := resolved.addr(6)
    rdL.req.bits.bytes := 8.U
    when(rdL.req.fire) { lrSent := true.B }
    rdL.resp.ready := lrSent
    when(rdL.resp.fire) {
      pregs(pidx) := rdL.resp.bits.data(63, 0)
      lrSent := false.B
      nextDesc()
    }
  }
  // WAITR: re-read an 8-byte word every s3 cycles until it reaches P[s2] (wrap-safe), at most s4 reads.
  // Everything earlier has drained (sEngineDrain) before the decode that enters here.
  val wtSent = RegInit(false.B)
  val wtGap = RegInit(0.U(32.W))
  val wtPolls = RegInit(0.U(32.W))
  when(state === sWaitR) {
    when(wtGap =/= 0.U) { wtGap := wtGap - 1.U }
    rdL.req.valid := !wtSent && wtGap === 0.U
    rdL.req.bits.addr := resolved.addr(6)
    rdL.req.bits.bytes := 8.U
    when(rdL.req.fire) { wtSent := true.B }
    rdL.resp.ready := wtSent
    when(rdL.resp.fire) {
      val polls = wtPolls + 1.U
      val reached = !(rdL.resp.bits.data(63, 0) - pregs(pidx))(63)
      val timeout = desc(4) =/= 0.U && polls >= desc(4)
      wtSent := false.B
      wtPolls := polls
      wtGap := Mux(desc(3) === 0.U, 32.U, desc(3))
      when(reached || timeout) {
        when(!reached) { err := err | Isa.NPU_ERR_WAIT_TIMEOUT.U }
        wtPolls := 0.U
        wtGap := 0.U
        nextDesc()
      }
    }
  }
  // STORER: 8-byte write, then wait for the ack
  val srReq = RegInit(false.B)
  val srData = RegInit(false.B)
  when(state === sStoreR) {
    wr0.req.valid := !srReq
    wr0.req.bits.addr := resolved.addr(6)
    wr0.req.bits.bytes := 8.U
    wr0.data.valid := !srData
    wr0.data.bits.data := pregs(pidx)
    wr0.data.bits.bytes := 8.U
    wr0.data.bits.last := true.B
    when(wr0.req.fire) { srReq := true.B }
    when(wr0.data.fire) { srData := true.B }
    when((srReq || wr0.req.fire) && (srData || wr0.data.fire)) {
      srReq := false.B
      srData := false.B
      state := sEngineDrain // reuse: wait for write acks
    }
  }
  // engines
  val launched = RegInit(false.B)
  val isV = active === eVxu.U
  when(state === sEngine && !isV) {
    val e = VecInit(engines.map(_.cmd.ready))
    engines.zipWithIndex.foreach { case (en, i) => en.cmd.valid := !launched && active === i.U }
    when(!launched && e(active)) { launched := true.B }
    val doneV = VecInit(engines.map(_.done))
    when(launched && doneV(active)) {
      launched := false.B
      state := sEngineDrain
      when(VecInit(engines.map(_.error))(active)) { err := err | 2.U }
    }
  }
  // VEC: the first free engine takes it; a descriptor without NPU_VF_ASYNC then waits for every engine
  val vFree = VecInit(vxus.zip(vBusy).map { case (v, b) => v.io.cmd.ready && !b })
  val vPick = PriorityEncoder(vFree.asUInt)
  val vFire = state === sEngine && isV && !launched && vFree.asUInt.orR
  val vAsyncDesc = NPU_D.flags(resolved.s(0))(Isa.NPU_VF_ASYNC_BIT)
  vxus.zipWithIndex.foreach { case (v, i) =>
    when(vFire && vPick === i.U) { v.io.cmd.valid := true.B; vBusy(i) := true.B }
    when(v.io.done) {
      vBusy(i) := false.B
      when(v.io.error) { err := err | 2.U }
    }
  }
  when(vFire) {
    when(vAsyncDesc) { vAsync := true.B; nextDesc() }.otherwise { launched := true.B }
  }
  when(state === sEngine && isV && launched && !vRunning) {
    launched := false.B
    state := sEngineDrain
  }
  when(state === sEngineDrain && allIdle) {
    when(kSplit && kRem > kc) {  // next K chunk
      kFirst := false.B
      kRem := kRem - kc
      kA := kA + np.abufBytes.U
      when(kSA =/= 0.U && !gFlags(3)) { kSA := kSA + dScale }
      kB := kB + dB
      when(kSB =/= 0.U && !gFlags(2)) { kSB := kSB + dScale }
      state := sEngine
    }.otherwise {
      kSplit := false.B
      nextDesc()
    }
  }
  when(dma.io.fault) { err := err | 4.U }

  // replies for GETR / FENCE (after all earlier work)
  when(state === sReply && allIdle) {
    seqResp.valid := true.B
    seqResp.bits.data := Mux(cur.funct === Isa.NPU_F_GETR.U, pregs(cur.a(5, 0)), err)
    when(seqResp.fire) {
      when(cur.funct === Isa.NPU_F_FENCE.U) { err := 0.U }
      state := sIdle
    }
  }

  io.mem.req.valid := false.B
  io.mem.req.bits := DontCare
  io.mem.s1_kill := false.B
  io.mem.s2_kill := false.B
  io.mem.s1_data := DontCare
  io.mem.keep_clock_enabled := false.B
  io.fpu_req.valid := false.B
  io.fpu_req.bits := DontCare
  io.fpu_resp.ready := true.B
}
