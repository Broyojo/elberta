package npu

import chisel3._
import chisel3.util._
import org.chipsalliance.cde.config.Parameters
import freechips.rocketchip.diplomacy._
import freechips.rocketchip.tilelink._
import freechips.rocketchip.rocket._
import freechips.rocketchip.tile.CoreModule
import freechips.rocketchip.util._

class NpuDma(val nRead: Int, val nWrite: Int, val p0: NpuParams, val deepRead: Seq[Int] = Nil)(implicit p: Parameters)
    extends LazyModule {
  val readSources = nRead * p0.dmaReadSlots
  val writeSources = nWrite * p0.dmaWriteSlots
  val node = TLClientNode(Seq(TLMasterPortParameters.v1(Seq(TLMasterParameters.v1(
    name = "npu-dma", sourceId = IdRange(0, readSources + writeSources))))))
  lazy val module = new Impl
  class Impl extends LazyModuleImp(this) {
    val (tl, edge) = node.out(0)
    val io = IO(new Bundle {
      val rd = Flipped(Vec(nRead, new DmaReadPort))
      val wr = Flipped(Vec(nWrite, new DmaWritePort))
      val ptw = new TLBPTWIO()(p)
      val status = Input(new MStatus)
      val flushTlb = Input(Bool())
      val writesIdle = Output(Bool())
      val readsIdle = Output(Bool())
      val readIdle = Output(Vec(nRead, Bool()))
      val fault = Output(Bool())
      val bytesRd = Output(UInt(64.W))
      val bytesWr = Output(UInt(64.W))
      val tlbMisses = Output(UInt(64.W))
    })
    require(edge.manager.beatBytes == Dma.lineBytes, s"NPU DMA expects 64B beats, got ${edge.manager.beatBytes}")
    val S = p0.dmaReadSlots
    val W = p0.dmaWriteSlots
    val pgIdx = 12

    // ------------------------------------------------------------- TLB --
    val tlb = Module(new TLB(false, log2Ceil(Dma.lineBytes), TLBConfig(nSets = 1, nWays = p0.tlbEntries))(edge, p))
    io.ptw <> tlb.io.ptw
    tlb.io.ptw.status := io.status
    tlb.io.kill := false.B
    tlb.io.sfence.valid := io.flushTlb
    tlb.io.sfence.bits := DontCare
    tlb.io.sfence.bits.rs1 := false.B
    tlb.io.sfence.bits.rs2 := false.B
    tlb.io.sfence.bits.hv := false.B
    tlb.io.sfence.bits.hg := false.B
    tlb.io.req.valid := false.B
    tlb.io.req.bits := DontCare
    tlb.io.req.bits.passthrough := false.B
    tlb.io.req.bits.size := log2Ceil(Dma.lineBytes).U
    tlb.io.req.bits.prv := io.status.prv
    tlb.io.req.bits.v := false.B

    val fault = RegInit(false.B)
    io.fault := fault
    val tlbMisses = RegInit(0.U(64.W))
    io.tlbMisses := tlbMisses

    // ---------------------------------------------------- read clients --
    class RdState extends Bundle {
      val active = Bool()
      val vline = UInt(64.W) // next line virtual address (aligned)
      val lines = UInt(32.W) // lines left to issue
    }
    class RdMeta extends Bundle {
      val off = UInt(6.W)
      val bytes = UInt(32.W)
    }
    val rdQ = io.rd.map(r => Queue(r.req, 2))
    val rst = RegInit(VecInit(Seq.fill(nRead)(0.U.asTypeOf(new RdState))))
    // the next request of each client, accepted while the current one still issues lines and loaded into rst in the
    // cycle its last line issues: one-line requests (a K x N GEMM operand row, a scale row) issue back to back instead
    // of one every other cycle
    val rnx = RegInit(VecInit(Seq.fill(nRead)(0.U.asTypeOf(new RdState))))
    val rdDone = Wire(Vec(nRead, Bool()))  // rst takes rnx this cycle (rnx can take the next request now)
    // one entry per request until its last byte is delivered, so this depth bounds the requests in flight per client:
    // with 4, a GEMM B stream (512 B requests) kept 32 lines in flight and its scale stream (one-line requests) 4,
    // which at a 112-cycle memory latency capped a W4A8 weight stream at ~21 B/cycle; with 32, a stream of one-line
    // requests (attention P.V over a K x N V cache) kept 32 lines in flight against the 64-128 the buffer holds. The
    // GEMM B client (deepRead) gets one entry per slot: at 64, one-line K x N rows (an int4 V cache, or any row of a
    // 32-column n-group) stalled at 64 per memory latency (0.57 rows/cycle at 112 cycles, engine unit test)
    val metaQ = Seq.tabulate(nRead)(c => Module(new Queue(new RdMeta, if (deepRead.contains(c)) S else S min 64)))
    // Reorder buffer: one synchronous-read memory per read client (an SRAM macro in layout, instead of S x 512
    // flops behind a read mux, which post-route was the SoC's worst path). A read pointer prefetches valid lines
    // in order into a 2-entry skid queue that the realigner consumes. Lines whose translation faulted are not
    // written; robZero makes them read as zeros (one write port).
    val robData = Seq.fill(nRead)(SyncReadMem(S, UInt(Dma.lineBits.W)))
    val robZero = RegInit(VecInit(Seq.fill(nRead)(0.U(S.W))))
    val robValid = RegInit(VecInit(Seq.fill(nRead)(VecInit(Seq.fill(S)(false.B)))))
    val robHead = RegInit(VecInit(Seq.fill(nRead)(0.U(log2Ceil(S).W))))
    val robTail = RegInit(VecInit(Seq.fill(nRead)(0.U(log2Ceil(S).W))))
    val robCount = RegInit(VecInit(Seq.fill(nRead)(0.U(log2Ceil(S + 1).W))))

    for (c <- 0 until nRead) {
      val q = rdQ(c)
      metaQ(c).io.enq.valid := false.B
      metaQ(c).io.enq.bits.off := q.bits.addr(5, 0)
      metaQ(c).io.enq.bits.bytes := q.bits.bytes
      q.ready := (!rnx(c).active || rdDone(c)) && metaQ(c).io.enq.ready
      when(q.fire) {
        val first = q.bits.addr(63, 6)
        val last = (q.bits.addr + q.bits.bytes - 1.U)(63, 6)
        rnx(c).active := true.B
        rnx(c).vline := Cat(first, 0.U(6.W))
        rnx(c).lines := last - first + 1.U
        metaQ(c).io.enq.valid := true.B
      }
    }

    // ---------------------------------------------------- write clients --
    class WrState extends Bundle {
      val active = Bool()
      val vline = UInt(64.W)
      val line = UInt(32.W)  // index of next line to emit
      val lines = UInt(32.W)
      val off = UInt(6.W)
      val bytes = UInt(32.W)
      val prev = UInt(Dma.lineBits.W) // previous stream beat
      val consumed = UInt(32.W) // stream beats consumed
      val beats = UInt(32.W)    // stream beats in request
    }
    val wrQ = io.wr.map(w => Queue(w.req, 2))
    // the beat feeding the byte realignment comes from a register (no queue-head mux before the 512-bit shift)
    val wdQ = io.wr.map(w => Queue(Queue(w.data, 2), 1, pipe = true))
    val wst = RegInit(VecInit(Seq.fill(nWrite)(0.U.asTypeOf(new WrState))))
    val wInUse = RegInit(VecInit(Seq.fill(nWrite)(0.U(W.W))))
    for (c <- 0 until nWrite) {
      val q = wrQ(c)
      q.ready := !wst(c).active
      when(q.fire) {
        val first = q.bits.addr(63, 6)
        val last = (q.bits.addr + q.bits.bytes - 1.U)(63, 6)
        wst(c).active := true.B
        wst(c).vline := Cat(first, 0.U(6.W))
        wst(c).line := 0.U
        wst(c).lines := last - first + 1.U
        wst(c).off := q.bits.addr(5, 0)
        wst(c).bytes := q.bits.bytes
        wst(c).prev := 0.U
        wst(c).consumed := 0.U
        wst(c).beats := (q.bits.bytes + 63.U) >> 6
      }
    }

    // compute the line a write client would emit now (needs the next stream beat
    // unless the stream is exhausted) and its byte mask
    def wrLine(c: Int): (Bool, UInt, UInt, Bool) = {
      val s = wst(c)
      val needBeat = s.consumed < s.beats
      // line k covers stream bytes [64k - off, 64k - off + 64): needs beat k (if it exists)
      val haveBeat = !needBeat || wdQ(c).valid
      val cur = Mux(needBeat, wdQ(c).bits.data, 0.U(Dma.lineBits.W))
      val cat = Cat(cur, s.prev) // 1024 bits: [prev | cur]
      val shifted = (cat << (s.off << 3))(2 * Dma.lineBits - 1, Dma.lineBits) // upper half
      val lineData = Mux(s.off === 0.U, cur, shifted)
      val startB = Mux(s.line === 0.U, s.off, 0.U)
      val endAbs = s.off +& s.bytes // bytes from the first line base
      val lineEnd = Mux(s.line === s.lines - 1.U, endAbs - (s.line << 6), 64.U)
      val maskLo = (~0.U(64.W)) << startB
      val maskHi = ((1.U(65.W) << lineEnd(6, 0)) - 1.U)(63, 0)
      val mask = maskLo(63, 0) & maskHi
      // with off == 0, line k uses beat k exactly; with off > 0 line k uses beat k (and prev)
      (s.active && haveBeat, lineData, mask, needBeat)
    }

    // ------------------------------------------------- issue arbitration --
    // Requesters: read clients (need ROB slot) then write clients (need a source).
    val nReq = nRead + nWrite
    val l0Valid = RegInit(VecInit(Seq.fill(nReq)(false.B)))
    val l0Vpn = Reg(Vec(nReq, UInt(52.W)))
    val l0Ppn = Reg(Vec(nReq, UInt(52.W)))
    when(io.flushTlb) { l0Valid.foreach(_ := false.B) }

    val rdWant = VecInit((0 until nRead).map(c => rst(c).active && robCount(c) =/= S.U))
    // each write client realigns its next line into a register (data, mask, virtual address) one cycle before it
    // can issue: the 1024-bit byte shift and the A-channel / TileLink buffer are in different cycles (post-route,
    // write-data register -> shift -> A buffer was the SoC's worst path, -0.10 ns at 1 GHz)
    class PrepLine extends Bundle {
      val data = UInt(Dma.lineBits.W)
      val mask = UInt(Dma.lineBytes.W)
      val vaddr = UInt(64.W)
    }
    val plValid = RegInit(VecInit(Seq.fill(nWrite)(false.B)))
    val pl = Reg(Vec(nWrite, new PrepLine))
    val wrInfo = (0 until nWrite).map(wrLine)
    val wrFree = (0 until nWrite).map(c => !wInUse(c).andR)
    val wrWant = VecInit((0 until nWrite).map(c => plValid(c) && wrFree(c)))
    val want = VecInit(rdWant ++ wrWant)
    val vaddr = VecInit((0 until nRead).map(c => rst(c).vline) ++ (0 until nWrite).map(c => pl(c).vaddr))

    val rr = RegInit(0.U(log2Ceil(nReq max 2).W))
    val order = VecInit((0 until nReq).map(i => ((rr +& i.U) % nReq.U)(log2Ceil(nReq max 2) - 1, 0)))
    val anyWant = want.asUInt.orR
    val selIdx = PriorityMux(order.map(want(_)), order)
    val va = vaddr(selIdx)
    val vpn = va(63, pgIdx)
    val l0Hit = l0Valid(selIdx) && l0Vpn(selIdx) === vpn
    tlb.io.req.valid := anyWant && !l0Hit
    tlb.io.req.bits.vaddr := va
    tlb.io.req.bits.cmd := Mux(selIdx < nRead.U, M_XRD, M_XWR)
    val tlbOk = tlb.io.req.valid && !tlb.io.resp.miss
    val tlbFault = tlbOk && Mux(selIdx < nRead.U, tlb.io.resp.pf.ld || tlb.io.resp.ae.ld, tlb.io.resp.pf.st || tlb.io.resp.ae.st)
    when(tlb.io.req.valid && tlb.io.resp.miss) { tlbMisses := tlbMisses + 1.U }
    val paddr = Mux(l0Hit, Cat(l0Ppn(selIdx), va(pgIdx - 1, 0)), tlb.io.resp.paddr)
    val translated = anyWant && (l0Hit || tlbOk)
    when(tlbOk && !tlbFault) {
      l0Valid(selIdx) := true.B
      l0Vpn(selIdx) := vpn
      l0Ppn(selIdx) := tlb.io.resp.paddr >> pgIdx
    }
    when(tlbFault) { fault := true.B }

    // A channel
    val isRd = selIdx < nRead.U
    val rdc = selIdx(log2Ceil(nReq max 2) - 1, 0)
    val wrc = (selIdx - nRead.U)(log2Ceil(nReq max 2) - 1, 0)
    val rdSource = (rdc * S.U) + robTail(rdc)
    val wrSlot = PriorityEncoder(~wInUse(wrc))
    val wrSource = readSources.U + wrc * W.U + wrSlot
    val wrData = pl(wrc).data
    val wrMask = pl(wrc).mask
    val wrFull = wrMask.andR
    val getMsg = edge.Get(rdSource, paddr, log2Ceil(Dma.lineBytes).U)._2
    val putFull = edge.Put(wrSource, paddr, log2Ceil(Dma.lineBytes).U, wrData)._2
    val putPart = edge.Put(wrSource, paddr, log2Ceil(Dma.lineBytes).U, wrData, wrMask)._2
    tl.a.valid := translated && !tlbFault
    tl.a.bits := Mux(isRd, getMsg, Mux(wrFull, putFull, putPart))
    val issued = (tl.a.fire) || (translated && tlbFault) // faulting lines are dropped (reads -> zeros)
    // hit under miss: a client whose translation misses also passes its turn on, so while the TLB walks (and answers
    // hits meanwhile) the other clients keep issuing; with priority kept, the whole DMA waited out every page walk
    // (v3 FPGA: 9-21 % of decode busy cycles with 4 KB-mapped weights)
    when(issued || (tlb.io.req.valid && tlb.io.resp.miss)) { rr := Mux(selIdx === (nReq - 1).U, 0.U, selIdx + 1.U) }

    val bytesRd = RegInit(0.U(64.W))
    val bytesWr = RegInit(0.U(64.W))
    io.bytesRd := bytesRd
    io.bytesWr := bytesWr

    for (c <- 0 until nRead) {
      val fire = issued && isRd && rdc === c.U
      // the staged request takes over when the current one is done or issues its last line now, and a request accepted
      // in the same cycle refills rnx (one-line requests issue every cycle; requests stay in order)
      val done = !rst(c).active || (fire && rst(c).lines === 1.U)
      rdDone(c) := done
      when(done) {
        rst(c) := rnx(c)
        when(!rdQ(c).fire) { rnx(c).active := false.B }
      }
      when(fire) {
        when(rst(c).lines =/= 1.U) {
          rst(c).vline := rst(c).vline + 64.U
          rst(c).lines := rst(c).lines - 1.U
        }
        robTail(c) := robTail(c) + 1.U
        when(tlbFault) { robValid(c)(robTail(c)) := true.B }
      }
    }
    for (c <- 0 until nWrite) {
      val fire = issued && !isRd && wrc === c.U
      when(fire) { bytesWr := bytesWr + PopCount(wrMask) }
      // prepare the next line when the register is empty or issues now
      val (lineOk, lineData, lineMask, needBeat) = wrInfo(c)
      val prep = lineOk && (!plValid(c) || fire)
      wdQ(c).ready := prep && needBeat
      when(fire) { plValid(c) := false.B }
      when(prep) {
        val s = wst(c)
        plValid(c) := true.B
        pl(c).data := lineData
        pl(c).mask := lineMask
        pl(c).vaddr := s.vline + (s.line << 6)
        when(needBeat) { s.prev := wdQ(c).bits.data; s.consumed := s.consumed + 1.U }
        s.line := s.line + 1.U
        when(s.line === s.lines - 1.U) { s.active := false.B }
      }
    }

    // D channel
    tl.d.ready := true.B
    val dSrc = tl.d.bits.source
    val dIsRd = dSrc < readSources.U
    for (c <- 0 until nRead) {
      val dHit = tl.d.fire && dIsRd && (dSrc / S.U) === c.U
      val slot = (dSrc % S.U)(log2Ceil(S) - 1, 0)
      // write data gated by this client's hit: the reorder buffers are flops in layout (16 x 512, below the macro
      // depth), and with the shared D bus on every buffer's D pins each response beat toggled 7 x 8192 flop inputs
      // (P&R v9 gate-level SAIF: 0.23 toggles / bit / cycle into a buffer written twice, 31 mW for the seven)
      val wData = tl.d.bits.data & Fill(Dma.lineBits, dHit)
      when(dHit) {
        robData(c).write(slot, wData)
        robValid(c)(slot) := true.B
        bytesRd := bytesRd + 64.U
      }
      // zero flag: set for a faulting line issued now, cleared for a line filled now (different slots)
      val zSet = Mux(issued && isRd && rdc === c.U && tlbFault, UIntToOH(robTail(c), S), 0.U(S.W))
      val zClr = Mux(dHit, UIntToOH(slot, S), 0.U(S.W))
      robZero(c) := (robZero(c) | zSet) & ~zClr
    }
    // single update per cycle: set the slot issued now, clear the slot acked now
    for (c <- 0 until nWrite) {
      val ws = dSrc - readSources.U
      val setM = Mux(tl.a.fire && !isRd && wrc === c.U, UIntToOH(wrSlot, W), 0.U(W.W))
      val clrM = Mux(tl.d.fire && !dIsRd && (ws / W.U) === c.U, UIntToOH((ws % W.U)(log2Ceil(W) - 1, 0), W), 0.U(W.W))
      wInUse(c) := (wInUse(c) | setM) & ~clrM
    }
    // note: wInUse set and clear in the same cycle for different slots is fine;
    // the same slot cannot be both issued and acked in one cycle.

    // ------------------------------------------------- read realignment --
    val pops = Wire(Vec(nRead, Bool()))
    val respBusy = Wire(Vec(nRead, Bool()))
    for (c <- 0 until nRead) {
      // the realigned beat is registered before it leaves the DMA (one-entry pipe queue: full throughput): the
      // ROB read + 1024-bit byte shift and the wires to the engines are in different cycles (post-route, the
      // unregistered path into the GEMM C/bias buffers was the SoC's worst path, -0.67 ns at 1 GHz)
      val respQ = Module(new Queue(new DmaBeat, 1, pipe = true))
      io.rd(c).resp <> respQ.io.deq
      respBusy(c) := respQ.io.count =/= 0.U
      val out = respQ.io.enq
      val m = metaQ(c).io.deq
      val linesInReq = ((m.bits.off +& m.bits.bytes + 63.U) >> 6)
      val beatsInReq = (m.bits.bytes + 63.U) >> 6
      val havePrev = RegInit(false.B)
      val prev = Reg(UInt(Dma.lineBits.W))
      val linesTaken = RegInit(0.U(32.W))
      val beatsOut = RegInit(0.U(32.W))
      // in-order prefetch of valid ROB lines (1-cycle SRAM read) into the skid queue
      val rdPtr = RegInit(0.U(log2Ceil(S).W))
      // a three-entry queue into a one-entry head register, so the realigner reads its head line from a register (no
      // entry mux before the 1024-bit shift; post-route, skid head -> shift -> respQ was at -0.09 ns). A read issues
      // while head + queue + the SRAM read in flight hold fewer than four lines; the count does not see this cycle's
      // pop (no realigner -> SRAM-enable path), so four lines of room are needed for a line every cycle (with three, the
      // head ran empty one cycle in four: one read client streamed 0.74 lines/cycle; with two, one every other cycle)
      val skidIn = Module(new Queue(UInt(Dma.lineBits.W), 3))
      val skid = Module(new Queue(UInt(Dma.lineBits.W), 1, pipe = true))
      skid.io.enq <> skidIn.io.deq
      val inflight = RegInit(false.B)
      val issueRd = robValid(c)(rdPtr) && (skidIn.io.count +& skid.io.count +& inflight.asUInt) < 4.U
      val rdData = robData(c).read(rdPtr, issueRd)
      // the zero flag gates the whole 512-bit line into the skid queue: one register per 64 bits (P&R v12: one
      // register fanning out to all 512 data bits was the worst reg->reg path, -0.04 ns)
      val rdZero = Seq.fill(Dma.lineBits / 64)(RegNext(robZero(c)(rdPtr)))
      rdZero.foreach(dontTouch(_))
      when(issueRd) { rdPtr := rdPtr + 1.U }
      inflight := issueRd
      skidIn.io.enq.valid := inflight
      skidIn.io.enq.bits := Cat((Dma.lineBits / 64 - 1 to 0 by -1).map(i => Mux(rdZero(i), 0.U(64.W), rdData(64 * i + 63, 64 * i))))
      val headValid = skid.io.deq.valid
      val headData = skid.io.deq.bits
      val needNext = linesTaken < linesInReq
      // fill prev with the first line
      val popLine = WireDefault(false.B)
      when(m.valid && !havePrev && headValid) {
        popLine := true.B
        prev := headData
        havePrev := true.B
        linesTaken := 1.U
      }
      val nextAvail = linesTaken < linesInReq && headValid
      val canEmit = m.valid && havePrev && (!(linesTaken < linesInReq) || nextAvail)
      val cat = Cat(Mux(linesTaken < linesInReq, headData, 0.U(Dma.lineBits.W)), prev)
      val shifted = (cat >> (m.bits.off << 3))(Dma.lineBits - 1, 0)
      val remaining = m.bits.bytes - (beatsOut << 6)
      out.valid := canEmit
      out.bits.data := shifted
      out.bits.bytes := Mux(remaining > 64.U, 64.U, remaining)
      out.bits.last := beatsOut === beatsInReq - 1.U
      m.ready := out.fire && out.bits.last
      when(out.fire) {
        beatsOut := beatsOut + 1.U
        when(linesTaken < linesInReq) {
          popLine := true.B
          prev := headData
          linesTaken := linesTaken + 1.U
        }
        when(out.bits.last) {
          havePrev := false.B
          beatsOut := 0.U
          linesTaken := 0.U
          // every line of this request is consumed, so the head line is the next request's first: take it now
          // instead of in a fill cycle of its own (one per request: 1 in 9 cycles of a 512-byte weight stream, 1 in 2
          // of one-line requests)
          when(!(linesTaken < linesInReq) && headValid) {
            popLine := true.B
            prev := headData
            havePrev := true.B
            linesTaken := 1.U
          }
        }
      }
      // An unaligned request spans beats+1 lines; the extra line is consumed when the
      // last beat is emitted (linesTaken reaches linesInReq above).  When off == 0 and
      // the request is a whole number of lines, beats == lines.
      pops(c) := popLine
      skid.io.deq.ready := popLine
      when(popLine) {
        robValid(c)(robHead(c)) := false.B
        robHead(c) := robHead(c) + 1.U
      }
    }
    // ROB occupancy: allocate at issue, free when the realigner pops the line
    for (c <- 0 until nRead) {
      val alloc = issued && isRd && rdc === c.U
      robCount(c) := robCount(c) + alloc.asUInt - pops(c).asUInt
    }

    for (c <- 0 until nWrite) io.wr(c).done := !wst(c).active && !plValid(c) && !wrQ(c).valid && wInUse(c) === 0.U
    io.writesIdle := io.wr.map(_.done).foldLeft(true.B)(_ && _)
    for (c <- 0 until nRead) io.readIdle(c) := !rst(c).active && !rnx(c).active && !rdQ(c).valid && !metaQ(c).io.deq.valid && !respBusy(c)
    io.readsIdle := io.readIdle.asUInt.andR
  }
}
