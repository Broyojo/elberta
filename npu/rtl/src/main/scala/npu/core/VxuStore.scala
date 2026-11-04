package npu

import chisel3._
import chisel3.util._

/** One ST access: `cnt` elements of out-stream `o`, packed from the lane-words
  * that the pipeline pushed (ceil(cnt/VL) of them), or a single element
  * (column stride 0: only the last element is visible) taken from lane `lane`. */
class VxuStRec extends Bundle {
  val o = UInt(1.W)
  val cnt = UInt(9.W)
  val single = Bool()
  val lane = UInt(6.W)
}
class VxuWrReq extends Bundle {
  val o = UInt(1.W)
  val addr = UInt(64.W)
  val bytes = UInt(32.W)
}

/** Output path: converts binary32 lanes to the stream dtype (store_elem of
  * npusim.cpp: RNE to bf16/f16, truncate+saturate to ints, NaN -> 0) and packs
  * them into 64-byte beats, G = min(VL, 128/nibbles) elements per cycle (int4: two per byte, low nibble
  * first). */
class VxuStoreDrain(VL: Int) extends Module {
  val io = IO(new Bundle {
    val dt = Input(Vec(2, UInt(4.W)))
    val rec = Flipped(Decoupled(new VxuStRec))
    val data = Flipped(Decoupled(Vec(VL, UInt(32.W))))
    val out = Vec(2, Decoupled(UInt(512.W)))
    val idle = Output(Bool())
  })
  import VxuFp._
  val L1 = log2Ceil(VL)
  val sizes = Seq(1, 2, 4, 8, 16)  // nibbles per element
  def gOf(nsz: Int) = math.min(VL, 128 / nsz)
  val o = io.rec.bits.o
  val dt = io.dt(o)
  val cls = VecInit(
    dt === Isa.NPU_DT_I4.U,
    dt === Isa.NPU_DT_I8.U || dt === Isa.NPU_DT_U8.U,
    dt === Isa.NPU_DT_BF16.U || dt === Isa.NPU_DT_F16.U,
    !(dt === Isa.NPU_DT_I4.U || dt === Isa.NPU_DT_I8.U || dt === Isa.NPU_DT_U8.U || dt === Isa.NPU_DT_BF16.U ||
      dt === Isa.NPU_DT_F16.U || dt === Isa.NPU_DT_I64.U),
    dt === Isa.NPU_DT_I64.U)
  val nszL = Mux1H(cls, Seq(0.U(3.W), 1.U, 2.U, 3.U, 4.U))  // log2 nibbles per element

  // 3 entries: a full beat reaches its queue a cycle after it is assembled (fb below), so a beat is assembled only while
  // its queue has room for it beside one still in flight
  val oq = Seq.fill(2)(Module(new Queue(UInt(512.W), 3)))
  for (p <- 0 until 2) io.out(p) <> oq(p).io.deq

  val e = RegInit(0.U(9.W))
  val sub = RegInit(0.U(3.W))
  val beat = RegInit(0.U(512.W))
  val single = io.rec.bits.single
  val cnt = Mux(single, 1.U, io.rec.bits.cnt)
  val lw = io.data.bits

  def conv(ci: Int): UInt = {
    val G = gOf(sizes(ci))
    val lanes = (0 until G).map { i =>
      val x = if (i == 0) {
        val sel = VecInit((0 until VL / G).map(s => lw(s * G)))(sub)
        Mux(single, lw(io.rec.bits.lane(L1 - 1, 0)), sel)
      } else VecInit((0 until VL / G).map(s => lw(s * G + i)))(sub)
      ci match {
        case 0 => f32ToIntSat(x, 4, -8, 7, 4)
        case 1 => Mux(dt === Isa.NPU_DT_I8.U, f32ToIntSat(x, 8, -128, 127, 8), f32ToIntSat(x, 8, 0, 255, 8))
        case 2 => Mux(dt === Isa.NPU_DT_BF16.U, f32ToBf16(x), f32ToF16(x))
        case 3 => Mux(dt === Isa.NPU_DT_I32.U, f32ToIntSat(x, 31, -(BigInt(1) << 31), (BigInt(1) << 31) - 1, 32), x)
        case _ => f32ToIntSat(x, 63, -BigInt("9200000000000000000"), BigInt("9200000000000000000"), 64)
      }
    }
    Cat(lanes.reverse)
  }
  val grp = Mux1H(cls, (0 until 5).map(ci => conv(ci).pad(512)))
  val G = Mux1H(cls, sizes.map(s => gOf(s).U(7.W)))
  val gpw = Mux1H(cls, sizes.map(s => (VL / gOf(s) - 1).U(3.W)))
  val eNext = e +& G
  val recDone = eNext >= cnt
  val wordDone = sub === gpw || recDone
  // stage 2 (registered): place the converted group at its nibble offset in the beat and emit full beats.
  // The staging-SRAM read -> lane select -> conversion and the 512-bit shift are a cycle each.
  class Grp extends Bundle {
    val grp = UInt(512.W)
    val nibOff = UInt(7.W)
    val full = Bool()
    val o = UInt(1.W)
  }
  val pq = Module(new Queue(new Grp, 1, pipe = true))
  val step = io.rec.valid && io.data.valid && pq.io.enq.ready
  pq.io.enq.valid := io.rec.valid && io.data.valid
  pq.io.enq.bits.grp := grp
  pq.io.enq.bits.nibOff := (e << nszL)(6, 0)
  pq.io.enq.bits.full := (eNext << nszL)(6, 0) === 0.U || recDone
  pq.io.enq.bits.o := o
  io.data.ready := step && wordDone
  io.rec.ready := step && recDone
  when(step) {
    e := Mux(recDone, 0.U, eNext)
    sub := Mux(wordDone, 0.U, sub + 1.U)
  }
  val g2 = pq.io.deq.bits
  val newBeat = beat | (g2.grp << Cat(g2.nibOff, 0.U(2.W)))(511, 0)
  // a full beat goes through fb, a register with no enable (and so no clock gate), into its queue a cycle later: the
  // 512-bit shift's path ends at an ungated flop instead of the queue's clock-gated entries, whose hold fixes made it
  // setup-critical in the four-engine SoC (P&R v17: -0.35 ns, chains of delay cells after the shift)
  val fv = RegInit(false.B)
  val fo = Reg(UInt(1.W))
  val fb = Reg(UInt(512.W))
  val held = VecInit((0 until 2).map(p => (fv && fo === p.U).asUInt))
  val qRoom = VecInit((0 until 2).map(p => oq(p).io.count +& held(p) < 3.U))
  val qReady = Mux(g2.o === 0.U, qRoom(0), qRoom(1))
  val step2 = pq.io.deq.valid && (!g2.full || qReady)
  pq.io.deq.ready := step2
  fv := step2 && g2.full
  fo := g2.o
  fb := newBeat
  for (p <- 0 until 2) {
    oq(p).io.enq.valid := fv && fo === p.U
    oq(p).io.enq.bits := fb
  }
  when(step2) { beat := Mux(g2.full, 0.U, newBeat) }
  io.idle := !io.rec.valid && !pq.io.deq.valid && !fv && !oq(0).io.deq.valid && !oq(1).io.deq.valid
}
