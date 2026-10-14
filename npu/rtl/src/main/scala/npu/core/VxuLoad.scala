package npu

import chisel3._
import chisel3.util._

/** One LD access issued by the prefetch walker: `v` valid elements (1..256),
  * contiguous (one request of v*esz bytes) or broadcast (one element). */
class VxuLdRec extends Bundle {
  val v = UInt(9.W)
  val bcast = Bool()
}

/** Input-stream converter: turns the DMA byte stream of each LD access into
  * ceil(v/VL) lane-words of VL binary32 values (lanes >= v are 0), in order.
  * Per cycle it converts one group of G = min(VL, 64/esz) elements of the
  * current 64-byte beat (load_elem conversions of npusim.cpp). */
class VxuLoadConv(VL: Int) extends Module {
  val io = IO(new Bundle {
    val dt = Input(UInt(4.W))
    val rec = Flipped(Decoupled(new VxuLdRec))
    val beat = Flipped(Decoupled(new DmaBeat))
    val out = Decoupled(Vec(VL, UInt(32.W)))
    val idle = Output(Bool())
  })
  import VxuFp._
  val L1 = log2Ceil(VL)
  val dt = io.dt
  val sizes = Seq(1, 2, 4, 8)
  val cls = VecInit(
    dt === Isa.NPU_DT_I8.U || dt === Isa.NPU_DT_U8.U,
    dt === Isa.NPU_DT_BF16.U || dt === Isa.NPU_DT_F16.U,
    !(dt === Isa.NPU_DT_I8.U || dt === Isa.NPU_DT_U8.U || dt === Isa.NPU_DT_BF16.U || dt === Isa.NPU_DT_F16.U ||
      dt === Isa.NPU_DT_I64.U),
    dt === Isa.NPU_DT_I64.U)
  def gOf(esz: Int) = math.min(VL, 64 / esz)

  val e = RegInit(0.U(9.W)) // elements of the current record already produced
  val gIdx = RegInit(0.U(3.W)) // group within the beat
  val sub = RegInit(0.U(3.W)) // group within the lane-word
  val asm = RegInit(VecInit(Seq.fill(VL)(0.U(32.W))))
  val v = io.rec.bits.v

  // converted group per size class
  val data = io.beat.bits.data
  def cvt(ci: Int, x: UInt): UInt = ci match {
    case 0 => Mux(dt === Isa.NPU_DT_I8.U, sintToF32(x), uintToF32(x, false.B))
    case 1 => Mux(dt === Isa.NPU_DT_BF16.U, bf16ToF32(x), f16ToF32(x))
    case 2 => Mux(dt === Isa.NPU_DT_I32.U, sintToF32(x), x)
    case _ => sintToF32(x)
  }
  def conv(ci: Int): Seq[UInt] = {
    val esz = sizes(ci)
    val G = gOf(esz)
    val wb = G * esz * 8
    val grp = (data >> (gIdx * wb.U))(wb - 1, 0)
    (0 until G).map(i => cvt(ci, grp(esz * 8 * i + esz * 8 - 1, esz * 8 * i)))
  }
  val cv = (0 until 4).map(conv)
  val G = Mux1H(cls, sizes.map(s => gOf(s).U(7.W)))
  val gpb = Mux1H(cls, sizes.map(s => (64 / (gOf(s) * s) - 1).U(3.W))) // groups per beat - 1
  val gpw = Mux1H(cls, sizes.map(s => (VL / gOf(s) - 1).U(3.W))) // groups per lane-word - 1

  // contiguous: merge the current group into the lane-word being assembled
  val newWord = Wire(Vec(VL, UInt(32.W)))
  for (l <- 0 until VL) {
    val opts = (0 until 4).map { ci =>
      val Gc = gOf(sizes(ci))
      val i = l % Gc
      val hit = (l / Gc).U === sub
      (hit, Mux(e + i.U < v, cv(ci)(i), 0.U))
    }
    val hit = Mux1H(cls, opts.map(_._1))
    val value = Mux1H(cls, opts.map(_._2))
    newWord(l) := Mux(hit, value, asm(l))
  }
  val eNext = e +& G
  val recDone = eNext >= v
  val wordDone = sub === gpw || recDone
  val beatDone = gIdx === gpb || recDone

  // broadcast: latch the element at byte `boff` of the beat (merged requests
  // pack consecutive broadcast elements), then emit ceil(v/VL) lane-words
  val bPhase = RegInit(false.B)
  val bVal = Reg(UInt(32.W))
  val bw = RegInit(0.U(6.W))
  val boff = RegInit(0.U(7.W))
  val bLast = Cat(bw +& 1.U, 0.U(L1.W)) >= v
  val bWord = VecInit((0 until VL).map(l => Mux(Cat(bw, l.U(L1.W)) < v, bVal, 0.U)))
  val bsh = data >> Cat(boff(5, 0), 0.U(3.W))
  val bElem = Mux1H(cls, (0 until 4).map(ci => cvt(ci, bsh(sizes(ci) * 8 - 1, 0))))
  val bEsz = Mux1H(cls, sizes.map(_.U(7.W)))
  val bPop = boff +& bEsz >= io.beat.bits.bytes
  val active = io.rec.valid
  val isB = io.rec.bits.bcast
  val step = active && !isB && io.beat.valid && (!wordDone || io.out.ready)
  io.out.valid := active && Mux(isB, bPhase, io.beat.valid && wordDone)
  io.out.bits := Mux(isB, bWord, newWord)
  io.beat.ready := Mux(isB, active && !bPhase && bPop, step && beatDone)
  io.rec.ready := Mux(isB, bPhase && io.out.ready && bLast, step && recDone)
  io.idle := !io.rec.valid

  when(step) {
    e := Mux(recDone, 0.U, eNext)
    sub := Mux(wordDone, 0.U, sub + 1.U)
    gIdx := Mux(beatDone, 0.U, gIdx + 1.U)
    asm := Mux(wordDone, VecInit(Seq.fill(VL)(0.U(32.W))), newWord)
  }
  when(active && isB && !bPhase && io.beat.valid) {
    bVal := bElem
    bPhase := true.B
    bw := 0.U
    boff := Mux(bPop, 0.U, boff + bEsz)
  }
  when(active && isB && bPhase && io.out.ready) {
    bw := bw + 1.U
    when(bLast) { bPhase := false.B }
  }
}
