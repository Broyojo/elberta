"""Hardware performance / energy / area / cost model of the SoC.

Parameters marked CAL are meant to be replaced by measured values:
  * per-unit area and energy at 28 nm come from Design Compiler synthesis of
    our RTL with the TSMC 28HPC+ libraries (see model/calib.json, written by
    the synthesis flow) -- the defaults below are pre-synthesis estimates;
  * DMA/DRAM efficiency comes from RTL simulation of the NPU streaming engine.
Everything else is sourced in docs/research/cost_energy_inputs.md.
"""
import json
import math
import os
from dataclasses import dataclass, field, replace
from typing import Dict, List

from workloads import Op

# ------------------------------------------------------------ technology ----
# logic area scale (relative to 28nm) and energy scale, SRAM macro density,
# wafer price, D0, mask+design NRE ($M).  docs/research/cost_energy_inputs.md
# N6 logic: the same RTL synthesised with TSMC N7 SVT cells (TT 0.75 V) takes 0.144x the 28 nm area and
# 0.385x the energy per operation under the same switching activity (npu/syn/out/vxu_l8_n7gc, gemm_m2n4_n7gc
# agree within 1 %).  That RTL closes ~1 GHz with SVT cells at 0.75 V and ~1.35 GHz unretimed with LVT at
# 0.85 V for 1.41x the energy.  At 28 nm retiming removed 0.11 ns of 1 ns from the same HardFloat paths
# (vxu_l32_fast -> vxu_l32_1g); applied to N7 LVT that gives ~1.45 GHz, the product clock at N6 (LVT,
# 0.85 V, retimed) at 0.385 x 1.41 = 0.54.  (DC's own retiming at N7 merged stages across the HardFloat
# submodules and did worse, -0.79 ns at 0.667 ns, so 1.45 is a 28 nm-calibrated estimate.)  N6 is taken equal to N7 (conservative); N4/N3 from published ratios to N7
# (~0.7x, ~0.57x energy); N12 between 28 nm and N7 (estimate).
# N6 SRAM: TSMC N7 HD SP macros measure 0.046 um2/bit incl. periphery (21.5 Mb/mm2); 24.7 here because
# area_breakdown() adds 15 % periphery on top.
NODES = {
    #       logic_area  energy  sram_Mb_mm2  wafer$  D0     nre_M  phy_mm2_per_64b  fmax_GHz
    "N28": dict(la=1.00, en=1.00, spm_pj=0.18, sram=4.1, wafer=3000, d0=0.06, nre=15, phy=9.5, fmax=1.0),
    "N12": dict(la=0.42, en=0.60, spm_pj=0.11, sram=8.5, wafer=5500, d0=0.07, nre=25, phy=8.5, fmax=1.3),
    "N6":  dict(la=0.144, en=0.54, spm_pj=0.05, sram=24.7, wafer=9500, d0=0.08, nre=50, phy=7.5, fmax=1.45),
    "N4":  dict(la=0.10, en=0.38, spm_pj=0.045, sram=30.0, wafer=19400, d0=0.09, nre=90, phy=6.5, fmax=1.7),
    "N3":  dict(la=0.075, en=0.31, spm_pj=0.04, sram=31.0, wafer=20000, d0=0.10, nre=150, phy=6.5, fmax=1.9),
}

# ------------------------------------------------- 28nm unit costs (CAL) ---
UNIT28 = {
    "mac_area_um2": 105.0,      # INT8 x INT4/INT8 MAC incl. share of adder tree
    "fma_area_um2": 4200.0,     # fp32 FMA (block-scale accumulate), per output lane
    "vxu_lane_um2": 9000.0,     # fp32 FMA lane + regfile slice + conversion
    "sfu_lane_um2": 14000.0,    # exp/log/rcp/rsqrt lane
    "ctrl_mm2": 0.6,            # descriptor fetch, tilers, DMA, TLB
    "cpu_core_mm2": 0.9,        # Rocket-class core + 32K/32K L1 (BOOM ~3x)
    "misc_io_mm2": 6.0,         # UART/SPI/I2C/GPIO/USB/eMMC/PCIe-lite, PLLs, pad ring share
    "mac_pj": 0.20,             # INT8xINT4 MAC energy incl. local operand regs
    "fma_pj": 2.5,              # fp32 FMA
    "vxu_pj_elem": 6.0,         # per element-pass (read+op+write regs)
    "sfu_pj": 12.0,
    "spm_pj_bit": 0.18,         # SRAM access per bit: TSMC 28HPC+ 4Kx64 macro, 11.7 pJ/64b read (npu/syn/sram)
    "noc_pj_bit": 0.15,         # on-chip interconnect per bit (L2 <-> NPU)
    "leak_mw_mm2": 8.0,         # leakage per mm2 of logic+SRAM at 28nm TT 25C
    "cpu_active_mw": 120.0,     # per core while orchestrating
}
# Place and route (Fusion Compiler + PrimeTime, TSMC 28HPC+, HLS MXU slice at 1 GHz, npu/syn/fc): cells grow
# 5 % over synthesis, the MAC datapath routes cleanly at ~45-50 % placement density, and post-route power is
# 1.11x the synthesis estimate.  Logic blocks are charged their synthesised area x LOGIC_PNR.  Whole engines with
# their SRAMs as macros (docs/results/pnr): the 8-lane VXU routes at ~2.5x (std cells 1.09x DC at 43 % density), the
# GEMM engine at ~3.5x (std cells 1.57x DC: flop-mapped scale arrays); study.py shows 3.5x as a sensitivity (+$2 BOM).
LOGIC_PNR = 2.2
POWER_PNR = 1.11
# One VXU engine, 28 nm.  Logic by lanes: DC at 1 GHz (npu/syn/out/vxu_l{8,32,64}_fast: 204, 554, 1323 k um2; superlinear,
# so no single per-lane figure holds).  State: the register file (16 banks x 256 x 32) and staging FIFOs, ~200 kbit:
# macros at <= 16 lanes (vxu_l8_v2c: 0.46 mm2), but 64 lanes make them 4 to 8 words deep and 2048 bits wide, below any
# macro, so flops: ~1.0 mm2 before routing (ASSUMPTION 5 um2 per bit; P&R has not seen this configuration).
# Each engine after a tile's first also has 3 + 2 DMA clients: CAL (P&R v17, the Linux SoC with four 8-lane engines against v16's
# one: +0.54 mm2 of standard cells per engine, 0.22 of it the engine's own) ~300 k um2 logic (DC-equivalent); ASSUMPTION
# 0.12 mm2 of reorder SRAM at the product's 128 read slots (the P&R SoC's 16 are flops, in the 300 k).
VXU_ENGINE_LOGIC = ((8, 204e3), (32, 554e3), (64, 1323e3))
VXU_STATE_FLOPS_UM2 = 1.0e6
VXU_STATE_MACRO_MM2 = 0.46
VXU_DMA_LOGIC_UM2 = 300e3
VXU_DMA_MACRO_MM2 = 0.12


def vxu_engine_logic_um2(vl):
    t = VXU_ENGINE_LOGIC
    if vl <= t[0][0]:
        return t[0][1]
    for (a, x), (b, y) in zip(t, t[1:]):
        if vl <= b:
            return x + (y - x) * (vl - a) / (b - a)
    return t[-1][1]
_cal = os.path.join(os.path.dirname(__file__), "calib.json")
if os.path.exists(_cal):
    UNIT28.update(json.load(open(_cal)).get("unit28", {}))

MACRO_IDLE_MW_GHZ = 0.37  # CAL: disabled SRAM macro without a clock gate, clock-pin power per GHz at 28 nm (static_w)
CLK_MW_PER_MM2_GHZ = 30.0  # CAL: clock-network power per mm2 of 28 nm logic block per GHz (see static_w)
DRAM_PJ_BIT = 5.0         # LPDDR5X total access energy incl. PHY+controller
DRAM_IDLE_MW_PER_GB = 12.0  # self-refresh / standby
ELEC_USD_PER_KWH = 0.182


@dataclass
class HWConfig:
    name: str = "base"
    node: str = "N6"
    f_ghz: float = 1.2
    mt: int = 16          # MXU token rows
    nt: int = 32          # MXU output columns
    kt: int = 32          # MXU reduction width (multiple of 32)
    bf16_div: int = 4     # BF16 throughput = INT8 throughput / bf16_div
    vxu_lanes: int = 64
    vxu_vl_max: int = 64  # lanes per VXU engine at most (the FPGA board's engines have 16)
    sfu_lanes: int = 16
    spm_mb: float = 2.0
    l2_mb: float = 2.0
    cpu_cores: int = 4
    dram_mtps: int = 8533
    bus_bits: int = 128
    dram_gb: float = 16
    dram_eff: float = 0.88  # CAL (RTL): GEMV weight stream reached 88-91 % of available bandwidth
    mxu_eff: float = 0.78   # CAL (RTL): 71-81 % MXU utilisation on prefill-shaped W4A8 GEMMs
    # VXU time = lane-ops / lanes x overhead.  CAL (socperf_v10 board, 16-lane VXU, current microcode): 0.95 (softmax
    # at 21k context 25.9 M lane-ops in 1.53 M cycles, other VXU ops 0.29 M measured / 0.30 M modelled; lane-ops count
    # 256 per uop chunk, uniform one-beat uops included).  Wider engines take a 256-element chunk in fewer beats than
    # the 5-cycle dependent-uop spacing (HAZ + 1), so the factor grows as max(1, 5 VL / 256) with VL lanes per engine
    # (at most 64); the earlier 1.3 came from RTL runs of an older microcode library.
    # Recalibrated November 2 (socperf_v17, Qwen3.5-9B batched MTP k = 3, B = 16 / 32 profiles: other VXU ops 115.9 /
    # 231.8 M cycles per step measured against 141.7 / 283.5 modelled at 0.95, the microcode since v10 being leaner): 0.78
    vxu_overhead: float = 0.78
    # the DeltaNet layer's VXU ops (short conv, L2 norms, gates, gated RMS norm) run their lane-ops faster: CAL
    # (socperf_v10, 0.8B decode profile): 947 k lane-ops per layer in 39.5 k cycles on 16 lanes = 0.67 (the conv
    # 1.17, the norms and gates 0.36-0.55: many uniform one-beat uops)
    vxu_overhead_dn: float = 0.67
    dram_lat_cycles: int = 150  # DRAM round trip seen by the NPU (sets DMA in-flight buffer)
    state_lazy: int = 0          # DeltaNet verify: rank-T updates folded every R steps (0: npu-llm's default, 2 at >= 4 seqs)
    state_ng_lat: float = 2.41   # state GEMM: cycles per column group per cycle of memory latency (see op_time "state")
    dn_vec_bpe_pf: float = 129.0  # the same for prefill chunks
    gemm_gskip: bool = True       # GEMM skips empty column groups (NPU_CAPS_GSKIP): the chunk's dots over 4 pairs
    dn_small_sweep: bool = True  # DeltaNet chunk: decay recurrence and forward-sweep inverse (npu-llm, not linux-v23)
    dn_mask_row: float = 97.0    # DeltaNet chunk: decay-mask cycles per row (op_time "state")
    dn_tri_row: float = 31.0     # ... TRI_UNIT
    dn_vec_pair: float = 10.3e3  # DeltaNet verify VXU bytes per (sequence, head) pair and layer ...
    dn_vec_row: float = 26.31e3  # ... plus per row (T = 4: 115.5 KB per pair, T = 5: 141.9; op_time "state")
    dn_vec_bpe: float = 124.0    # DeltaNet VXU bytes per (row x head x (dk + dv)) element (verify steps; op_time "state")
    desc_overhead_ns: float = 1200.0  # CAL (SoC RTL MLP block, 51.4k cycles for 6 descriptors with the pipelined GEMM address/epilogue): fetch, uprog load, fill/drain
    # Several DMA ports = several NPU tiles running one step tensor-parallel (sw/npu_llm/src/tiles.h): every
    # split op costs two tile-barrier latencies (STORER + WAITR, fork and join), and VEC ops too small to split
    # (fewer rows than tiles) run on one tile's share of the VXU lanes.
    # CAL (RTL test_tpsync): 4 two-layer GEMV steps with two full barriers per step take 6,211 cycles/step on two
    # tiles (NpuDualPerf64Config) and 3,743 on four (NpuQuadPerf64Config) against 11,480 on one, i.e. ~240 and
    # ~436 cycles per barrier beyond an even split: tp_barrier_cycles + tp_barrier_per_tile x tiles.
    tp_barrier_cycles: float = 45.0
    tp_barrier_per_tile: float = 98.0
    # GEMM epilogue of an accumulate (the DeltaNet rank-1 state update): per resident block of mres*mt rows x
    # nt*fma_lat columns, epi_block_fixed + rows x steps (min(nt, 16) columns per step) + one memory latency, plus
    # the old-C read and new-C write at the stream rate, which do not overlap the block's compute.
    # CAL (RTL unit tests, npu/rtl/unit, FPGA tile, old-C ring epilogue, fp32 C): 81 / 110 / 222 cycles per block at a
    # 1 / 40 / 150-cycle latency (formula: 80 / 119 / 229; docs/results/rtl_gemm_epilogue_ring.log); socperf_v10
    # board, 0.8B decode: 110.7 k cycles per layer with the fp32 state and 92.1 k with fp16 (the 18.6 k saved is the
    # halved C traffic at the stream rate; formula 106.4 k / 87.7 k)
    mres: int = 2
    fma_lat: int = 4
    epi_block_fixed: float = 15.0
    # the state GEMM [k;q] S (M = 2 rows per token, FP32, B = the state in KN layout): its MXU issue steps
    # ceil(M/mt) x ceil(dv/nt) x dk per head times this.  CAL (socperf_v10 board, 0.8B decode): 39.1 k cycles per
    # layer for 32.8 k steps with the fp32 and with the fp16 state = 1.19 (the small RTL unit test
    # gemm_alpha_vec_fp32_kn gave ~2, descriptor fill / drain included)
    state_gemm_factor: float = 1.2
    # the old C of the rank-1 update was just read by the state GEMM: an L2 hit when a layer's state fits the L2
    # (FPGA board, socperf_v3: ~20 cycles, from 38 cycles per row with the one-row-ahead epilogue)
    l2_lat_cycles: int = 25
    # the epilogue before the old-C ring (socperf_v3 and earlier): rows one after another, each 19.2 + 0.95 x the
    # old-C latency (RTL unit tests at latency 1 / 150: 20.1 / 161.5 cycles per row)
    epi_row_serial: bool = False
    # the epilogue with the step-rate packer and the next block's old-C rows read during this block's rows (commit
    # e41c414, A prefetch and MR-deep A queues after it): a block takes max(compute, its traffic at the port rate),
    # compute = epi_fixed_ov + K x mres x fmaLat issue steps + rows x (NG / min(nt, 16) steps + epi_row_ov);
    # latencies in epi_overlap_cycles.  CAL (RTL unit TB, latency 1, rank 1 / 4, fp32 / fp16 state, 2 / 8 heads of
    # 128 x 128, tiles 4x8, 4x32, 16x32 mres 2): least-squares 5 + 2.4 per row, 4 % rms, -10 % to +3 %
    # False: the RTL on the boards up to socperf_v11 (C traffic serial with the block's compute, calibrated above)
    epi_overlap: bool = True
    epi_fixed_ov: float = 5.0
    epi_row_ov: float = 2.4
    # the next batch's scale / old C / A rows prefetched during a batch's last block (RTL after a19faa1)
    epi_xbatch: bool = True
    # the next mBlock's A rows loaded during the current mBlock's last epilogue, MR-deep A queues (a322c9d, a19faa1)
    epi_apf: bool = True
    # GEMM operand buffers: a bank is read only on its row tile / column group's step, for rows below M, and when its
    # 64-byte word changes (Gemm.scala "stage 0"); False: the earlier RTL that read all mres*mt A / SA and nt*fma_lat
    # B / SB banks on every step (CAL, PrimeTime with RTL macro activity: 96.5 mW of B-buffer reads in 0.50 W)
    gemm_buf_gated: bool = True
    # every SRAM macro bank's clock behind a clock gate enabled with its access (npu/syn/fc/mem_macros.py
    # MEM_CLOCK_GATE=1); False: the clock-pin power of disabled macros is charged in static_w
    macro_clock_gated: bool = True
    ports: int = 0  # NPU tiles / 64-byte DMA ports; 0: as many as the DRAM bandwidth needs at port_eff x 64 B/cycle each
    # CAL (RTL, product tile at ~112-cycle latency, docs/results/rtl_pv_dma.log): a cold W4A8 weight stream through one
    # 64-byte port, 61.4 B/cycle once the DMA issues one-line requests back to back and the reorder-buffer read-ahead
    # holds four lines (was 51.1 = 0.80, 0.83 with an L2-resident stream)
    port_eff: float = 0.96
    # Attention over T > 1 query rows: "issued" costs it as sw/npu_llm issues it (qwen35.cc emit_attn).  The GEMM
    # engine streams B once per block of mres x mt resident A rows.  Speculative verify (T <= 8): the G query heads x
    # T rows of a KV head are one QK and one P.V GEMM (K and V streamed ceil(G T / (mres mt)) times), scores through
    # memory once with the fused causal softmax + P' quantiser (QK writes f32 S, two passes read it, int8 P' written
    # and read by P.V: ~14 B per score).  Prefill chunks: QK and P.V batched per query head with the T rows as M
    # (K and V streamed G ceil(T / (mres mt)) times), the same fused causal softmax + P' quantiser.
    # Models whose engine does not group (ModelArch.attn_grouped False, Gemma 4): K and V streamed G ceil(T / (mres
    # mt)) times and ~18 B per score (separate softmax and quantiser) for verify too.
    # "ideal": K and V read once per step, scores on chip (the model before this field).
    attn_prefill: str = "issued"
    # scores stored in fp16 (npu-llm --attn-scores f16): QK writes 2 B, the two softmax passes read 4 B, P' 1 + 1 B
    # (docs/results/attn_scores_f16.log: quality unchanged); False: f32 scores, ~14 B per score
    scores_f16: bool = True
    # INT8 V cache stored N x K (npu-llm --v-layout nk): every V row a whole line on any tile
    v_layout_nk: bool = False
    usd_per_gb: float = 15.0
    volume: float = 1e6

    # ----------------------------------------------------------- derived --
    @property
    def bw(self):  # bytes/s achievable
        return self.dram_mtps * 1e6 * self.bus_bits / 8 * self.dram_eff

    @property
    def peak_bw(self):
        return self.dram_mtps * 1e6 * self.bus_bits / 8

    @property
    def npu_ports(self):
        if self.ports:
            return self.ports
        return max(1, math.ceil(self.peak_bw / (64 * self.f_ghz * 1e9 * self.port_eff)))

    # The VXU's lanes come in engines: one engine holds at most 64 (a 256-element chunk per 5-cycle dependent-uop
    # spacing: more lanes in one engine add nothing, Vxu.scala allows powers of two in [8, 64]), so vxu_lanes is built
    # as vxu_engines engines of vxu_vl lanes on each of the npu_ports tiles, rounded up.
    @property
    def vxu_vl(self):
        want = max(1, self.vxu_lanes // max(1, self.npu_ports))
        vl = 8
        while vl * 2 <= min(self.vxu_vl_max, want):
            vl *= 2
        return vl

    @property
    def vxu_engines(self):
        return max(1, math.ceil(self.vxu_lanes / (self.npu_ports * self.vxu_vl)))

    @property
    def vxu_lanes_built(self):
        return self.vxu_engines * self.vxu_vl * self.npu_ports

    @property
    def vxu_beat_factor(self):
        return max(1.0, 5.0 * self.vxu_vl / 256)

    @property
    def macs_per_cycle(self):
        """all tiles: every NPU tile (one per DMA port, npu_ports) has its own mt x nt x kt MXU, A buffer and engines"""
        return self.mt * self.nt * self.kt * self.npu_ports

    @property
    def tops(self):
        return 2 * self.macs_per_cycle * self.f_ghz * 1e9 / 1e12

    # ---------------------------------------------------------- per op --
    def op_time(self, op: Op) -> float:
        return self._op_time(op) + self.tp_time(op)

    def tp_time(self, op: Op) -> float:
        """tile barriers of a tensor-parallel step: fork + join around every split op (attn / state: two)"""
        if self.npu_ports == 1 or op.kind == "vec":
            return 0.0
        bar = self.tp_barrier_cycles + self.tp_barrier_per_tile * self.npu_ports
        return (2 if op.kind == "gemm" else 4) * bar / (self.f_ghz * 1e9)

    def _op_time(self, op: Op) -> float:
        f = self.f_ghz * 1e9
        ov = self.desc_overhead_ns * 1e-9
        P = self.npu_ports
        if op.kind == "gemm":
            # cycles: each cycle consumes one (nt x kt) weight block for one mt row-block
            m_tiles = math.ceil(op.M / self.mt)
            cyc = m_tiles * math.ceil(op.N / (self.nt * P)) * math.ceil(op.K / self.kt)  # tiles split the columns
            # the engine keeps mres x mt rows of A resident and streams the weights once per such block of rows
            # (CAL, FPGA board: Gemma-4-12B decode reads 7.7 GB per step at B = 1 and 16.0 GB at B = 16 with 8 rows)
            restream = math.ceil(op.M / (self.mres * self.mt))
            dram = op.w_bytes * restream + (op.M * op.K + op.M * op.N * 2 if op.M > 64 else 0)
            eff = self.mxu_eff if op.M > self.mt else 1.0
            return max(cyc / f / eff, dram / self.bw) + ov
        if op.kind == "fgemm":
            # FP32 MXU mode: one K element per issue step (as the DeltaNet state GEMM), B re-streamed per mBlock
            cyc = math.ceil(op.M / self.mt) * math.ceil(op.N / self.nt) * op.K * self.state_gemm_factor / P
            dram = op.w_bytes * math.ceil(op.M / (self.mres * self.mt))
            return max(cyc / f, dram / self.bw) + ov
        vx = op.vec_elems / self.vxu_lanes_built * self.vxu_overhead * self.vxu_beat_factor / f
        if op.kind == "vec" and op.M < P * self.vxu_engines:
            vx *= P * self.vxu_engines / max(1, op.M)  # engines split rows: fewer rows than engines leaves some idle
        if op.kind == "attn":
            # QK^T and PV on the MXU int8 path (head rows batched), softmax/quantisation on VXU
            util = min(1.0, op.M / self.mt)
            cyc_mxu = op.macs / (self.macs_per_cycle * util)
            if self.attn_prefill == "ideal":
                return max(cyc_mxu / f / self.mxu_eff + vx, self.attn_bytes(op) / self.bw) + 6 * ov
            # descriptors run in order: QK^T streams K, the softmax + P' quantiser streams the scores on the VXU, P.V
            # streams V; none overlaps the next (CAL: socperf_v10, 0.8B at 21k context, V N x K: QK 1.54 M +
            # softmax 1.53 M + P.V ~1.1 M cycles per token, where one max() over the op gave 3.0 M)
            kv, sc = self.attn_split(op)
            half = max(cyc_mxu / 2 / f / self.mxu_eff, kv / 2 / self.bw)
            return half + max(vx, sc / self.bw) + half + self.attn_descs(op, P) * ov
        if op.kind == "state":
            # descriptors run one after another: the state GEMM [u;p] = g [k;q] S, the VXU ops, then the rank-1 update
            # S = g S + k d^T through the GEMM epilogue (old C read + write); tiles split the heads
            heads, dk = op.N, int(round(math.sqrt(op.K)))
            dv = op.K // max(dk, 1)
            st = op.dram_bytes / 3  # bytes of state
            seqs = max(1, op.epi_elems // max(1, heads * dk * dv))
            T = max(1, op.M // seqs)  # tokens per sequence (rank of the update)
            # every (sequence, head) state is its own B operand: the GEMM's rows are that sequence's 2T k / q rows; the
            # NPU tiles take a share of the pairs each. Per pair the state's B stream
            # and the column group's fill do not overlap its FP32 compute: ~2.4 x latency per column group (CAL, RTL unit
            # testbench gen_tests.py chunk8, 64 pairs, latency 150, the SoC's 128 DMA read slots: 976 cycles per pair on a
            # 16 x 32 tile against 614 of compute; the testbench default of 16 slots gave 1,298, i.e. 4.27 x latency)
            lat0 = self.l2_lat_cycles if op.dram_bytes / 3 <= self.l2_mb * 2**20 else self.dram_lat_cycles
            n_ng = math.ceil(dv / (self.nt * self.fma_lat))
            # a verify step's state GEMM has 2 TD rows (k and q padded to TD, the next power of two >= T: npu-llm
            # emit_dn_defer; CAL socperf_v16 k = 4, 4 x 8 tile: M = 16 at T = 5, 9.6 k cycles per pair against 2.7 k at T = 2)
            Tg = (1 << max(0, (T - 1).bit_length())) if 1 < T <= 16 else T
            up = heads * seqs * (math.ceil(2 * Tg / self.mt) * math.ceil(dv / self.nt) * dk * self.state_gemm_factor
                                 + n_ng * self.state_ng_lat * lat0) / P / f  # tiles split the pairs
            MR, NG = self.mres * self.mt, self.nt * self.fma_lat
            blocks = heads * math.ceil(dk / MR) * math.ceil(dv / NG) * seqs
            lat = self.l2_lat_cycles if st <= self.l2_mb * 2**20 else self.dram_lat_cycles
            blk = self.epi_block_fixed + MR * NG / min(self.nt, 16) + lat
            if self.epi_row_serial:
                epi = max(blocks * MR * (19.2 + 0.95 * lat) / P / f, 2 * st / self.bw)
            elif self.epi_overlap:  # per tile one client port (CAL: the unit testbench's batched update within 7 %)
                sb = st / max(1, heads * dk * dv * seqs)
                R = (self.state_lazy or (2 if seqs >= 4 else 1)) if T > 1 else 1
                # lazy update (npu-llm --dn-lazy, R = 2): the fix-up keeps every other step's rank-T update pending and
                # folds it with the next one (K = 2T); the pending step's dot products ride in the chunk's dot-product
                # GEMM (its cost is K), and its state product is corrected by one output-sized GEMM per pair (M = TD +
                # T, K = T, N = dv, accumulating: the output GEMM's cycles plus its old-C rows)
                epi = self.epi_overlap_cycles(heads * seqs, T * R, dk, dv, sb, lat, min(64.0, self.bw / P / f)) / P / f / R
                if R > 1:
                    TDc = 1 << max(0, (T - 1).bit_length())
                    rows_c = TDc + T
                    corr_pp = rows_c * dv / min(self.nt, 16) + 65 + self.dram_lat_cycles + rows_c * dv * 4 / 64
                    epi += heads * seqs * corr_pp / P / f * (R - 1) / R
            else:
                epi = blocks * blk / P / f + 2 * st / self.bw
            vx *= self.vxu_overhead_dn / self.vxu_overhead
            if T <= 1:  # decode: 10 descriptors
                return max(up, st / self.bw) + vx + epi + 10 * ov
            if T > 16:  # a prefill chunk (npu-llm emit_dn_chunked: sub-chunks of <= 64 rows, one sequence); its VXU ops
                # bound by their bytes too: CAL (host emulation, NL_HWPROF, Qwen3.5-9B, 64-row chunks): 1.62 GB per chunk
                # over the 24 DeltaNet layers = 129 bytes per (row x head x (dk + dv)) element
                vx = max(vx, op.M * heads * (dk + dv) * self.dn_vec_bpe_pf / self.bw)
                return max(up, st / self.bw) + vx + epi + 35 * ov
            # verify step (sw/npu_llm emit_dn_defer, two-GEMM chunk, batched over the heads x seqs pairs; T rows padded
            # to TD for the chunk's TD x TD factors): per pair the dot-product GEMM [k beta ; q] k^T (M = TD + T, N = T,
            # K = dk: one FP32 accumulator tile, latency-bound over K) and the output GEMM [M^-1 ; N] t (M = TD + T,
            # K = T, N = dv).  CAL (RTL unit testbench gen_tests.py chunk8, 16 x 32 tile, 64 pairs, TD 8 / T 5): 670 /
            # 714 / 806 and 179 / 224 / 315 cycles per pair at latency 1 / 25 / 150 (formulas 663 / 684 / 797 and
            # 170 / 194 / 319)
            TD = 1 << max(0, (T - 1).bit_length())
            rows = TD + T
            g1 = dk * max(self.fma_lat, math.ceil(rows / self.mt) * math.ceil(T / self.nt)) + 150 + 0.9 * lat0
            if self.gemm_gskip:
                # 4 pairs per batch entry (npu-llm dots_gemm) with the empty column groups skipped (NPU_CAPS_GSKIP): the
                # FMA pipeline full over 4 m-tiles, bound by the pairs' A / B rows and the diagonal block.  CAL (RTL unit
                # testbench chunk8 c8_qk2g, headline tile, mres 16, 128 read slots): 344 cycles per pair at latency 1
                # and 150 (formula 320); 4 more descriptors per layer
                GP = 4
                comp = dk * max(self.fma_lat, math.ceil(GP * 2 * TD / self.mt)) / GP
                traffic = (3 * TD * dk * 4 + 2 * TD * TD * 4) / min(64.0, self.bw / P / f)
                g1 = max(comp, traffic) + 120
            fin = rows * dv / min(self.nt, 16) + 65 + lat0
            chunk = heads * seqs * (g1 + fin) / P / f
            # the chunk's T x T factors per pair: too short for the lanes, they cost per row (a row's uops one after
            # another).  CAL (socperf_v16, Qwen3.5-9B batched MTP, profile, cycles per row or GEMM entry): decay mask 97,
            # TRI_UNIT 31, per-pair MUL / AXPBY 15, RANK1 19, copy 9, the inverse's small GEMMs ~55 per entry
            if self.dn_small_sweep:
                # npu-llm since the decay recurrence and forward sweep: T rows of each factor, ESTIMATED from uop counts
                # (decay_step 10 and tri_neg 11 uops, decay_mask's 26 took 97 cycles): 30 per row
                small = T * (30 + 30 + 9 + 2 * 15) + (T * (T - 1) // 2 + T * (T + 1) // 2) * 19
            else:
                small = TD * (self.dn_mask_row + self.dn_tri_row) + T * (2 * 15 + 9) + T * T * 19
                ninv = 0
                sb = 1
                while sb < TD:
                    ninv += 2 * TD // (2 * sb)
                    sb *= 2
                small += ninv * 55
            # these VEC ops divide by batch (their programs never read the batch index): the engines of a tile take a
            # share of the pairs each (npu-llm split_engines; CAL socperf_v17: a replay of the one-engine profile through
            # its rules predicts the two-engine step within 0.3 points)
            chunk += heads * seqs * small / (P * self.vxu_engines) / f
            # the DeltaNet VXU ops (short conv, l2 norms, gates, the chunk's elementwise ops, output norm) are bound by
            # their requested bytes at this size: CAL (host emulation of npu-llm, NL_HWPROF, Qwen3.5-9B, 32 sequences,
            # T = 5): 3.90 GB per step = 124 bytes per (row x head x (dk + dv)) element and layer with the one-pass conv
            # (VXU row offsets, NPU_CAPS_LDOFF; 4.60 GB = 146 without; the earlier chained chunk: 18.1 GB;
            # docs/results/dn_chunk_gemm.log, vxu_ldoff.log)
            # per (sequence, head) pair a fixed part and a part per row: CAL (host emulation, NL_HWPROF, Qwen3.5-9B, 32
            # sequences, npu-llm with the recurrence + sweep, the conv's SiLU in its readers and q straight into the chunk
            # operand, the k / q norms in one pass with both v-heads of a k-head written by one descriptor: 2.84 GB per step
            # at T = 4, 3.49 at T = 5): 10.3 KB per pair + 26.3 KB per row at dk + dv = 256 (before: 36.6 KB + 24.4 KB per row)
            dn_bytes = heads * seqs * (self.dn_vec_pair + self.dn_vec_row * T) * (dk + dv) / 256
            vx = max(vx, dn_bytes / self.bw)
            # descriptors: the chunk and fix-up ~46, per sequence block (B <= TD) or chunk row: the l2 norms, v beta and
            # the output moves 6 each (sw/npu_llm emit_dn_defer; the short conv batched over the sequences)
            nd = 46 + 6 * (seqs if seqs <= TD else T) + (4 if self.gemm_gskip else 0) + (3 if self.dn_small_sweep else 0)
            return max(up, st / self.bw) + vx + epi + chunk + nd * ov
        if op.kind == "vec":
            return max(vx, op.dram_bytes / self.bw) + 6 * ov
        raise ValueError(op.kind)

    @staticmethod
    def attn_descs(op, tiles: int = 1) -> int:
        """engine descriptors of an attention layer as sw/npu_llm issues them: per sequence the K / V cache writes, QK,
        softmax (+ P' quantiser) and P.V; decode one softmax and P.V, a grouped verify one fused softmax per KV head
        plus the query quantiser and the output copy, a prefill chunk one causal softmax per KV head"""
        kvh = max(1, op.kv_heads)
        per = 5 if op.T <= 1 else (6 + kvh if (op.grouped and op.T <= 8) else 4 + kvh)
        return 2 + math.ceil(max(1, op.seqs) / tiles) * per  # the tiles take a share of the sequences each

    def epi_overlap_cycles(self, batches, T, dk, dv, sb, lat, port_bpc, depth=32):
        """cycles of a rank-T accumulate S (dk x dv, sb bytes per element) += k d^T over `batches` heads x sequences,
        epilogue with the step-rate packer and the next block's old-C prefetch (epi_overlap)"""
        MR, NG = self.mres * self.mt, self.nt * self.fma_lat
        cmp_steps = T * self.mres * self.fma_lat + self.fma_lat + 7  # compute + MXU drain
        comp = self.epi_fixed_ov + T * self.mres * self.fma_lat + min(MR, dk) * (min(NG, dv) / min(self.nt, 16)
                                                                               + self.epi_row_ov)
        # old C read + new C written, the block's B rows (T x NG fp32) and its A rows (one beat per row)
        traffic = (2 * min(MR, dk) * min(NG, dv) * sb + math.ceil(T * min(NG, dv) * 4 / 64) * 64
                   + min(MR, dk) * 64) / port_bpc
        blk = max(comp, traffic)
        blocks = batches * math.ceil(dk / MR) * math.ceil(dv / NG)
        m_blocks = batches * math.ceil(dk / MR)
        # A rows: one request per row, `depth` in flight per DMA client (a latency per `depth` rows, plus a beat per
        # row).  A batch's first block loads them, then reads its old C from its compute on; a later mBlock's A rows
        # load during the previous block's epilogue rows (commit after e41c414), and the other blocks' old C one
        # block ahead
        a_load = math.ceil(min(MR, dk) / depth) * lat + min(MR, dk)
        rows_time = min(MR, dk) * min(NG, dv) / min(self.nt, 16)
        if self.epi_xbatch:
            # the next batch's scale, old C and A rows are read during a batch's last block too (the scale first,
            # then its old C: two latencies before the rows): only the descriptor's first block waits in full
            return (blocks * blk + a_load + max(0.0, lat - cmp_steps)
                    + (m_blocks - 1) * max(0.0, a_load - rows_time)
                    + (batches - 1) * max(0.0, 2 * lat - rows_time)
                    + (blocks - m_blocks) * max(0.0, lat - blk))
        a_next = max(0.0, a_load - rows_time) if self.epi_apf else a_load  # a later mBlock's A rows
        return (blocks * blk + batches * (a_load + max(0.0, lat - cmp_steps))
                + (m_blocks - batches) * a_next
                + (blocks - m_blocks) * max(0.0, lat - blk))

    def attn_split(self, op: Op):
        """(K / V cache bytes incl. re-streams and the cache write, score bytes) of an attention op as issued."""
        if op.kind != "attn" or self.attn_prefill == "ideal" or not op.heads:
            return op.dram_bytes, 0.0
        G = op.heads / max(1, op.kv_heads)
        MR = self.mres * self.mt
        per_score = (8 if self.scores_f16 else 14) if (op.grouped or op.T <= 1) else 18
        if op.T <= 1:
            restream = math.ceil(G / MR)  # decode: the G query heads of a KV head are one GEMM's rows
        elif op.T <= 8 and op.grouped:
            restream = math.ceil(G * op.T / MR)
        else:
            restream = G * math.ceil(op.T / MR)
        scores = op.seqs * op.heads * op.T * op.N * per_score
        kv = op.dram_bytes + op.w_bytes * (restream - 1)
        if op.prefix and op.T > 1 and op.grouped:
            # shared prefix (npu-llm --shared-prefix): one QK / P.V GEMM per KV head over the prefix for all sequences,
            # whose B x G x T rows stream the prefix K / V once per block of MR rows
            per_tok = op.w_bytes / (op.seqs * (op.N - op.prefix) + op.prefix)
            pref = op.prefix * per_tok
            kv += pref * (math.ceil(op.seqs * G * op.T / MR) - restream)
        # a K x N V row of one n-group (NG columns) narrower than a 64-byte line still costs the line. CAL (socperf_v12
        # board, Qwen3.5-0.8B at 21k tokens, 32-column n-groups): INT8 V N x K 17.75 M cycles per token (model
        # 17.22 M), INT4 V K x N 19.25 M (model with this term 18.38 M; it reads more than INT8 N x K). INT8 V may be
        # stored N x K (npu-llm --v-layout nk, v_layout_nk); the INT4 V cache is K x N. 128-column n-groups make an
        # INT4 V row a whole line.
        if op.v_bpe and not (self.v_layout_nk and op.v_bpe == 1.0):
            row = self.nt * self.fma_lat * op.v_bpe
            if row < 64:
                kv += op.w_bytes / 2 * (64 / row - 1) * restream  # V is half of the cache bytes
        return kv, scores

    def attn_bytes(self, op: Op) -> float:
        kv, sc = self.attn_split(op)
        return kv + sc

    def op_energy(self, op: Op) -> float:
        e = self.node_p["en"]
        u = UNIT28
        dram = self.attn_bytes(op) * 8 * DRAM_PJ_BIT
        if op.kind == "gemm" and op.M > 64:
            rows_spm = max(self.mt, int(self.spm_mb * 2**20 * 0.5 / max(op.K, 1)))
            dram = (op.w_bytes * math.ceil(op.M / rows_spm) + op.M * op.K + op.M * op.N * 2) * 8 * DRAM_PJ_BIT
        onchip_bits = (self.attn_bytes(op) + op.io_bytes) * 8
        mac = op.macs * u["mac_pj"] * e * POWER_PNR
        if op.kind == "gemm":
            mac += op.macs / max(op.K, 1) * (op.K / 32) * u["fma_pj"] * e * POWER_PNR  # block-scale FMA per 32 MACs
        vec = (op.vec_elems * u["vxu_pj_elem"] + op.fmacs * u["fma_pj"]) * e * POWER_PNR
        # SRAM energy per bit is per node from macro data (N28: TSMC 28HPC+ 4Kx64; N6: TSMC N7 HD 1Kx128 m4,
        # 0.05 pJ/bit read at 0.75 V, N7 SRAM compiler data, not in the repo); interconnect scales with logic energy
        sram = onchip_bits * (self.node_p["spm_pj"] * 2 + u["noc_pj_bit"] * e)
        if op.kind == "gemm":
            # operand buffers: one write of every byte (above, instead of write + read) plus the 64-byte words the
            # MXU reads per step (CAL, PrimeTime: 8.6-8.9 pJ per macro access on the 28 nm B / A buffers, the
            # 11.7 pJ / 64 b datasheet read this per-bit price comes from)
            sram -= onchip_bits * self.node_p["spm_pj"]
            sram += self.gemm_buf_words(op) * 512 * self.node_p["spm_pj"]
        return (dram + mac + vec + sram) * 1e-12

    def gemm_buf_words(self, op: Op) -> float:
        """64-byte operand-buffer words the MXU reads for a GEMM"""
        steps = math.ceil(op.M / self.mt) * math.ceil(op.N / self.nt) * math.ceil(op.K / self.kt)
        if not self.gemm_buf_gated:
            return steps * 2 * (self.mres * self.mt + self.nt * self.fma_lat)
        rows = op.M / math.ceil(op.M / self.mt)  # valid rows of a tile
        bpw = op.w_bytes / max(1, op.N * op.K)    # weight bytes per element (int4 + scales ~0.53)
        a = rows * (self.kt / 64 + 1 / 32)        # int8 A, one fp16 scale per 32 K
        b = self.nt * (self.kt * min(bpw, 1.0) / 64 + 1 / 32)
        return steps * (a + b)

    @property
    def node_p(self):
        return NODES[self.node]

    # ------------------------------------------------------------- area --
    def area_breakdown(self) -> Dict[str, float]:
        n = self.node_p
        u = UNIT28
        la = n["la"]
        T = self.npu_ports  # NPU tiles: each its own MXU, A buffer (the scratchpad) and epilogue ring
        mxu = (self.macs_per_cycle * u["mac_area_um2"] + T * self.mt * self.nt * (self.kt // 32) * u["fma_area_um2"]) * 1e-6 * la * LOGIC_PNR
        engines = self.vxu_engines * T
        vl = self.vxu_vl
        logic = engines * vxu_engine_logic_um2(vl) + (engines - T) * VXU_DMA_LOGIC_UM2 + self.sfu_lanes * u["sfu_lane_um2"]
        macro = (engines - T) * VXU_DMA_MACRO_MM2
        if vl >= 32:
            logic += engines * VXU_STATE_FLOPS_UM2
        else:
            macro += engines * VXU_STATE_MACRO_MM2
        vxu = logic * 1e-6 * la * LOGIC_PNR + macro * NODES["N28"]["sram"] / n["sram"]
        sram_mm2_per_mb = 8.0 / n["sram"] * 1.15  # MB -> Mb, plus periphery
        # byte write enables: NPU_GF_A_KM scatters A rows into the banks under a byte mask.  ASSUMPTION +10 % (compiled
        # bit-write SRAM periphery, typically 5-15 %; the 28 nm dual-port macro has none, P&R v16 maps that bank to flops)
        spm = self.spm_mb * T * sram_mm2_per_mb * 1.10
        l2 = self.l2_mb * sram_mm2_per_mb
        cpu = self.cpu_cores * u["cpu_core_mm2"] * la
        ctrl = u["ctrl_mm2"] * la * LOGIC_PNR
        # NPU memory ports: one DMA port sustains 64 B/cycle x port_eff (RTL); each further port
        # (line-interleaved, or one NPU tile each) adds a frontend/DMA/TLB (0.25 mm2 at 28 nm of ctrl_mm2)
        ctrl += (self.npu_ports - 1) * 0.25 * la * LOGIC_PNR
        # DMA reorder buffering must cover bandwidth x latency for the weight stream (+50 % for other streams)
        dma_buf_mb = self.peak_bw / (self.f_ghz * 1e9) * self.dram_lat_cycles * 1.5 / 2**20
        ctrl += dma_buf_mb * sram_mm2_per_mb
        # the GEMM epilogue's old-C ring: the resident block's MR x NG fp32 values (registers in the RTL; costed at
        # twice SRAM density)
        ctrl += T * self.mres * self.mt * self.nt * self.fma_lat * 4 / 2**20 * sram_mm2_per_mb * 2
        phy = n["phy"] * self.bus_bits / 64
        misc = u["misc_io_mm2"] * (0.5 + 0.5 * la)
        return dict(mxu=mxu, vxu=vxu, spm=spm, l2=l2, cpu=cpu, npu_ctrl=ctrl, dram_phy=phy, misc_io=misc)

    @property
    def die_mm2(self):
        return sum(self.area_breakdown().values()) * 1.12  # floorplan/whitespace overhead

    # ------------------------------------------------------------- cost --
    def die_cost(self):
        n = self.node_p
        A = self.die_mm2
        dpw = math.pi * 150**2 / A - math.pi * 300 / math.sqrt(2 * A)
        y = (1 + A / 100 * n["d0"] / 3.0) ** -3.0 * 0.97
        return n["wafer"] / (dpw * y)

    def bom(self) -> Dict[str, float]:
        # package/test and board grow with the memory interface (balls, substrate and PCB layers, DRAM placement):
        # $8.50 and $40 at 256 bit (docs/research/cost_energy_inputs.md)
        return dict(soc_die=self.die_cost(), package_test=4.5 + 4.0 * self.bus_bits / 256, dram=self.dram_gb * self.usd_per_gb,
                    board=30.0 + 10.0 * self.bus_bits / 256, nre=self.node_p["nre"] * 1e6 / self.volume)

    @property
    def capex(self):
        return sum(self.bom().values())

    # ------------------------------------------------------- static power --
    def static_w(self):
        logic_mm2 = self.die_mm2 - self.area_breakdown()["dram_phy"]
        leak = logic_mm2 / self.node_p["la"] * UNIT28["leak_mw_mm2"] * self.node_p["la"] * 1e-3 * (self.node_p["en"] ** 0.5)
        # clock tree: runs every cycle whatever the work.  CAL (PrimeTime, gate-level SAIF of the routed 28 nm SoC,
        # docs/results/power/soc_v5_activity_power.json): 69 mW at 1 GHz for 1.09 mm2 of standard cells, i.e. ~2.3 mm2
        # of logic as this model charges it (LOGIC_PNR, ~48 % density) -> per mm2 of logic block, x f, x node energy
        ab = self.area_breakdown()
        logic_blocks = ab["mxu"] + ab["vxu"] + ab["cpu"] + ab["npu_ctrl"]
        clk = logic_blocks / self.node_p["la"] * CLK_MW_PER_MM2_GHZ * self.f_ghz * self.node_p["en"] * 1e-3
        # SRAM macros draw clock-pin power every cycle, enabled or not.  CAL (PrimeTime, RTL macro activity on the
        # routed 28 nm SoC): 0.37 mW per macro at 1 GHz with the macro disabled (icache arrays in an NPU-only window);
        # here one macro per 32 KB of SPM / L2 / DMA buffering
        dma_buf_mb = self.peak_bw / (self.f_ghz * 1e9) * self.dram_lat_cycles * 1.5 / 2**20
        macros = (self.spm_mb * self.npu_ports + self.l2_mb + dma_buf_mb) * 32
        mclk = 0.0 if self.macro_clock_gated else macros * MACRO_IDLE_MW_GHZ * self.f_ghz * self.node_p["en"] * 1e-3
        return leak + clk + mclk + self.dram_gb * DRAM_IDLE_MW_PER_GB * 1e-3 + 0.3  # + always-on/PMIC losses

    def peak_power_w(self):
        """Sustained power with the MXU busy at INT8 rate and DRAM streaming at full bandwidth (prefill)."""
        e = self.node_p["en"]
        u = UNIT28
        f = self.f_ghz * 1e9
        mxu = (self.macs_per_cycle * f * u["mac_pj"] * e * 1e-12
               + self.npu_ports * self.mt * self.nt * (self.kt // 32) * f * u["fma_pj"] * e * 1e-12)
        vxu = self.vxu_lanes_built * f * u["vxu_pj_elem"] * e * 1e-12 * 0.5
        dram = self.bw * 8 * DRAM_PJ_BIT * 1e-12
        return (mxu * self.mxu_eff + vxu) * POWER_PNR + dram + self.static_w() + self.cpu_cores * u["cpu_active_mw"] * 1e-3

    def check(self):
        return self.f_ghz <= self.node_p["fmax"]


def run_ops(hw: HWConfig, ops: List[Op]):
    t = sum(hw.op_time(o) for o in ops)
    e = sum(hw.op_energy(o) for o in ops)
    return t, e
