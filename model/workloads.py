"""LLM workload characterisation: turns a model architecture into the list of
NPU-level operations (GEMMs, attention, recurrent-state updates, vector ops)
executed for one decode step or one prefill chunk.

Every op records the bytes it must move from DRAM (weights / KV / state, i.e.
data that cannot stay on chip across steps), its MACs, and its vector-unit
element-passes, so the hardware model can apply its own roofline and tiling
assumptions.
"""
from dataclasses import dataclass, field
from typing import List, Optional


# ----------------------------------------------------------------- formats --
# bits per weight including block scales (32-element blocks, 16-bit scale)
WEIGHT_BPW = {
    "q4": 4.0 + 16 / 32,   # INT4 + fp16 scale per 32  (Q4_0 / Gemma QAT q4_0)
    "q8": 8.0 + 16 / 32,   # INT8 + fp16 scale per 32
    "bf16": 16.0,
}
KV_BYTES = {"q4": 0.5 + 2 / 32, "q8": 1.0 + 2 / 32, "bf16": 2.0}  # per element, K blocks along head_dim
# q4r: sw/npu_llm --kv int4 (kv_rot on): the q4 cache with q, k, v and the attention output Hadamard-rotated per head
# (four FP32 GEMMs per attention layer against a D x D matrix)
KV_BYTES["q4r"] = KV_BYTES["q4"]


@dataclass
class ModelArch:
    name: str
    hidden: int
    layers: int
    vocab: int
    tied_embed: bool
    inter: int                       # dense MLP intermediate size (0 if MoE only)
    mlp_mats: int = 3                # gated MLP (gate, up, down)
    # full softmax attention
    n_heads: int = 0
    n_kv: int = 0
    head_dim: int = 0
    attn_gate: bool = False          # Qwen3.5: q_proj also produces an output gate
    # per-layer type list: "full", "sliding", "linear"
    layer_types: List[str] = field(default_factory=list)
    sliding_window: int = 0
    # global (full) layers can have their own geometry (Gemma 4)
    g_heads: int = 0
    g_kv: int = 0
    g_head_dim: int = 0
    k_eq_v: bool = False             # Gemma 4 global layers share K and V
    kv_shared_layers: int = 0        # Gemma 4 E-models reuse KV of earlier layers
    # Gated DeltaNet (linear attention)
    la_k_heads: int = 0
    la_v_heads: int = 0
    la_dk: int = 0
    la_dv: int = 0
    la_conv: int = 4
    # npu-llm's attention over T > 1 rows groups a KV head's query heads x rows into one QK / P.V GEMM with the fused
    # causal (or windowed) softmax + P' quantiser (qwen35.cc, gemma4_engine.cc); False: per query head, separate
    # softmax and quantiser
    attn_grouped: bool = True
    la_state_bytes: int = 2          # state stored in fp16 between steps (npu-llm --gdn-state f16; eval/reports/dn_state_*)
    # MoE
    n_experts: int = 0
    top_k: int = 0
    moe_inter: int = 0
    shared_inter: int = 0
    # speculative decoding support
    mtp_layers: int = 0
    draft_params: float = 0          # separate drafter (e.g. Gemma 4 "-assistant"): weights read per draft token
    ple_dim: int = 0                 # Gemma per-layer embeddings (lookup only)
    note: str = ""

    # ------------------------------------------------------------ params --
    def linear_layers(self, kind):
        """[(name, K_in, N_out, count_active_fraction)] for one layer of `kind`."""
        h = self.hidden
        mats = []
        if kind in ("full", "sliding"):
            if kind == "full" and self.g_heads:
                nh, nkv, hd = self.g_heads, self.g_kv, self.g_head_dim
            else:
                nh, nkv, hd = self.n_heads, self.n_kv, self.head_dim
            qn = nh * hd * (2 if self.attn_gate else 1)
            mats += [("q", h, qn), ("k", h, nkv * hd)]
            if not (kind == "full" and self.k_eq_v):
                mats += [("v", h, nkv * hd)]
            mats += [("o", nh * hd, h)]
        elif kind == "linear":
            kd = self.la_k_heads * self.la_dk
            vd = self.la_v_heads * self.la_dv
            mats += [("qkvz", h, 2 * kd + 2 * vd), ("ba", h, 2 * self.la_v_heads), ("out", vd, h)]
        if self.n_experts:
            mats += [("router", h, self.n_experts)]
            mats += [("experts", h, self.top_k * self.mlp_mats * self.moe_inter)]  # active
            if self.shared_inter:
                mats += [("shared", h, self.mlp_mats * self.shared_inter)]
        else:
            mats += [("mlp", h, self.mlp_mats * self.inter)]
        return mats

    def params_total(self):
        p = 0
        for t in self.layer_types:
            for name, k, n in self.linear_layers(t):
                if name == "experts":
                    p += self.n_experts * self.mlp_mats * self.moe_inter * self.hidden
                else:
                    p += k * n
        p += self.vocab * self.hidden * (1 if self.tied_embed else 2)
        p += self.ple_dim * self.layers * self.vocab
        return p

    def params_active_decode(self):
        """Weights read per decode step (excl. embedding lookup, incl. LM head)."""
        p = 0
        for t in self.layer_types:
            for name, k, n in self.linear_layers(t):
                p += k * n
        return p + self.vocab * self.hidden


def _qwen35(name, hidden, layers, inter, heads, kv, vh, tied, note=""):
    lt = ["linear", "linear", "linear", "full"] * (layers // 4)
    return ModelArch(name=name, hidden=hidden, layers=layers, vocab=248320, tied_embed=tied, inter=inter,
                     n_heads=heads, n_kv=kv, head_dim=256, attn_gate=True, layer_types=lt,
                     la_k_heads=16, la_v_heads=vh, la_dk=128, la_dv=128, mtp_layers=1, note=note)


MODELS = {
    "qwen3.5-9b": _qwen35("Qwen3.5-9B", 4096, 32, 12288, 16, 4, 32, False, "hybrid Gated-DeltaNet, MTP"),
    "qwen3.5-4b": _qwen35("Qwen3.5-4B", 2560, 32, 9216, 16, 4, 32, True, "hybrid Gated-DeltaNet, MTP"),
    "qwen3.5-2b": _qwen35("Qwen3.5-2B", 2048, 24, 6144, 8, 2, 16, True, "hybrid Gated-DeltaNet, MTP"),
    "qwen3.5-0.8b": _qwen35("Qwen3.5-0.8B", 1024, 24, 3584, 8, 2, 16, True, "hybrid Gated-DeltaNet, MTP (FPGA runs)"),
    "gemma-4-12b": ModelArch(
        name="Gemma-4-12B", hidden=3840, layers=48, vocab=262144, tied_embed=True, inter=15360,
        n_heads=16, n_kv=8, head_dim=256, layer_types=(["sliding"] * 5 + ["full"]) * 8, sliding_window=1024,
        g_heads=16, g_kv=1, g_head_dim=512, k_eq_v=True, draft_params=0.15e9,
        note="5:1 sliding/global, QAT q4_0; 4-layer assistant drafter (shared KV, clustered head)"),
    "gemma-4-e4b": ModelArch(
        name="Gemma-4-E4B", hidden=2560, layers=42, vocab=262144, tied_embed=True, inter=10240,
        n_heads=8, n_kv=2, head_dim=256, layer_types=(["sliding"] * 5 + ["full"]) * 7, sliding_window=512,
        g_heads=8, g_kv=2, g_head_dim=512, kv_shared_layers=18, ple_dim=256, draft_params=0.1e9,
        note="per-layer embeddings; assistant drafter"),
    "qwen3-8b": ModelArch(
        name="Qwen3-8B", hidden=4096, layers=36, vocab=151936, tied_embed=False, inter=12288,
        n_heads=32, n_kv=8, head_dim=128, layer_types=["full"] * 36, note="dense GQA baseline"),
    "qwen3.5-35b-a3b": ModelArch(
        name="Qwen3.5-35B-A3B", hidden=2048, layers=40, vocab=248320, tied_embed=False, inter=0,
        n_heads=16, n_kv=2, head_dim=256, attn_gate=True, layer_types=["linear", "linear", "linear", "full"] * 10,
        la_k_heads=16, la_v_heads=32, la_dk=128, la_dv=128, n_experts=256, top_k=8, moe_inter=512,
        shared_inter=512, mtp_layers=1, note="MoE 3B active"),
}


# ---------------------------------------------------------------- ops -------
@dataclass
class Op:
    kind: str            # "gemm" | "fgemm" (FP32 MXU mode) | "attn" | "state" | "vec"
    name: str
    M: int = 0           # token rows (T*B)
    N: int = 0
    K: int = 0
    w_bytes: float = 0   # bytes of stationary operand that must come from DRAM
    io_bytes: float = 0  # activation bytes in/out (may be cache resident)
    macs: float = 0
    vec_elems: float = 0  # VXU lane-ops (microcode uops x elements; see sw/ucode)
    sfu_elems: float = 0  # (unused; transcendentals are microcode on the FMA lanes)
    fmacs: float = 0      # FP32 MACs executed on the MXU FP mode
    dram_bytes: float = 0  # total bytes that must come from / go to DRAM
    epi_elems: float = 0   # GEMM output elements through the epilogue (DeltaNet rank-1 state update: the whole state)
    # attention: query rows per sequence (T), query / KV heads and sequences, for the as-issued prefill cost (hw.py)
    T: int = 1
    grouped: bool = True
    heads: int = 0
    kv_heads: int = 0
    seqs: int = 1
    prefix: int = 0      # attention: KV positions every sequence shares (read once for all; npu-llm --shared-prefix)
    v_bpe: float = 0.0     # attention: bytes per V-cache element (its K x N rows may be narrower than a line, hw.py)


def decode_step_ops(m: ModelArch, ctx: int, T: int = 1, B: int = 1, wfmt="q4", kvfmt="q8",
                    head_wfmt="q8", lm_rows: Optional[int] = None, draft_vocab: Optional[int] = None,
                    prefix: int = 0) -> List[Op]:
    """Ops for one forward step processing T tokens for each of B sequences
    with context length `ctx` (tokens already in the cache).

    lm_rows: tokens that need logits (default all T*B).  draft_vocab: if set,
    the LM head is a truncated-vocabulary head (speculative drafting)."""
    bpw = WEIGHT_BPW[wfmt]
    hbpw = WEIGHT_BPW[head_wfmt or wfmt]
    kvb = KV_BYTES[kvfmt]
    MT = T * B
    ops: List[Op] = []
    h = m.hidden
    for li, t in enumerate(m.layer_types):
        for name, k, n in m.linear_layers(t):
            if name == "experts" and B * T > 1:
                # distinct experts touched by MT tokens (uniform routing)
                frac = 1 - (1 - m.top_k / m.n_experts) ** MT
                n_eff = int(m.n_experts * frac * m.mlp_mats * m.moe_inter)
                ops.append(Op("gemm", f"L{li}.{name}", MT * m.top_k // max(1, int(m.n_experts * frac)) or 1, n_eff, k,
                              w_bytes=n_eff * k * bpw / 8, macs=MT * m.top_k * m.mlp_mats * m.moe_inter * k))
                continue
            ops.append(Op("gemm", f"L{li}.{name}", MT, n, k, w_bytes=n * k * bpw / 8, macs=MT * n * k,
                          io_bytes=MT * (k + n) * 2))
        # per token, lane-ops per element measured in sw/npu_llm traces (sw/ucode library): 2x fused RMSNorm+Q8 (31.2),
        # Q8 of the attention output (22.1), fused SwiGLU+Q8 (33.0 with the EXP2 uop; 49.0 before); residual adds are
        # fused into the GEMM epilogue
        inter_a = m.inter or (m.moe_inter * m.top_k + m.shared_inter)
        # bytes the VXU requests for them (bound the ops at tens of rows): CAL (host emulation, npu-llm NL_HWPROF,
        # Qwen3.5-9B verify step of 32 sequences x 5 rows): RMSNorm + Q8 ~13 bytes per element of h (fp32 in, the
        # weights re-read per row, int8 + scales out), SwiGLU + Q8 ~9 per intermediate element
        ops.append(Op("vec", f"L{li}.elem", M=MT, vec_elems=MT * (2 * 31.2 * h + 22.1 * h + 33.0 * inter_a),
                      dram_bytes=MT * (2 * 13 * h + 9 * inter_a)))
        if t in ("full", "sliding"):
            if t == "full" and m.g_heads:
                nh, nkv, hd = m.g_heads, m.g_kv, m.g_head_dim
            else:
                nh, nkv, hd = m.n_heads, m.n_kv, m.head_dim
            L = ctx + T if t == "full" else min(ctx + T, m.sliding_window)
            shared = m.kv_shared_layers and li >= m.layers - m.kv_shared_layers
            kv_planes = 1 if (t == "full" and m.k_eq_v) else 2
            S = min(prefix, L) if B > 1 else 0  # a prefix shared by the B sequences: its K / V read once
            kv_read = (B * (L - S) + S) * nkv * hd * kv_planes * kvb
            # QK^T and PV on the MXU int8 path; per score: two-pass decode softmax with P quantisation, 27.8 lane-ops
            # with the EXP2 uop (45.6 before; sw/npu_llm traces, ratio measured at 1.1k scores applied to the 8k value)
            # MXU rows per attention GEMM as sw/npu_llm issues them (one sequence at a time): decode groups the G
            # query heads of a KV head (QK and PV); verify rows (T > 1) run QK with T rows per head and PV per row
            # with G rows
            G = max(1, nh // nkv)
            rows = G if T == 1 else (T + G) / 2
            if kvfmt == "q4r":
                for nm, rr in (("q", nh), ("k", nkv), ("v", nkv), ("o", nh)):
                    ops.append(Op("fgemm", f"L{li}.rot_{nm}", M=MT * rr, N=hd, K=hd, w_bytes=hd * hd * 4,
                                  fmacs=MT * rr * hd * hd, io_bytes=MT * rr * hd * 8))
            ops.append(Op("attn", f"L{li}.attn", M=rows, N=L, K=hd, T=T, grouped=m.attn_grouped, heads=nh, kv_heads=nkv, seqs=B,
                          prefix=S,
                          v_bpe=0.5 if kvfmt.startswith("q4") else (1.0 if kvfmt == "q8" else 2.0),
                          w_bytes=kv_read, macs=B * T * nh * L * hd * 2,
                          vec_elems=B * T * nh * L * 27.8 + B * T * nh * hd * 60,
                          dram_bytes=kv_read + (0 if shared else B * T * nkv * hd * kv_planes * kvb)))
        elif t == "linear":
            st = B * m.la_v_heads * m.la_dk * m.la_dv * m.la_state_bytes
            # recurrence on the MXU FP32 mode: [u;p] = g * [k;q] S (alpha per head), S = g*S + k (b(v-u))^T (beta per
            # head): the decay g is folded into the two state GEMMs, so the state is read twice and written once
            # (3 dk*dv FMAs/head/token); gating, l2norm, short conv and output norm on the VXU
            nst = m.la_v_heads * m.la_dk * m.la_dv
            ops.append(Op("state", f"L{li}.deltanet", M=MT, N=m.la_v_heads, K=m.la_dk * m.la_dv,
                          w_bytes=st, dram_bytes=3 * st, fmacs=MT * 3 * nst + B * nst, epi_elems=B * nst,
                          # sw/npu_llm decode traces: gates, l2norm, short conv, delta/output and output norm = 309
                          # lane-ops per head x (dk + dv) per token (615 with the separate VXU decay pass; 0.8B trace:
                          # DeltaNet lane-ops 47.6M -> 23.9M per step, DRAM 650 -> 612 MB); x 231/324 with the gates of
                          # all heads in one row per token (docs/results/gdn_gate_rows.log)
                          vec_elems=MT * m.la_v_heads * (m.la_dk + m.la_dv) * 220))
    rows = MT if lm_rows is None else lm_rows
    vocab = draft_vocab or m.vocab
    ops.append(Op("gemm", "lm_head", rows, vocab, h, w_bytes=vocab * h * hbpw / 8, macs=rows * vocab * h,
                  vec_elems=rows * vocab * 2))
    for o in ops:
        if o.kind in ("gemm", "fgemm"):
            o.dram_bytes = o.w_bytes
    return ops


def mtp_draft_ops(m: ModelArch, ctx: int, B: int = 1, wfmt="q4", draft_vocab: Optional[int] = None,
                  kvfmt="q8", T: int = 1) -> List[Op]:
    """One MTP draft token: one extra full-attention transformer layer + LM head.  T > 1: the first draft of a
    speculative round, whose MTP pass runs over all T = k + 1 verified rows of every sequence (their MTP KV entries)
    and drafts from the accepted row of each (npu-llm mtp_batch_graph); the head sees B rows."""
    one = ModelArch(**{**m.__dict__, "layer_types": ["full"], "layers": 1})
    ops = decode_step_ops(one, ctx, T=T, B=B, wfmt=wfmt, kvfmt=kvfmt, draft_vocab=draft_vocab, lm_rows=B)
    # MTP fuses [embed; hidden] -> hidden first (2h x h projection)
    ops.append(Op("gemm", "mtp.fc", B * T, m.hidden, 2 * m.hidden, w_bytes=2 * m.hidden * m.hidden * WEIGHT_BPW[wfmt] / 8,
                  macs=B * T * 2 * m.hidden * m.hidden, dram_bytes=2 * m.hidden * m.hidden * WEIGHT_BPW[wfmt] / 8))
    return ops


def drafter_ops(m: ModelArch, B: int = 1, wfmt="q4") -> List[Op]:
    """One draft token from a small separate drafter that reuses the main KV cache."""
    wb = m.draft_params * WEIGHT_BPW[wfmt] / 8
    return [Op("gemm", "drafter", B, int(m.draft_params / 1024), 1024, w_bytes=wb, dram_bytes=wb, macs=B * m.draft_params),
            Op("vec", "drafter.elem", M=B, vec_elems=B * 1024 * 4 * 150)]


def prefill_chunk_ops(m: ModelArch, ctx: int, chunk: int, wfmt="q4", kvfmt="q8") -> List[Op]:
    """Prefill `chunk` tokens on top of `ctx` cached tokens.  Only the last
    token needs logits."""
    return decode_step_ops(m, ctx, T=chunk, B=1, wfmt=wfmt, kvfmt=kvfmt, lm_rows=1)


if __name__ == "__main__":
    for k, m in MODELS.items():
        pa = m.params_active_decode()
        print(f"{m.name:18s} total {m.params_total()/1e9:6.2f}B  read/step {pa/1e9:5.2f}B params"
              f" = {pa*WEIGHT_BPW['q4']/8/1e9:5.2f} GB @q4")
