"""Generate engine unit-test vectors by running descriptors on the functional
model.  Each case = input memory segments + descriptors + expected output
segments (bit-exact).  Usage: python gen_tests.py <vxu|gemm|copy|all> <outdir>"""
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "sw", "pynpu"))
import pynpu as P  # noqa: E402

sim = P.Sim()
rng = np.random.default_rng(1234)


class Case:
    def __init__(self, name):
        self.name, self.inputs, self.descs, self.outputs = name, [], [], []

    def inp(self, *arrs):
        for a in arrs:
            if a is not None:
                self.inputs.append((a.ctypes.data, a.tobytes()))
        return self

    def run(self, *descs):
        self.descs += descs
        sim.run(*descs)
        return self

    def out(self, *arrs):
        self.outputs += list(arrs)
        self.snap = [a.tobytes() for a in self.outputs]  # expected values as produced by this case's run
        return self

    def write(self, f):
        nb = self.name.encode()
        f.write(struct.pack("<II", 1, len(nb)) + nb)
        for a, b in self.inputs:
            f.write(struct.pack("<IQQ", 2, a, len(b)) + b)
        for d in self.descs:
            f.write(struct.pack("<I", 3) + d.bytes())
        for a, sb in zip(self.outputs, self.snap):
            if a.tobytes() != sb:  # a later case wrote into this one's memory: the vectors would be wrong
                raise SystemExit(f"{self.name}: expected output changed after its run (memory overlap)")
            f.write(struct.pack("<IQQ", 4, a.ctypes.data, a.nbytes) + sb)


KEEP = []  # keep arrays alive so addresses stay unique


def arr(x):
    KEEP.append(x)
    return x


# ------------------------------------------------------------------ VXU ----
def vxu_cases():
    cases = []
    unary = ["EXP", "LOG", "SQRT", "RSQRT", "RECIP", "TANH", "SIGMOID", "SILU", "GELU", "GELU_TANH", "RELU", "ABS",
             "NEG", "SOFTPLUS", "SIN", "COS", "ERF", "FLOOR", "TRUNC", "COPY"]
    for name in unary:
        fn = getattr(P, "NPU_V_" + name)
        R, C = 3, 300
        x = arr((rng.standard_normal((R, C)) * 3).astype(np.float32))
        if name in ("LOG", "SQRT", "RSQRT"):
            x = arr(np.abs(x) + np.float32(1e-3))
        x[0, :8] = [0.0, -0.0, np.inf, -np.inf, np.nan, 1e-30, -1e30, 88.5]
        y = arr(np.zeros((R, C), np.float32))
        c = Case(f"vxu_{name.lower()}").inp(x, y)
        c.run(P.vec(fn, R, C, x, y, P.NPU_DT_F32, P.NPU_DT_F32, rs0=C * 4, rsD=C * 4)).out(y)
        cases.append(c)
    # binary with broadcast and dtype conversions
    for name in ["ADD", "SUB", "MUL", "DIV", "MAX", "MIN", "CMP_GT", "CMP_EQ", "POW", "SWIGLU", "GEGLU", "SUBR"]:
        fn = getattr(P, "NPU_V_" + name)
        R, C = 4, 77
        x = arr(rng.standard_normal((R, C)).astype(np.float32))
        b = arr(rng.standard_normal((C,)).astype(np.float32))
        if name == "POW":
            x = arr(np.abs(x) + np.float32(0.1))
        y = arr(np.zeros((R, C), np.uint16))  # bf16 output
        c = Case(f"vxu_{name.lower()}_bcast_bf16").inp(x, b, y)
        c.run(P.vec(fn, R, C, x, y, P.NPU_DT_F32, P.NPU_DT_BF16, rs0=C * 4, rsD=C * 2, src1=b, rs1=0, imm0=1.5)).out(y)
        cases.append(c)
    # three-operand
    R, C = 2, 513
    a, b, cc = (arr(rng.standard_normal((R, C)).astype(np.float32)) for _ in range(3))
    y = arr(np.zeros((R, C), np.float32))
    cases.append(Case("vxu_fma").inp(a, b, cc, y).run(
        P.vec(P.NPU_V_FMA, R, C, a, y, 0, 0, rs0=C * 4, rsD=C * 4, src1=b, rs1=C * 4, src2=cc, rs2=C * 4)).out(y))
    m = arr((rng.random((R, C)) > 0.5).astype(np.float32))
    y2 = arr(np.zeros((R, C), np.float32))
    cases.append(Case("vxu_where").inp(m, a, b, y2).run(
        P.vec(P.NPU_V_WHERE, R, C, m, y2, 0, 0, rs0=C * 4, rsD=C * 4, src1=a, rs1=C * 4, src2=b, rs2=C * 4)).out(y2))
    # input dtypes: bf16, f16, int8, int32 -> f32 ; f32 -> f16, int8, int32
    for dtin, npdt, mk in [(P.NPU_DT_BF16, np.uint16, lambda n: (rng.standard_normal(n).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)),
                           (P.NPU_DT_F16, np.float16, lambda n: rng.standard_normal(n).astype(np.float16)),
                           (P.NPU_DT_I8, np.int8, lambda n: rng.integers(-128, 128, n).astype(np.int8)),
                           (P.NPU_DT_I32, np.int32, lambda n: rng.integers(-100000, 100000, n).astype(np.int32))]:
        x = arr(mk(1000))
        y = arr(np.zeros(1000, np.float32))
        cases.append(Case(f"vxu_load_dt{dtin}").inp(x, y).run(P.vec(P.NPU_V_COPY, 1, 1000, x, y, dtin, P.NPU_DT_F32)).out(y))
    for dtout, npdt in [(P.NPU_DT_F16, np.float16), (P.NPU_DT_I8, np.int8), (P.NPU_DT_I32, np.int32), (P.NPU_DT_U8, np.uint8)]:
        x = arr((rng.standard_normal(999) * 100).astype(np.float32))
        y = arr(np.zeros(999, npdt))
        cases.append(Case(f"vxu_store_dt{dtout}").inp(x, y).run(P.vec(P.NPU_V_COPY, 1, 999, x, y, P.NPU_DT_F32, dtout)).out(y))
    # reductions
    for name in ["RSUM", "RMAX", "RMIN", "RSUMSQ", "RPROD", "RARGMAX", "RARGMIN", "RDOT"]:
        fn = getattr(P, "NPU_V_" + name)
        R, C = 5, 1000
        x = arr((rng.standard_normal((R, C)) * (0.01 if name == "RPROD" else 1) + (1 if name == "RPROD" else 0)).astype(np.float32))
        y = arr(np.zeros(R, np.int64 if "ARG" in name else np.float32))
        z = arr(rng.standard_normal((R, C)).astype(np.float32))
        dtD = P.NPU_DT_I64 if "ARG" in name else P.NPU_DT_F32
        cases.append(Case(f"vxu_{name.lower()}").inp(x, y, z).run(
            P.vec(fn, R, C, x, y, P.NPU_DT_F32, dtD, rs0=C * 4, rsD=y.itemsize, src1=z, rs1=C * 4, imm0=0.5)).out(y))
    # fused row ops
    R, C = 4, 700
    x = arr(rng.standard_normal((R, C)).astype(np.float32))
    y = arr(np.zeros((R, C), np.float32))
    cases.append(Case("vxu_softmax_causal").inp(x, y).run(
        P.vec(P.NPU_V_SOFTMAX, R, C, x, y, 0, 0, rs0=C * 4, rsD=C * 4, imm0=0.125, imm2=300)).out(y))
    mask = arr(np.where(rng.random((R, C)) > 0.2, 0, -np.inf).astype(np.float32))
    y = arr(np.zeros((R, C), np.uint16))
    cases.append(Case("vxu_softmax_mask_bf16").inp(x, mask, y).run(
        P.vec(P.NPU_V_SOFTMAX, R, C, x, y, 0, P.NPU_DT_BF16, rs0=C * 4, rsD=C * 2, src2=mask, rs2=C * 4, imm0=1.0, imm2=-1)).out(y))
    y = arr(np.zeros((R, C), np.float32))
    cases.append(Case("vxu_logsoftmax").inp(x, y).run(
        P.vec(P.NPU_V_LOGSOFTMAX, R, C, x, y, 0, 0, rs0=C * 4, rsD=C * 4, imm0=1.0, imm2=-1)).out(y))
    w = arr(rng.standard_normal(C).astype(np.float32))
    bb = arr(rng.standard_normal(C).astype(np.float32))
    xb = arr((x.view(np.uint32) >> 16).astype(np.uint16))
    y = arr(np.zeros((R, C), np.uint16))
    cases.append(Case("vxu_rmsnorm_bf16").inp(xb, w, y).run(
        P.vec(P.NPU_V_RMSNORM, R, C, xb, y, P.NPU_DT_BF16, P.NPU_DT_BF16, rs0=C * 2, rsD=C * 2, src1=w, imm0=1e-6, imm1=1.0, imm3=1.0 / C)).out(y))
    y = arr(np.zeros((R, C), np.float32))
    cases.append(Case("vxu_layernorm").inp(x, w, bb, y).run(
        P.vec(P.NPU_V_LAYERNORM, R, C, x, y, 0, 0, rs0=C * 4, rsD=C * 4, src1=w, src2=bb, imm0=1e-5, imm3=1.0 / C)).out(y))
    y = arr(np.zeros((R, C), np.float32))
    cases.append(Case("vxu_l2norm").inp(x, y).run(
        P.vec(P.NPU_V_L2NORM, R, C, x, y, 0, 0, rs0=C * 4, rsD=C * 4, imm0=1e-6)).out(y))
    D = 128
    q = arr(rng.standard_normal((6, D)).astype(np.float32))
    cs = arr(rng.standard_normal((6, D // 2)).astype(np.float32))
    sn = arr(rng.standard_normal((6, D // 2)).astype(np.float32))
    y = arr(np.zeros((6, D), np.float32))
    cases.append(Case("vxu_rope").inp(q, cs, sn, y).run(
        P.vec(P.NPU_V_ROPE, 6, D, q, y, 0, 0, rs0=D * 4, rsD=D * 4, src1=cs, rs1=D * 2, src2=sn, rs2=D * 2)).out(y))
    for K in (128, 4096 + 64, 77):
        x = arr(rng.standard_normal((3, K)).astype(np.float32))
        x[1, :40] = 0
        qd = arr(np.zeros((3, K), np.int8))
        nb = (K + 31) // 32
        sc = arr(np.zeros((3, nb), np.float16))
        cases.append(Case(f"vxu_quant_q8_K{K}").inp(x, qd, sc).run(
            P.vec(P.NPU_V_QUANT_Q8, 3, K, x, qd, 0, P.NPU_DT_I8, rs0=K * 4, rsD=K, src2=sc, dt2=P.NPU_DT_F16, rs2=nb * 2)).out(qd, sc))
    ps = arr(rng.random(256).astype(np.float32))
    x = arr(rng.random((2, 256)).astype(np.float32))
    qd = arr(np.zeros((2, 256), np.int8))
    sc = arr(np.zeros((2, 8), np.uint16))
    cases.append(Case("vxu_quant_q8_prescale_bf16scale").inp(x, ps, qd, sc).run(
        P.vec(P.NPU_V_QUANT_Q8, 2, 256, x, qd, 0, P.NPU_DT_I8, rs0=1024, rsD=256, src1=ps, rs1=0, src2=sc, dt2=P.NPU_DT_BF16,
              rs2=16, prog=P.desc.uprog(0x200 | P.NPU_V_QUANT_Q8))).out(qd, sc))
    # int4 quantisation (int4 KV cache): packed int4 out0 (two per byte), block-32 scales (K cache) or one scale
    # per row (V cache); a partial last block and a multi-pass row
    for K, R in ((256, 3), (130, 2), (4096 + 64, 2)):
        x = arr(rng.standard_normal((R, K)).astype(np.float32))
        x[0, :40] = 0
        qd = arr(np.zeros((R, K // 2), np.uint8))
        nb = (K + 31) // 32
        sc = arr(np.zeros((R, nb), np.float16))
        cases.append(Case(f"vxu_quant_q4_K{K}").inp(x, qd, sc).run(
            P.vec(P.NPU_V_QUANT_Q8, R, K, x, qd, 0, P.NPU_DT_I4, rs0=K * 4, rsD=K // 2, src2=sc, dt2=P.NPU_DT_F16,
                  rs2=nb * 2, prog=P.desc.uprog(0x318))).out(qd, sc))
    x = arr(rng.standard_normal((4, 256)).astype(np.float32))
    qd = arr(np.zeros((4, 128), np.uint8))
    sc = arr(np.zeros((4, 1), np.float16))
    cases.append(Case("vxu_quant_q4_row").inp(x, qd, sc).run(
        P.vec(P.NPU_V_QUANT_Q8, 4, 256, x, qd, 0, P.NPU_DT_I4, rs0=1024, rsD=128, src2=sc, dt2=P.NPU_DT_F16, rs2=2,
              prog=P.desc.uprog(0x319))).out(qd, sc))
    # npu-llm fused programs on the EXP2 uop (stream layouts as in sw/npu_llm): decode softmax + P' quantisation
    # with per-token V scales, and the fused GLU / sigmoid-gate + int8 quantisation
    for L in (300, 64):
        R = 4
        sc_in = arr((rng.standard_normal((R, L)) * 4).astype(np.float32))
        vs = arr((rng.random(L) * 0.02 + 1e-3).astype(np.float16))
        pq = arr(np.zeros((R, L), np.int8))
        nb = (L + 31) // 32
        ps = arr(np.zeros((R, nb), np.float32))  # f32 block scales, as sw/npu_llm
        cases.append(Case(f"vxu_llm_softmax_pq2_dec_L{L}").inp(sc_in, vs, pq, ps).run(
            P.vec(0x317, R, L, sc_in, pq, 0, P.NPU_DT_I8, rs0=L * 4, rsD=L, src1=vs, dt1=P.NPU_DT_F16, rs1=0,
                  src2=ps, dt2=P.NPU_DT_F32, rs2=nb * 4, imm0=0.0625, prog=P.desc.uprog(0x317))).out(pq, ps))
    I2 = 200
    for fid, nm in ((0x301, "swiglu_q8"), (0x30a, "geglu_q8")):
        x = arr((rng.standard_normal((3, 2 * I2)) * 3).astype(np.float32))
        x[0, :5] = np.float32([0, -0.0, 80, -80, 1e-30])
        qd = arr(np.zeros((3, I2), np.int8))
        sc = arr(np.zeros((3, (I2 + 31) // 32), np.float16))
        cases.append(Case(f"vxu_llm_{nm}").inp(x, qd, sc).run(
            P.vec(fid, 3, 2 * I2, x, qd, 0, P.NPU_DT_I8, rs0=2 * I2 * 4, rsD=I2, src2=sc, dt2=P.NPU_DT_F16,
                  rs2=sc.shape[1] * 2, prog=P.desc.uprog(fid))).out(qd, sc))
    x = arr((rng.standard_normal((3, 256)) * 3).astype(np.float32))
    g = arr((rng.standard_normal((3, 256)) * 6).astype(np.float32))
    qd = arr(np.zeros((3, 256), np.int8))
    sc = arr(np.zeros((3, 8), np.float16))
    cases.append(Case("vxu_llm_sigmul_q8").inp(x, g, qd, sc).run(
        P.vec(0x303, 3, 256, x, qd, 0, P.NPU_DT_I8, rs0=1024, rsD=256, src1=g, rs1=1024, src2=sc, dt2=P.NPU_DT_F16,
              rs2=16, prog=P.desc.uprog(0x303))).out(qd, sc))
    # NPU_CAPS_LDOFF: the DeltaNet conv of T rows per sequence (CONVT_T: LD / ST at row offsets j x cols), 3
    # sequences with a gap between their windows, C = 600 (row offsets of 2400 bytes start mid-beat)
    C, Bq = 600, 3
    for T in (3, 5):
        fid = 0x31c + T
        wseq = (3 + 8) * C
        win = arr(rng.standard_normal((Bq, 3 + 8, C)).astype(np.float32))
        wt = arr(rng.standard_normal((4, C)).astype(np.float32))
        y = arr(np.zeros((Bq, T, C), np.float32))
        cases.append(Case(f"vxu_llm_convt_{T}").inp(win, wt, y).run(
            P.vec(fid, Bq, C, win, y, 0, 0, rs0=wseq * 4, rsD=T * C * 4, src1=wt, rs1=0, prog=P.desc.uprog(fid))).out(y))
    x = arr(rng.standard_normal((3, 600)).astype(np.float32))
    y = arr(np.zeros((3, 600), np.float32))
    cases.append(Case("vxu_cumsum").inp(x, y).run(P.vec(P.NPU_V_CUMSUM, 3, 600, x, y, 0, 0, rs0=2400, rsD=2400)).out(y))
    # DeltaNet-style: batched rank-1 update and row-dot, per-batch scalar broadcast
    H, Dk, Dv = 4, 64, 48
    S = arr(rng.standard_normal((H, Dv, Dk)).astype(np.float32))
    kv = arr(rng.standard_normal((H, Dk)).astype(np.float32))
    dv = arr(rng.standard_normal((H, Dv)).astype(np.float32))
    S2 = arr(np.zeros_like(S))
    cases.append(Case("vxu_rank1_batched").inp(S, kv, dv, S2).run(
        P.vec(P.NPU_V_RANK1, Dv, Dk, S, S2, 0, 0, rs0=Dk * 4, rsD=Dk * 4, src1=dv, rs1=4, cs1=0, src2=kv, rs2=0, cs2=1,
              imm0=0.97, batch=H, bs0=Dv * Dk * 4, bs1=Dv * 4, bsD=Dv * Dk * 4, bs2=Dk * 4)).out(S2))
    o = arr(np.zeros((H, Dv), np.float32))
    cases.append(Case("vxu_rowdot_batched").inp(S, kv, o).run(
        P.vec(P.NPU_V_ROWDOT, Dv, Dk, S, o, 0, 0, rs0=Dk * 4, rsD=4, src1=kv, rs1=0, cs1=1,
              batch=H, bs0=Dv * Dk * 4, bs1=Dk * 4, bsD=Dv * 4)).out(o))
    # per-batch scalar broadcast multiply (rs=0, cs=0)
    g = arr(rng.random(H).astype(np.float32))
    S3 = arr(np.zeros_like(S))
    cases.append(Case("vxu_scalar_bcast_batched").inp(S, g, S3).run(
        P.vec(P.NPU_V_MUL, Dv, Dk, S, S3, 0, 0, rs0=Dk * 4, rsD=Dk * 4, src1=g, rs1=0, cs1=0,
              batch=H, bs0=Dv * Dk * 4, bs1=4, bsD=Dv * Dk * 4)).out(S3))
    # strided rows (rs != cols*esize) and unaligned base
    big = arr(rng.standard_normal(5000).astype(np.float32))
    y = arr(np.zeros(4000, np.float32))
    cases.append(Case("vxu_unaligned_strided").inp(big, y).run(
        P.vec(P.NPU_V_SILU, 7, 300, big[3:], y[5:], 0, 0, rs0=1300 * 1 + 4, rsD=1204)).out(y))
    cases += vxu_edge_cases()
    return _with_uprogs(cases)


# ---- VXU corner cases: hand-written microprograms + special values ----------
_SPECIAL = [0x00000000, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x7fc00001, 0x7f800001,
            0xff800123, 0x00000001, 0x807fffff, 0x00400000, 0x00800000, 0x80800000, 0x7f7fffff, 0xff7fffff,
            0x3f000000, 0xbf000000, 0x3fc00000, 0xbfc00000, 0x40200000, 0xc0200000, 0x3f800000, 0xbf800000,
            0x4b000000, 0x4b000001, 0xcb7fffff, 0x4affffff, 0x3effffff, 0x3f000001, 0x33000000, 0x33000001,
            0x387fc000, 0x477ff000, 0x477fefff, 0x47800000, 0x38800000, 0x387fffff, 0x5f000000, 0xdf000000,
            0x5effffff, 0x5eff6000, 0x4f000000, 0xcf000000, 0x4effffff, 0x43000000, 0xc3000000, 0x437f0000,
            0x43800000, 0xc3010000, 0x43c80000, 0x43c88000, 0xc3c80000, 0x447a0000, 0x3f7fffff, 0xbf7fffff,
            0x3f400000, 0x40400000, 0x40a00000, 0xc0a00000, 0x00000400, 0x80000003, 0x34000000, 0x2f800000,
            0x7e000000, 0x3effffff, 0x3f7f0000, 0x3f810000, 0x3e800000, 0x41200000]


def _f32(bits):
    return np.array(bits, np.uint32).view(np.float32)


def _mix(erng, shape, frac=0.4, scale_exp=(-40, 40)):
    """Random floats with a fraction of special bit patterns."""
    n = int(np.prod(shape))
    e = erng.integers(scale_exp[0], scale_exp[1], n).astype(np.float64)
    x = (erng.standard_normal(n) * np.exp2(e)).astype(np.float32)
    sp = erng.random(n) < frac
    x[sp] = _f32(erng.choice(np.array(_SPECIAL, np.uint32), int(sp.sum())))
    return x.reshape(shape)


def _prog(build):
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "sw", "ucode"))
    import npu_ucode
    g = npu_ucode.Prog("t")
    build(g)
    w = np.zeros(P.NPU_UPROG_MAX, np.uint64)
    w[:len(g.uops)] = g.uops
    return arr(w)


def vxu_edge_cases():
    erng = np.random.default_rng(777)
    cases = []
    I = P

    # 1. every lane-ALU uop on special values (a, b, c from three streams), f32 out
    ops = ["ADD", "SUB", "MUL", "FMA", "FNMA", "MAX", "MIN", "CMPGT", "CMPEQ", "SEL", "ABS", "NEG", "FLOOR", "TRUNC",
           "RNE", "LDEXP", "GETEXP", "GETMANT", "TBLRCP", "TBLRSQ", "MOV", "ISNAN", "COPYSIGN", "EXP2", "RNDDT", "RNDDT"]
    for idx, op in enumerate(ops):
        R, C = 3, 300
        a = arr(_mix(erng, (R, C)))
        b = arr(_mix(erng, (R, C)))
        cc = arr(_mix(erng, (R, C)))
        if op == "LDEXP":
            b = arr(np.concatenate([erng.integers(-300, 300, C).astype(np.float32),
                                    (erng.standard_normal(C) * 100).astype(np.float32), _mix(erng, (C,))]).reshape(R, C))
        if op == "EXP2":  # full range, the +-128 / -126 boundaries, tiny and subnormal arguments, specials
            a = arr(np.concatenate([erng.uniform(-130, 130, C).astype(np.float32),
                                    np.ldexp(erng.uniform(-1, 1, C), erng.integers(-150, 2, C)).astype(np.float32),
                                    np.concatenate([np.float32([127.99999, 128, -126, -126.00001, -127, -125.99999, 0, -0.0]),
                                                    erng.uniform(-127, -125, C - 8).astype(np.float32)])]).reshape(R, C))
            a[2, -20:] = _mix(erng, (20,))
        if op in ("FMA", "FNMA", "ADD", "SUB"):  # exercise cancellation / exact zeros
            b[1] = -a[1]
            cc[2] = -(a[2] * b[2])
        dt2 = P.NPU_DT_F32
        if op == "RNDDT":
            dt2 = P.NPU_DT_BF16 if idx == len(ops) - 2 else P.NPU_DT_F16
        y = arr(np.zeros((R, C), np.float32))
        opc = getattr(I, "NPU_U_" + op)

        def body(g, opc=opc):
            g.pass_(0)
            g.ld("v0", 0)
            g.ld("v1", 1)
            g.ld("v2", 2)
            g.emit(opc, "v3", "v0", "v1", "v2")
            g.st(0, "v3")
            g.endpass()
            g.end()
        prog = _prog(body)
        src2 = cc if dt2 == P.NPU_DT_F32 else None
        name = f"vxu_e_op_{op.lower()}" + (f"_dt{dt2}" if op == "RNDDT" else "")
        cases.append(Case(name).inp(a, b, cc, y).run(
            P.vec(0, R, C, a, y, 0, 0, rs0=C * 4, rsD=C * 4, src1=b, rs1=C * 4, src2=src2, dt2=dt2, rs2=C * 4,
                  prog=prog)).out(y))

    # 2. reductions: exact tree order at many column counts, -0 / NaN / ties / inf
    def red_rows(cols, kind):
        rows = []
        rows.append(np.full(cols, -0.0, np.float32))                                   # all -0
        rows.append(_f32(erng.choice([0, 0x80000000], cols).astype(np.uint32)))         # +-0 mix
        r = (erng.standard_normal(cols)).astype(np.float32)
        r[erng.integers(0, cols)] = _f32([0x7fc00123])[0]
        rows.append(r)                                                                   # NaN somewhere
        rows.append(erng.standard_normal(cols).astype(np.float32) * (0.01 if kind == "RMUL" else 1) +
                    (1 if kind == "RMUL" else 0))                                        # random
        rows.append(_f32(erng.choice([0x7f800000, 0xff800000, 0x3f800000], cols).astype(np.uint32)))  # infs
        t = erng.integers(-3, 3, cols).astype(np.float32)
        rows.append(t)                                                                   # many ties
        rows.append(_f32(erng.integers(1, 0x00800000, cols).astype(np.uint32)) *
                    np.where(erng.random(cols) < 0.5, -1, 1).astype(np.float32))         # subnormals
        rows.append(_mix(erng, (cols,), 0.2, (-3, 3)))
        return np.stack(rows).astype(np.float32)

    for kind, init in [("RSUM", -0.0), ("RMAX", float("-inf")), ("RMIN", float("inf")), ("RMUL", 1.0),
                       ("RARGMAX", float("-inf")), ("RARGMIN", float("inf"))]:
        for cols in (1, 9, 33, 255, 256, 257, 513, 1027):
            x = arr(red_rows(cols, kind))
            R = x.shape[0]
            y = arr(np.zeros(R, np.float32))
            yi = arr(np.zeros(R, np.float32))
            opc = getattr(I, "NPU_U_" + kind)

            def body(g, opc=opc, init=init, kind=kind):
                g.op("SET", "s3", init)
                g.op("SET", "s4", 0.0)
                g.pass_(0)
                g.ld("v0", 0)
                g.emit(opc, "s3", "v0")
                g.endpass()
                g.pass_(3)
                g.st(0, "s3")
                g.st(1, "s4")
                g.endpass()
                g.end()
            cases.append(Case(f"vxu_e_{kind.lower()}_c{cols}").inp(x, y, yi).run(
                P.vec(0, R, cols, x, y, 0, 0, rs0=cols * 4, rsD=4, src2=yi, rs2=4, prog=_prog(body))).out(y, yi))

    # 3. SEG32MAX / EXPAND32 (incl. in place) / seg32 stores / single-element segments with NaN payloads
    for cols in (1, 33, 65, 100, 257, 289, 300, 545):
        R = 6
        x = arr(_mix(erng, (R, cols), 0.3, (-5, 5)))
        x[1] = _f32(erng.choice([0, 0x80000000], cols).astype(np.uint32))
        x[2, -1] = _f32([0x7fc0abcd])[0]
        x[3, ::32] = _f32([0xffc00042])[0]
        nb = (cols + 31) // 32
        y = arr(np.zeros((R, cols), np.float32))
        s = arr(np.zeros((R, nb), np.float32))

        def body(g):
            g.pass_(0)
            g.ld("v0", 0)
            g.op("ABS", "v4", "v0")
            g.op("SEG32MAX", "v1", "v0")
            g.st(1, "v1", seg32=True)
            g.op("SEG32MAX", "v4", "v4")
            g.op("EXPAND32", "v4", "v4")
            g.op("EXPAND32", "v2", "v1")
            g.op("ADD", "v2", "v2", "v4")
            g.st(0, "v2")
            g.endpass()
            g.end()
        cases.append(Case(f"vxu_e_seg32_c{cols}").inp(x, y, s).run(
            P.vec(0, R, cols, x, y, 0, 0, rs0=cols * 4, rsD=cols * 4, src2=s, rs2=nb * 4, prog=_prog(body))).out(y, s))

    # 4. SCAN (in place, with carried scalar), SCAN of a scalar operand
    for cols in (1, 255, 600):
        R = 4
        x = arr(_mix(erng, (R, cols), 0.05, (-3, 3)))
        y = arr(np.zeros((R, cols), np.float32))
        t = arr(np.zeros((R, 2), np.float32))

        def body(g):
            g.op("SET", "s2", 0.5)
            g.pass_(0)
            g.ld("v0", 0)
            g.op("SCAN", "v0", "v0", 0, "s2")
            g.op("SCAN", "v1", "imm0", 0, "s5")
            g.op("ADD", "v0", "v0", "v1")
            g.st(0, "v0")
            g.endpass()
            g.pass_(3)
            g.st(1, "s2")
            g.st(1, "s5", hi=True)
            g.endpass()
            g.end()
        cases.append(Case(f"vxu_e_scan_c{cols}").inp(x, y, t).run(
            P.vec(0, R, cols, x, y, 0, 0, rs0=cols * 4, rsD=cols * 4, src2=t, rs2=8, imm0=0.25, prog=_prog(body))).out(y, t))

    # 5. selectors (row/cols/batch/imm/const), IOTA, pass modes 1/2/3 with odd cols, LD hi, aa%3 streams
    for cols in (1, 2, 3, 63, 65, 513):
        R, B = 3, 2
        x = arr(erng.standard_normal((B, R, cols)).astype(np.float32))
        y = arr(np.zeros((B, R, cols), np.float32))
        nb = max((cols + 31) // 32, cols // 2 + 1)  # PASS 2 range and the hi (cols/2) store
        z = arr(np.zeros((B, R, nb + 1), np.float32))

        def body(g):
            g.pass_(1)
            g.ld("v0", 3)                 # stream 3 % 3 = 0
            g.ld("v1", 0, hi=True)
            g.op("SUB", "v2", "v1", "v0")
            g.op("IOTA", "v3")
            g.op("FMA", "v2", "v3", "row", "v2")
            g.st(0, "v2")
            g.op("MUL", "v2", "v2", "batch")
            g.op("ADD", "v2", "v2", "imm3")
            g.st(0, "v2", hi=True)
            g.endpass()
            g.pass_(2)
            g.op("IOTA", "v4")
            g.op("FMA", "v4", "v4", "cols", "imm1")
            g.op("ADD", "v4", "v4", 0.125)
            g.st(1, "v4")
            g.endpass()
            g.pass_(3)
            g.op("MUL", "v5", "imm2", "cols")
            g.st(1, "v5", hi=True)
            g.endpass()
            g.end()
        cases.append(Case(f"vxu_e_passes_c{cols}").inp(x, y, z).run(
            P.vec(0, R, cols, x, y, 0, 0, rs0=cols * 4, rsD=cols * 4, src2=z, rs2=(nb + 1) * 4,
                  imm0=1.0, imm1=-2.5, imm2=3.0, imm3=7.0, batch=B, bs0=R * cols * 4, bsD=R * cols * 4,
                  bs2=R * (nb + 1) * 4, prog=_prog(body))).out(y, z))

    # 6. scalar code outside passes (uniform chains), SET from a vreg lane, unwritten vregs read as 0,
    #    cross-chunk reuse, unknown opcode -> 0, empty-chunk reductions outside passes
    for cols in (5, 300, 700):
        R = 5
        x = arr(erng.standard_normal((R, cols)).astype(np.float32))
        y = arr(np.zeros((R, cols), np.float32))
        t = arr(np.zeros((R, 4), np.float32))

        def body(g):
            g.op("RSUM", "s6", "v9")           # before any pass: valid = 0, empty tree
            g.op("SET", "s7", -0.0)
            g.op("RMUL", "s7", "v9")           # empty product: s7 = -0 * 1
            g.pass_(0)
            g.ld("v0", 0)
            g.op("ADD", "v5", "v5", "v0")      # v5 unwritten in chunk 0 -> 0; later chunks reuse
            g.op("RSUM", "s0", "v0")
            g.st(0, "v5")
            g.endpass()
            g.op("MOV", "v1", "s0")
            g.op("SET", "s1", "v0")            # lane 0 of the last chunk
            g.op("FMA", "v2", "v1", "imm0", "s1")
            g.emit(0x39, "v6", "v1", "v2", "v1")   # unknown opcode -> 0
            g.op("ADD", "v2", "v2", "v6")
            r = g.rsqrt("v2")
            g.op("RMAX", "s6", "v9")           # after the pass: stale valid
            g.pass_(3)
            g.st(1, r)
            g.st(1, "s1", hi=True)
            g.endpass()
            g.op("SET", "s2", "s6")
            g.pass_(3)
            g.op("ADD", "v7", "s2", "s7")
            g.st(1, "v7")
            g.endpass()
            g.end()
        cases.append(Case(f"vxu_e_scalar_c{cols}").inp(x, y, t).run(
            P.vec(0, R, cols, x, y, 0, 0, rs0=cols * 4, rsD=cols * 4, src2=t, rs2=16, imm0=0.75,
                  prog=_prog(body))).out(y, t))

    # 7. dtype extremes: loads (U8, I64, F16 specials, broadcast bf16/i8) and stores (BF16/F16 NaN payloads,
    #    rounding boundaries, saturating ints), column stride 0 outputs, negative row stride
    n = 1000
    u8 = arr(erng.integers(0, 256, n).astype(np.uint8))
    y = arr(np.zeros(n, np.float32))
    cases.append(Case("vxu_e_load_u8").inp(u8, y).run(P.vec(P.NPU_V_COPY, 1, n, u8, y, P.NPU_DT_U8, 0)).out(y))
    i64 = arr(np.concatenate([erng.integers(-2**62, 2**62, n // 2), erng.integers(-2**30, 2**30, n // 4),
                              np.array([2**24 + 1, 2**24 + 3, -(2**24 + 1), 2**63 - 1, -2**63, 0, 1, -1] * 32)[:n - n // 2 - n // 4]
                              ]).astype(np.int64))
    y = arr(np.zeros(n, np.float32))
    cases.append(Case("vxu_e_load_i64").inp(i64, y).run(P.vec(P.NPU_V_COPY, 1, n, i64, y, P.NPU_DT_I64, 0)).out(y))
    h = arr(np.concatenate([np.arange(0, 65536, 97, dtype=np.uint32), [0x7c00, 0xfc00, 0x7e01, 0xfd23, 0x0001, 0x83ff]])
            .astype(np.uint16))
    y = arr(np.zeros(len(h), np.float32))
    cases.append(Case("vxu_e_load_f16").inp(h, y).run(P.vec(P.NPU_V_COPY, 1, len(h), h, y, P.NPU_DT_F16, 0)).out(y))
    i32 = arr(np.concatenate([erng.integers(-2**31, 2**31, 900), [2**31 - 1, -2**31, 16777217, -16777219, 0] * 20])
              .astype(np.int32))
    y = arr(np.zeros(len(i32), np.float32))
    cases.append(Case("vxu_e_load_i32").inp(i32, y).run(
        P.vec(P.NPU_V_COPY, 1, len(i32), i32, y, P.NPU_DT_I32, 0)).out(y))
    xs = arr(np.concatenate([_mix(erng, (700,), 0.5, (-30, 70)), _f32(np.array(_SPECIAL, np.uint32)),
                             np.linspace(-300, 300, 230).astype(np.float32)]).astype(np.float32))
    for dto, npdt in [(P.NPU_DT_BF16, np.uint16), (P.NPU_DT_F16, np.uint16), (P.NPU_DT_I8, np.int8),
                      (P.NPU_DT_U8, np.uint8), (P.NPU_DT_I32, np.int32), (P.NPU_DT_I64, np.int64)]:
        y = arr(np.zeros(len(xs), npdt))
        cases.append(Case(f"vxu_e_store_dt{dto}").inp(xs, y).run(
            P.vec(P.NPU_V_COPY, 1, len(xs), xs, y, 0, dto)).out(y))
    # broadcast loads of bf16 / i8 per-row scalars, column-stride-0 stores, negative row stride
    R, C = 6, 300
    x = arr(erng.standard_normal((R, C)).astype(np.float32))
    sb = arr((erng.standard_normal(R).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16))
    si = arr(erng.integers(-128, 128, R).astype(np.int8))
    y = arr(np.zeros((R, C), np.float32))
    y2 = arr(np.zeros((R, C), np.float32))
    sb2 = arr((erng.standard_normal(R).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16))
    lastf = arr(np.zeros(R, np.float32))
    lastb = arr(np.zeros(R, np.uint16))

    def body(g):
        g.pass_(0)
        g.ld("v0", 0)
        g.ld("v1", 1)
        g.ld("v2", 2)
        g.op("FMA", "v3", "v0", "v1", "v2")
        g.st(0, "v3")
        g.endpass()
        g.end()

    def body2(g):
        g.pass_(0)
        g.ld("v0", 0)
        g.ld("v1", 1)
        g.op("MUL", "v3", "v0", "v1")
        g.st(0, "v3")
        g.st(1, "v3")
        g.endpass()
        g.end()
    cases.append(Case("vxu_e_bcast_cs0_negrs").inp(x, sb, si, sb2, y, y2, lastf, lastb).run(
        P.vec(0, R, C, x[R - 1], y[R - 1], 0, 0, rs0=-C * 4, rsD=-C * 4, src1=sb, dt1=P.NPU_DT_BF16, rs1=2, cs1=0,
              src2=sb2, dt2=P.NPU_DT_BF16, rs2=2, cs2=0, prog=_prog(body)),
        P.vec(0, R, C, x, lastf, 0, 0, rs0=C * 4, rsD=4, src1=si, dt1=P.NPU_DT_I8, rs1=1, cs1=0,
              csD=0, prog=_prog(body)),
        P.vec(0, R, C, x, y2, 0, 0, rs0=C * 4, rsD=C * 4, src1=sb, dt1=P.NPU_DT_BF16, rs1=2, cs1=0,
              src2=lastb, dt2=P.NPU_DT_BF16, rs2=2, cs2=0, prog=_prog(body2))).out(y, y2, lastf, lastb))
    # long softmax / rmsnorm rows (many chunks) and a batched layernorm with bf16 io
    R, C = 3, 2050
    x = arr((erng.standard_normal((R, C)) * 4).astype(np.float32))
    y = arr(np.zeros((R, C), np.float32))
    cases.append(Case("vxu_e_softmax_long").inp(x, y).run(
        P.vec(P.NPU_V_SOFTMAX, R, C, x, y, 0, 0, rs0=C * 4, rsD=C * 4, imm0=0.5, imm2=1000)).out(y))
    xb = arr((erng.standard_normal((2, 3, 896)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16))
    w = arr(erng.standard_normal(896).astype(np.float32))
    bb = arr(erng.standard_normal(896).astype(np.float32))
    yb = arr(np.zeros((2, 3, 896), np.uint16))
    cases.append(Case("vxu_e_layernorm_bf16_batched").inp(xb, w, bb, yb).run(
        P.vec(P.NPU_V_LAYERNORM, 3, 896, xb, yb, P.NPU_DT_BF16, P.NPU_DT_BF16, rs0=896 * 2, rsD=896 * 2, src1=w,
              src2=bb, imm0=1e-5, imm3=1.0 / 896, batch=2, bs0=3 * 896 * 2, bsD=3 * 896 * 2)).out(yb))
    # uniform-op memo: scalar chains whose inputs change per chunk / repeat across chunks and rows
    R, C = 4, 2100
    x = arr(erng.standard_normal((R, C)).astype(np.float32))
    x[:, ::256] = np.float32(1.5)
    x[1, 512] = np.float32(-2.0)
    x[3, ::512] = _f32([0x7fc00077])[0]
    y = arr(np.zeros((R, C), np.float32))

    def body(g):
        g.op("SET", "s2", "row")
        g.pass_(0)
        g.ld("v0", 0)
        g.op("SET", "s1", "v0")
        g.op("MUL", "v1", "s1", "imm0")
        g.op("ADD", "v2", "v1", "s2")
        g.op("MOV", "v3", "imm1")
        g.op("FMA", "v3", "v3", "v2", "v3")
        g.op("FMA", "v4", "v0", "v2", "v3")
        g.op("RSUM", "s2", "v0")
        g.st(0, "v4")
        g.endpass()
        g.end()
    cases.append(Case("vxu_e_memo").inp(x, y).run(
        P.vec(0, R, C, x, y, 0, 0, rs0=C * 4, rsD=C * 4, imm0=0.5, imm1=3.0, prog=_prog(body))).out(y))
    # lnstats (scalar code after the passes) and many-row rmsnorm
    try:
        lnprog = P.desc.uprog(0x100)
    except Exception:
        lnprog = None
    if lnprog is not None:
        R, C = 5, 900
        x = arr(erng.standard_normal((R, C)).astype(np.float32))
        mu = arr(np.zeros(R, np.float32))
        rs = arr(np.zeros(R, np.float32))
        cases.append(Case("vxu_e_lnstats").inp(x, mu, rs).run(
            P.vec(0x100, R, C, x, mu, 0, 0, rs0=C * 4, rsD=4, src2=rs, rs2=4, imm0=1e-5, imm3=1.0 / C,
                  prog=lnprog)).out(mu, rs))
    R, C = 16, 1536
    xb = arr((erng.standard_normal((R, C)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16))
    w = arr(erng.standard_normal(C).astype(np.float32))
    yb = arr(np.zeros((R, C), np.uint16))
    cases.append(Case("vxu_e_rmsnorm_rows16").inp(xb, w, yb).run(
        P.vec(P.NPU_V_RMSNORM, R, C, xb, yb, P.NPU_DT_BF16, P.NPU_DT_BF16, rs0=C * 2, rsD=C * 2, src1=w,
              imm0=1e-6, imm1=0.0, imm3=1.0 / C)).out(yb))
    # all library programs not covered above, on special-heavy data
    for fn in ("AXPBY", "SOFTCAP", "POWS", "RELU", "RECIP", "GELU", "EXP", "LOG", "TANH", "SIN"):
        R, C = 2, 520
        x = arr(_mix(erng, (R, C), 0.15, (-8, 8)))
        if fn == "POWS":
            x = arr(np.abs(x))
        y = arr(np.zeros((R, C), np.float32))
        cases.append(Case(f"vxu_e_lib_{fn.lower()}").inp(x, y).run(
            P.vec(getattr(P, "NPU_V_" + fn), R, C, x, y, 0, 0, rs0=C * 4, rsD=C * 4, imm0=2.5, imm1=-1.0)).out(y))
    # LLM-engine programs 0x300.. (sw/npu_llm): generic bit-exact conformance on padded random streams.
    # Whatever a program computes for these operands, the RTL must produce the same bits.
    for code in range(0x300, 0x318):
        try:
            prog = P.desc.uprog(code)
        except Exception:
            continue
        R, C = 3, 512
        s0 = arr(erng.standard_normal((R, 2 * C)).astype(np.float32))
        s1 = arr((erng.standard_normal((R, 2 * C)) * 0.5).astype(np.float32))
        s2 = arr((erng.standard_normal((R, 2 * C)) * 0.5).astype(np.float32))
        d = arr(np.zeros((R, 2 * C), np.float32))
        cases.append(Case(f"vxu_llm_{code:03x}").inp(s0, s1, s2, d).run(
            P.vec(code, R, C, s0, d, 0, 0, rs0=2 * C * 4, rsD=2 * C * 4, src1=s1, rs1=2 * C * 4, src2=s2, rs2=2 * C * 4,
                  imm0=0.5, imm1=0.1, imm2=0.0, imm3=1.0 / C, prog=prog)).out(d, s2))
    return cases


def _with_uprogs(cases):
    """The VXU fetches its microprogram (NPU_UPROG_MAX uops) from memory: make
    the program image part of each case's input memory."""
    import ctypes
    for c in cases:
        have = {a for a, _ in c.inputs}
        for d in c.descs:
            if (d.s[0] & 0xFF) == P.NPU_OP_VEC:
                pa = d.s[30] | (d.s[31] << 32)
                if pa and pa not in have:
                    c.inputs.insert(0, (pa, ctypes.string_at(pa, P.NPU_UPROG_MAX * 8)))
                    have.add(pa)
    return cases


# ----------------------------------------------------------------- GEMM ----
def q4_pack(w):
    u = (w.astype(np.int16) & 15).astype(np.uint8)
    return (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)


def gemm_cases():
    cases = []
    for (M, N, K, bt, sarow, sbrow, dtC) in [
            (1, 64, 256, P.NPU_DT_I4, False, False, P.NPU_DT_F32),
            (3, 40, 128, P.NPU_DT_I4, False, False, P.NPU_DT_BF16),
            (7, 33, 96, P.NPU_DT_I8, False, False, P.NPU_DT_F32),
            (16, 64, 512, P.NPU_DT_I4, True, True, P.NPU_DT_F16),
            (5, 100, 1056, P.NPU_DT_I4, False, False, P.NPU_DT_F32),
            (2, 17, 4096, P.NPU_DT_I8, True, False, P.NPU_DT_F32)]:
        a = arr(rng.integers(-127, 128, (M, K), dtype=np.int8))
        w = rng.integers(-8, 8, (N, K), dtype=np.int8) if bt == P.NPU_DT_I4 else rng.integers(-127, 128, (N, K), dtype=np.int8)
        B = arr(q4_pack(w) if bt == P.NPU_DT_I4 else w)
        nb = K // 32
        sa = arr((rng.random((M, 1 if sarow else nb)) * 0.1 + 1e-3).astype(np.float16))
        sb = arr((rng.random((N, 1 if sbrow else nb)) * 0.05 + 1e-3).astype(np.float16))
        npdt = {P.NPU_DT_F32: np.float32, P.NPU_DT_BF16: np.uint16, P.NPU_DT_F16: np.float16}[dtC]
        C = arr(np.zeros((M, N), npdt))
        fl = (P.NPU_GF_SA_ROW if sarow else 0) | (P.NPU_GF_SB_ROW if sbrow else 0)
        c = Case(f"gemm_{M}x{N}x{K}_b{bt}_c{dtC}{'_sarow' if sarow else ''}{'_sbrow' if sbrow else ''}").inp(a, B, sa, sb, C)
        c.run(P.gemm(M, N, K, a, B, C, P.NPU_DT_I8, bt, dtC, K, B.shape[1], N * C.itemsize, SA=sa, SB=sb,
                     dtS=P.NPU_DT_F16, ldsa=sa.shape[1] * 2, ldsb=sb.shape[1] * 2, flags=fl)).out(C)
        cases.append(c)
    # no scales, bias, alpha, beta accumulate, padded ldc
    M, N, K = 4, 50, 64
    a = arr(rng.integers(-127, 128, (M, K), dtype=np.int8))
    B = arr(rng.integers(-127, 128, (N, K), dtype=np.int8))
    bias = arr(rng.standard_normal(N).astype(np.float32))
    C = arr(rng.standard_normal((M, N + 3)).astype(np.float32))
    cases.append(Case("gemm_bias_alpha_beta").inp(a, B, bias, C).run(
        P.gemm(M, N, K, a, B, C, P.NPU_DT_I8, P.NPU_DT_I8, P.NPU_DT_F32, K, K, (N + 3) * 4, bias=bias, alpha=0.25, beta=-1.5,
               flags=P.NPU_GF_ACCUM)).out(C))
    # KN layout, batched with GQA mapping
    batch, bdiv, M, N, K = 4, 2, 3, 40, 64
    a = arr(rng.integers(-127, 128, (batch, M, K), dtype=np.int8))
    b = arr(rng.integers(-127, 128, (batch // bdiv, K, N), dtype=np.int8))
    C = arr(np.zeros((batch, M, N), np.float32))
    cases.append(Case("gemm_kn_batched_gqa").inp(a, b, C).run(
        P.gemm(M, N, K, a, b, C, P.NPU_DT_I8, P.NPU_DT_I8, P.NPU_DT_F32, K, N, N * 4, flags=P.NPU_GF_B_KN,
               batch=batch, bsA=M * K, bsB=K * N, bsC=M * N * 4, bdiv=bdiv)).out(C))
    # KN layout with int4 B (an int4 V cache): odd N, several n-groups, padded row stride, batched GQA, K across
    # two int4 chunks (> 1024), row scales
    for (batch, bdiv, M, N, K, pad, scaled) in [(2, 2, 1, 40, 100, 0, False), (4, 2, 3, 101, 70, 8, True),
                                                 (1, 1, 2, 33, 1100, 0, False)]:
        a = arr(rng.integers(-127, 128, (batch, M, K), dtype=np.int8))
        nb = batch // bdiv
        w = rng.integers(-8, 8, (nb * K, N + (N & 1)), dtype=np.int8)
        rowb = (N + 1) // 2 + pad
        packed = np.zeros((nb, K, rowb), np.uint8)
        packed[:, :, :(N + 1) // 2] = q4_pack(w).reshape(nb, K, -1)
        b = arr(packed)
        C = arr(np.zeros((batch, M, N), np.float32))
        kw = dict(flags=P.NPU_GF_B_KN, batch=batch, bsA=M * K, bsB=K * rowb, bsC=M * N * 4, bdiv=bdiv)
        if scaled:
            sa = arr((rng.random((batch, M, 1)) * 0.1 + 1e-3).astype(np.float16))
            sb = arr((rng.random((nb, N, 1)) * 0.05 + 1e-3).astype(np.float16))
            kw.update(SA=sa, SB=sb, dtS=P.NPU_DT_F16, ldsa=2, ldsb=2, bsSA=M * 2, bsSB=N * 2,
                      flags=P.NPU_GF_B_KN | P.NPU_GF_SA_ROW | P.NPU_GF_SB_ROW)
            c = Case(f"gemm_kn_i4_{batch}x{M}x{N}x{K}_scaled").inp(a, b, sa, sb, C)
        else:
            c = Case(f"gemm_kn_i4_{batch}x{M}x{N}x{K}").inp(a, b, C)
        cases.append(c.run(P.gemm(M, N, K, a, b, C, P.NPU_DT_I8, P.NPU_DT_I4, P.NPU_DT_F32, K, rowb, N * 4, **kw)).out(C))
    # per-batch alpha / beta from a strided vector (Gated-DeltaNet decay folded into the state GEMMs):
    # u = d_h * (S_h^T k) and S_h = d_h * S_h + k delta^T, 16-byte stride as in npu-llm's gate rows
    H, Dk, Dv = 4, 64, 40
    S = arr(rng.standard_normal((H, Dk, Dv)).astype(np.float32))
    kq = arr(rng.standard_normal((H, 2, Dk)).astype(np.float32))
    sc = arr(np.zeros((H, 4), np.float32)); sc[:, 0] = rng.random(H).astype(np.float32) * 0.9 + 0.05
    up = arr(np.zeros((H, 2, Dv), np.float32))
    cases.append(Case("gemm_alpha_vec_fp32_kn").inp(S, kq, sc, up).run(
        P.gemm(2, Dv, Dk, kq, S, up, P.NPU_DT_F32, P.NPU_DT_F32, P.NPU_DT_F32, Dk * 4, Dv * 4, Dv * 4,
               flags=P.NPU_GF_B_KN | P.NPU_GF_ALPHA_VEC, batch=H, bsA=2 * Dk * 4, bsB=Dk * Dv * 4, bsC=2 * Dv * 4,
               bias=sc, sstride=16)).out(up))
    S2 = arr(rng.standard_normal((H, Dk, Dv)).astype(np.float32))
    kv = arr(rng.standard_normal((H, Dk)).astype(np.float32))
    dl = arr(rng.standard_normal((H, Dv)).astype(np.float32))
    cases.append(Case("gemm_beta_vec_rank1_accum").inp(S2, kv, dl, sc).run(
        P.gemm(Dk, Dv, 1, kv, dl, S2, P.NPU_DT_F32, P.NPU_DT_F32, P.NPU_DT_F32, 4, Dv * 4, Dv * 4,
               flags=P.NPU_GF_B_KN | P.NPU_GF_ACCUM | P.NPU_GF_BETA_VEC, batch=H, bsA=Dk * 4, bsB=Dv * 4,
               bsC=Dk * Dv * 4, bias=sc, sstride=16)).out(S2))
    # the epilogue's old-C ring: a decode-shaped rank-1 update (a DeltaNet layer's heads, Dk = Dv = 128: many
    # resident blocks per head, old C read during compute), accumulates whose rows end in a partial block (f32 and
    # bf16 C), and bias + accumulate (old C read from the epilogue start only)
    H3 = 2
    S3 = arr(rng.standard_normal((H3, 128, 128)).astype(np.float32))
    k3 = arr(rng.standard_normal((H3, 128)).astype(np.float32))
    d3 = arr(rng.standard_normal((H3, 128)).astype(np.float32))
    sc3 = arr(np.zeros((H3, 4), np.float32)); sc3[:, 0] = rng.random(H3).astype(np.float32) * 0.9 + 0.05
    cases.append(Case("gemm_rank1_decode_128").inp(S3, k3, d3, sc3).run(
        P.gemm(128, 128, 1, k3, d3, S3, P.NPU_DT_F32, P.NPU_DT_F32, P.NPU_DT_F32, 4, 128 * 4, 128 * 4,
               flags=P.NPU_GF_B_KN | P.NPU_GF_ACCUM | P.NPU_GF_BETA_VEC, batch=H3, bsA=128 * 4, bsB=128 * 4,
               bsC=128 * 128 * 4, bias=sc3, sstride=16)).out(S3))
    for dtC in (P.NPU_DT_F32, P.NPU_DT_BF16):
        M, N, K = 13, 70, 33
        a = arr(rng.integers(-127, 128, (M, K), dtype=np.int8))
        B = arr(rng.integers(-127, 128, (N, K), dtype=np.int8))
        c0 = rng.standard_normal((M, N)).astype(np.float32)
        C = arr(c0 if dtC == P.NPU_DT_F32 else (c0.view(np.uint32) >> 16).astype(np.uint16))
        cases.append(Case(f"gemm_accum_13x70x33_c{dtC}").inp(a, B, C).run(
            P.gemm(M, N, K, a, B, C, P.NPU_DT_I8, P.NPU_DT_I8, dtC, K, K, N * C.itemsize, beta=0.5,
                   flags=P.NPU_GF_ACCUM)).out(C))
    M, N, K = 11, 50, 64
    a = arr(rng.integers(-127, 128, (M, K), dtype=np.int8))
    B = arr(rng.integers(-127, 128, (N, K), dtype=np.int8))
    bias = arr(rng.standard_normal(N).astype(np.float32))
    C = arr(rng.standard_normal((M, N)).astype(np.float32))
    cases.append(Case("gemm_bias_accum_11x50x64").inp(a, B, bias, C).run(
        P.gemm(M, N, K, a, B, C, P.NPU_DT_I8, P.NPU_DT_I8, P.NPU_DT_F32, K, K, N * 4, bias=bias, beta=1.0,
               flags=P.NPU_GF_ACCUM)).out(C))
    M, N, K = 3, 72, 128
    a = arr(rng.integers(-127, 128, (2, M, K), dtype=np.int8))
    B = arr(rng.integers(-127, 128, (N, K), dtype=np.int8))
    C = arr(rng.standard_normal((2, M, N)).astype(np.float32))
    ab = arr(np.float32([0.5, -2.0]))
    cases.append(Case("gemm_ab_vec_int").inp(a, B, C, ab).run(
        P.gemm(M, N, K, a, B, C, P.NPU_DT_I8, P.NPU_DT_I8, P.NPU_DT_F32, K, K, N * 4,
               flags=P.NPU_GF_ACCUM | P.NPU_GF_ALPHA_VEC | P.NPU_GF_BETA_VEC, batch=2, bsA=M * K, bsC=M * N * 4,
               bias=ab, bdiv=2)).out(C))
    # FP modes
    for dtA, mk, eb in [(P.NPU_DT_BF16, lambda s: (rng.standard_normal(s).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16), 2),
                        (P.NPU_DT_F32, lambda s: rng.standard_normal(s).astype(np.float32), 4),
                        (P.NPU_DT_F16, lambda s: rng.standard_normal(s).astype(np.float16), 2)]:
        M, N, K = 5, 19, 70
        a = arr(mk((M, K)))
        b = arr(mk((N, K)))
        C = arr(np.zeros((M, N), np.float32))
        cases.append(Case(f"gemm_fp{dtA}").inp(a, b, C).run(
            P.gemm(M, N, K, a, b, C, dtA, dtA, P.NPU_DT_F32, K * eb, K * eb, N * 4)).out(C))
    a = arr((rng.standard_normal((2, 3, 64)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16))
    b = arr((rng.standard_normal((2, 64, 33)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16))
    C = arr(np.zeros((2, 3, 33), np.uint16))
    cases.append(Case("gemm_fp_bf16_kn_batched").inp(a, b, C).run(
        P.gemm(3, 33, 64, a, b, C, P.NPU_DT_BF16, P.NPU_DT_BF16, P.NPU_DT_BF16, 128, 66, 66, flags=P.NPU_GF_B_KN,
               batch=2, bsA=3 * 128, bsB=64 * 66, bsC=3 * 66)).out(C))
    return cases


def state_cases():
    """DeltaNet state updates S = beta S + k d^T, decode-shaped (Dk = Dv = 128, a few heads), for epilogue timing:
    rank 1 (one token) and rank 4 (a k = 3 verify chunk), fp32 and fp16 state."""
    cases = []
    D = 128
    for H, dtC, T in ((2, P.NPU_DT_F32, 1), (2, P.NPU_DT_F16, 1), (2, P.NPU_DT_F16, 4), (8, P.NPU_DT_F16, 4)):
        s0 = rng.standard_normal((H, D, D)).astype(np.float32)
        es = 4 if dtC == P.NPU_DT_F32 else 2
        S = arr(s0 if dtC == P.NPU_DT_F32 else s0.astype(np.float16).view(np.uint16))
        k = arr(rng.standard_normal((H, D, T)).astype(np.float32))
        d = arr(rng.standard_normal((H, T, D)).astype(np.float32))
        sc = arr(np.zeros((H, 4), np.float32)); sc[:, 0] = rng.random(H).astype(np.float32) * 0.9 + 0.05
        cases.append(Case(f"state_upd_r{T}_c{dtC}" + (f"_h{H}" if H != 2 else "")).inp(S, k, d, sc).run(
            P.gemm(D, D, T, k, d, S, P.NPU_DT_F32, P.NPU_DT_F32, dtC, T * 4, D * 4, D * es,
                   flags=P.NPU_GF_B_KN | P.NPU_GF_ACCUM | P.NPU_GF_BETA_VEC, batch=H, bsA=D * T * 4, bsB=T * D * 4,
                   bsC=D * D * es, bias=sc, sstride=16)).out(S))
    # batches accumulating into one C (bsC = 0): the next batch's old C is this batch's result, so the epilogue must
    # not read it ahead (cross-batch prefetch guard); M not a power of two, partial blocks
    M, N, K, NB = 40, 70, 3, 4
    a = arr(rng.standard_normal((NB, M, K)).astype(np.float32))
    b = arr(rng.standard_normal((NB, K, N)).astype(np.float32))
    c = arr(rng.standard_normal((M, N)).astype(np.float32))
    cases.append(Case("accum_shared_c_b4").inp(a, b, c).run(
        P.gemm(M, N, K, a, b, c, P.NPU_DT_F32, P.NPU_DT_F32, P.NPU_DT_F32, K * 4, N * 4, N * 4,
               flags=P.NPU_GF_B_KN | P.NPU_GF_ACCUM, batch=NB, bsA=M * K * 4, bsB=K * N * 4, bsC=0, beta=1.0)).out(c))
    # batched accumulate with disjoint C (each batch's C padded to 64 rows: bsC >= ldc x 2^ceil(log2 M), so the
    # cross-batch prefetch is allowed) and no scale vector
    c2 = arr(rng.standard_normal((NB, 64, N)).astype(np.float32))
    cases.append(Case("accum_batched_c_b4").inp(a, b, c2).run(
        P.gemm(M, N, K, a, b, c2, P.NPU_DT_F32, P.NPU_DT_F32, P.NPU_DT_F32, K * 4, N * 4, N * 4,
               flags=P.NPU_GF_B_KN | P.NPU_GF_ACCUM, batch=NB, bsA=M * K * 4, bsB=K * N * 4, bsC=64 * N * 4,
               beta=0.5)).out(c2))
    return cases


def chunk_cases():
    """The GEMMs of npu-llm's batched deferred DeltaNet verify (sw/npu_llm emit_dn_defer, fixup_graph) at their real
    shapes, head_dim 128, chunk TD = 4 rows, batched over 64 (sequence, head) pairs: per-batch cost of small FP32
    GEMMs (performance model).  ch_upd_akm: the state update with A stored K x M (NPU_GF_A_KM)."""
    cases = []
    D, TD, NB, pk = 128, 4, 64, 2 * 128 + 8
    F32, F16 = P.NPU_DT_F32, P.NPU_DT_F16
    f = lambda *sh: arr(rng.standard_normal(sh).astype(np.float32))
    for M, nm in ((TD, "ch_qk"), (2 * TD, "ch_qk2")):  # (k beta) k^T, [k beta ; q] k^T
        a, b, c = f(NB, M, D), f(NB, TD, pk), arr(np.zeros((NB, M, TD), np.float32))
        cases.append(Case(nm).inp(a, b, c).run(P.gemm(M, TD, D, a, b, c, F32, F32, F32, D * 4, pk * 4, TD * 4, batch=NB,
                                                      bsA=M * D * 4, bsB=TD * pk * 4, bsC=M * TD * 4)).out(c))
    a = f(NB, TD, TD + 1)  # inverse blocks: row stride TD, block stride TD (TD + 1)
    b, c = f(NB, TD, D), arr(np.zeros((NB, TD, D), np.float32))
    cases.append(Case("ch_u").inp(a, b, c).run(P.gemm(TD, D, TD, a, b, c, F32, F32, F32, TD * 4, D * 4, D * 4,
                                                      flags=P.NPU_GF_B_KN, batch=NB, bsA=TD * (TD + 1) * 4,
                                                      bsB=TD * D * 4, bsC=TD * D * 4)).out(c))
    a = f(NB, 2 * TD, D)  # [W ; q exp(cum)] S, the state fp16
    s16 = arr(rng.standard_normal((NB, D, D)).astype(np.float16).view(np.uint16))
    c = arr(np.zeros((NB, 2 * TD, D), np.float32))
    cases.append(Case("ch_x").inp(a, s16, c).run(P.gemm(2 * TD, D, D, a, s16, c, F32, F16, F32, D * 4, D * 2, D * 4,
                                                        flags=P.NPU_GF_B_KN, batch=NB, bsA=2 * TD * D * 4,
                                                        bsB=D * D * 2, bsC=2 * TD * D * 4)).out(c))
    eye = arr(np.eye(D, dtype=np.float32))  # the fix-up's transpose of k * d through the identity
    b, c = f(NB, TD, D), arr(np.zeros((NB, D, TD), np.float32))
    cases.append(Case("ch_tr").inp(eye, b, c).run(P.gemm(D, TD, D, eye, b, c, F32, F32, F32, D * 4, D * 4, TD * 4,
                                                         batch=NB, bsA=0, bsB=TD * D * 4, bsC=D * TD * 4)).out(c))
    for akm, nm in ((False, "ch_upd"), (True, "ch_upd_akm")):  # S = e S + (k d)^T V', S fp16, e per batch
        kd = f(NB, D, TD) if not akm else f(NB, TD, D)
        v = f(NB, TD, D)
        S = arr(rng.standard_normal((NB, D, D)).astype(np.float16).view(np.uint16))
        e = arr(np.zeros((NB,), np.float32)); e[:] = rng.random(NB).astype(np.float32) * 0.9 + 0.05
        fl = P.NPU_GF_B_KN | P.NPU_GF_ACCUM | P.NPU_GF_BETA_VEC | (P.NPU_GF_A_KM if akm else 0)
        cases.append(Case(nm).inp(kd, v, S, e).run(
            P.gemm(D, D, TD, kd, v, S, F32, F32, F16, (D if akm else TD) * 4, D * 4, D * 2, flags=fl, batch=NB,
                   bsA=D * TD * 4, bsB=TD * D * 4, bsC=D * D * 2, bias=e, sstride=4)).out(S))
    a, b, c = f(4 * NB, 1, 1), f(4 * NB, 1, 1), arr(np.zeros((4 * NB, 1, 1), np.float32))  # the inverse's 1 x 1 level
    cases.append(Case("ch_tiny").inp(a, b, c).run(P.gemm(1, 1, 1, a, b, c, F32, F32, F32, 4, 4, 4, flags=P.NPU_GF_B_KN,
                                                         batch=4 * NB, bsA=4, bsB=4, bsC=4)).out(c))
    return cases


def chunk8_cases():
    """npu-llm's deferred DeltaNet verify at the headline shape (4 drafts: T = 5 rows padded to TD = 8), 64 pairs, in
    the two-GEMM chunk form: [k beta ; q] k^T (M = TD + T, N = T, K = 128), [M^-1 ; N] t (M = TD + T, K = T, N = 128),
    the state GEMM [k beta e ; q e] S (M = 2 TD, fp16 state) and the fix-up's update with A stored K x M (K = T)."""
    cases = []
    D, TD, T, NB, pk = 128, 8, 5, 64, 2 * 128 + 8
    F32, F16 = P.NPU_DT_F32, P.NPU_DT_F16
    f = lambda *sh: arr(rng.standard_normal(sh).astype(np.float32))
    a, b, c = f(NB, 2 * TD, D), f(NB, TD, pk), arr(np.zeros((NB, 2 * TD, TD), np.float32))
    cases.append(Case("c8_qk2").inp(a, b, c).run(P.gemm(TD + T, T, D, a, b, c, F32, F32, F32, D * 4, pk * 4, TD * 4,
                                                        batch=NB, bsA=2 * TD * D * 4, bsB=TD * pk * 4,
                                                        bsC=2 * TD * TD * 4)).out(c))
    # the same products with 4 pairs per batch entry (npu-llm dots_gemm: 4 m-tiles keep the FP32 FMA pipeline full)
    GP = 4
    a, b, c = f(NB // GP, GP * 2 * TD, D), f(NB // GP, GP * TD, pk), arr(np.zeros((NB // GP, GP * 2 * TD, GP * TD), np.float32))
    cases.append(Case("c8_qk2g").inp(a, b, c).run(P.gemm(GP * 2 * TD, GP * TD, D, a, b, c, F32, F32, F32, D * 4, pk * 4,
                                                         GP * TD * 4, batch=NB // GP, bsA=GP * 2 * TD * D * 4,
                                                         bsB=GP * TD * pk * 4, bsC=GP * 2 * TD * GP * TD * 4)).out(c))
    a, b, c = f(NB, 2 * TD, TD), f(NB, TD, D), arr(np.zeros((NB, 2 * TD, D), np.float32))
    cases.append(Case("c8_f").inp(a, b, c).run(P.gemm(TD + T, D, T, a, b, c, F32, F32, F32, TD * 4, D * 4, D * 4,
                                                      flags=P.NPU_GF_B_KN, batch=NB, bsA=2 * TD * TD * 4,
                                                      bsB=TD * D * 4, bsC=2 * TD * D * 4)).out(c))
    a = f(NB, 2 * TD, D)
    s16 = arr(rng.standard_normal((NB, D, D)).astype(np.float16).view(np.uint16))
    c = arr(np.zeros((NB, 2 * TD, D), np.float32))
    cases.append(Case("c8_x").inp(a, s16, c).run(P.gemm(2 * TD, D, D, a, s16, c, F32, F16, F32, D * 4, D * 2, D * 4,
                                                        flags=P.NPU_GF_B_KN, batch=NB, bsA=2 * TD * D * 4,
                                                        bsB=D * D * 2, bsC=2 * TD * D * 4)).out(c))
    kd, v = f(NB, TD, D), f(NB, TD, D)
    S = arr(rng.standard_normal((NB, D, D)).astype(np.float16).view(np.uint16))
    e = arr(np.zeros((NB,), np.float32)); e[:] = rng.random(NB).astype(np.float32) * 0.9 + 0.05
    fl = P.NPU_GF_B_KN | P.NPU_GF_ACCUM | P.NPU_GF_BETA_VEC | P.NPU_GF_A_KM
    cases.append(Case("c8_upd_akm").inp(kd, v, S, e).run(
        P.gemm(D, D, T, kd, v, S, F32, F32, F16, D * 4, D * 4, D * 2, flags=fl, batch=NB, bsA=TD * D * 4,
               bsB=TD * D * 4, bsC=D * D * 2, bias=e, sstride=4)).out(S))
    return cases


def chunk2_cases():
    """The chunk's dot products at k = 1 (TD = T = 2), one pair per batch entry and 4: on a 4-row tile a pair then fits
    one row tile, as a k = 3 / 4 pair does on the headline's 16-row tile."""
    cases = []
    D, TD, T, NB, pk, GP = 128, 2, 2, 64, 2 * 128 + 8, 4
    F32 = P.NPU_DT_F32
    f = lambda *sh: arr(rng.standard_normal(sh).astype(np.float32))
    a, b, c = f(NB, 2 * TD, D), f(NB, TD, pk), arr(np.zeros((NB, 2 * TD, TD), np.float32))
    cases.append(Case("c2_qk2").inp(a, b, c).run(P.gemm(TD + T, T, D, a, b, c, F32, F32, F32, D * 4, pk * 4, TD * 4, batch=NB,
                                                        bsA=2 * TD * D * 4, bsB=TD * pk * 4, bsC=2 * TD * TD * 4)).out(c))
    a, b, c = f(NB // GP, GP * 2 * TD, D), f(NB // GP, GP * TD, pk), arr(np.zeros((NB // GP, GP * 2 * TD, GP * TD), np.float32))
    cases.append(Case("c2_qk2g").inp(a, b, c).run(P.gemm(GP * 2 * TD, GP * TD, D, a, b, c, F32, F32, F32, D * 4, pk * 4,
                                                         GP * TD * 4, batch=NB // GP, bsA=GP * 2 * TD * D * 4,
                                                         bsB=GP * TD * pk * 4, bsC=GP * 2 * TD * GP * TD * 4)).out(c))
    return cases


def copy_cases():
    src = arr(rng.integers(0, 256, 8192, dtype=np.uint8))
    dst = arr(np.zeros(8192, np.uint8))
    idx = arr(np.array([5, 0, 3, 3, 7], np.int32))
    c1 = Case("copy2d").inp(src, dst).run(P.copy2d(5, 100, src[3:], dst[17:], 150, 130)).out(dst)
    dst2 = arr(np.zeros(8192, np.uint8))
    c2 = Case("gather").inp(src, idx, dst2).run(P.gather(5, 72, src[1:], idx, dst2[5:], P.NPU_DT_I32, 80, 72)).out(dst2)
    # back-to-back GATHERs whose row counts leave indices unused in the 64-byte index beat (16 x int32): each
    # must start from its own index array (an RTL bug reused the previous beat's leftovers and then hung)
    idx2 = arr(np.array([1, 9, 4, 0, 6], np.int32))
    dst3 = arr(np.zeros(8192, np.uint8))
    c3 = Case("gather_again").inp(src, idx2, dst3).run(P.gather(5, 64, src[0:], idx2, dst3[0:], P.NPU_DT_I32, 64, 64)).out(dst3)
    idx3 = arr(np.array([20, 3, 17, 8, 0, 11, 19, 2, 5, 14, 1, 9, 16, 7, 12, 4, 18, 6, 10, 13, 15], np.int32))
    dst4 = arr(np.zeros(8192, np.uint8))
    c4 = Case("gather_two_beats").inp(src, idx3, dst4).run(P.gather(21, 48, src[2:], idx3, dst4[0:], P.NPU_DT_I32, 96, 48)).out(dst4)
    idx4 = arr(np.array([3, 1, 2], np.int64))
    dst5 = arr(np.zeros(8192, np.uint8))
    c5 = Case("gather_i64").inp(src, idx4, dst5).run(P.gather(3, 64, src[0:], idx4, dst5[0:], P.NPU_DT_I64, 128, 64)).out(dst5)
    return [c1, c2, c3, c4, c5]


if __name__ == "__main__":
    which, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    gens = {"vxu": vxu_cases, "gemm": gemm_cases, "copy": copy_cases, "state": state_cases, "chunk": chunk_cases,
            "chunk8": chunk8_cases, "chunk2": chunk2_cases}
    for k in ([g for g in gens if g not in ("state", "chunk", "chunk8", "chunk2")] if which == "all" else [which]):
        cs = gens[k]()
        with open(os.path.join(outdir, f"{k}.tests"), "wb") as f:
            for c in cs:
                c.write(f)
        print(f"{k}: {len(cs)} cases -> {outdir}/{k}.tests")
