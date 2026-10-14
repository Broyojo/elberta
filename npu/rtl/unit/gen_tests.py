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
        return self

    def write(self, f):
        nb = self.name.encode()
        f.write(struct.pack("<II", 1, len(nb)) + nb)
        for a, b in self.inputs:
            f.write(struct.pack("<IQQ", 2, a, len(b)) + b)
        for d in self.descs:
            f.write(struct.pack("<I", 3) + d.bytes())
        for a in self.outputs:
            f.write(struct.pack("<IQQ", 4, a.ctypes.data, a.nbytes) + a.tobytes())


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


def copy_cases():
    src = arr(rng.integers(0, 256, 8192, dtype=np.uint8))
    dst = arr(np.zeros(8192, np.uint8))
    idx = arr(np.array([5, 0, 3, 3, 7], np.int32))
    c1 = Case("copy2d").inp(src, dst).run(P.copy2d(5, 100, src[3:], dst[17:], 150, 130)).out(dst)
    dst2 = arr(np.zeros(8192, np.uint8))
    c2 = Case("gather").inp(src, idx, dst2).run(P.gather(5, 72, src[1:], idx, dst2[5:], P.NPU_DT_I32, 80, 72)).out(dst2)
    return [c1, c2]


if __name__ == "__main__":
    which, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    gens = {"vxu": vxu_cases, "gemm": gemm_cases, "copy": copy_cases}
    for k in (gens if which == "all" else [which]):
        cs = gens[k]()
        with open(os.path.join(outdir, f"{k}.tests"), "wb") as f:
            for c in cs:
                c.write(f)
        print(f"{k}: {len(cs)} cases -> {outdir}/{k}.tests")
