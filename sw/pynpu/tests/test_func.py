"""Functional-model tests against independent numpy references."""
import numpy as np
import pytest
import torch

import pynpu as P

rng = np.random.default_rng(0)
sim = P.Sim()


def q4_pack(w):  # w int8 in [-8,7], shape [N,K] -> bytes [N,K/2]
    u = (w.astype(np.int16) & 15).astype(np.uint8)
    return (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)


def ref_block_gemm(a, b, sa, sb):
    """Sequential-over-blocks fp32 accumulation exactly as specified."""
    M, K = a.shape
    N = b.shape[0]
    nb = K // 32
    acc = np.zeros((M, N), np.float32)
    for k in range(nb):
        dot = a[:, k * 32:(k + 1) * 32].astype(np.int32) @ b[:, k * 32:(k + 1) * 32].astype(np.int32).T
        s = (sa[:, k:k + 1].astype(np.float32) * sb[None, :, k].astype(np.float32)).astype(np.float32)
        # fused multiply-add: exact product in float64, single rounding to fp32
        # (the product needs <= 43 bits; the sum is exact in binary64 for these magnitudes)
        acc = (dot.astype(np.float64) * s.astype(np.float64) + acc.astype(np.float64)).astype(np.float32)
    return acc


@pytest.mark.parametrize("M,N,K,bt", [(1, 64, 256, P.NPU_DT_I4), (7, 33, 128, P.NPU_DT_I4), (16, 48, 96, P.NPU_DT_I8)])
def test_gemm_int_blockscaled_bitexact(M, N, K, bt):
    a = rng.integers(-127, 128, (M, K), dtype=np.int8)
    w = rng.integers(-8, 8, (N, K), dtype=np.int8) if bt == P.NPU_DT_I4 else rng.integers(-127, 128, (N, K), dtype=np.int8)
    sa = (rng.random((M, K // 32)) * 0.1 + 1e-3).astype(np.float16)
    sb = (rng.random((N, K // 32)) * 0.05 + 1e-3).astype(np.float16)
    B = q4_pack(w) if bt == P.NPU_DT_I4 else w
    C = np.zeros((M, N), np.float32)
    sim.run(P.gemm(M, N, K, a, B, C, P.NPU_DT_I8, bt, P.NPU_DT_F32, K, B.shape[1], N * 4,
                   SA=sa, SB=sb, dtS=P.NPU_DT_F16, ldsa=sa.shape[1] * 2, ldsb=sb.shape[1] * 2))
    ref = ref_block_gemm(a, w, sa, sb)
    assert np.array_equal(C.view(np.uint32), ref.view(np.uint32))


def test_gemm_kn_batched_gqa_bias_beta():
    batch, bdiv, M, N, K = 4, 2, 3, 40, 64
    a = rng.integers(-127, 128, (batch, M, K), dtype=np.int8)
    b = rng.integers(-127, 128, (batch // bdiv, K, N), dtype=np.int8)  # KN layout
    bias = rng.standard_normal(N).astype(np.float32)
    C = rng.standard_normal((batch, M, N)).astype(np.float32)
    C0 = C.copy()
    sim.run(P.gemm(M, N, K, a, b, C, P.NPU_DT_I8, P.NPU_DT_I8, P.NPU_DT_F32, K, N, N * 4,
                   flags=P.NPU_GF_B_KN | P.NPU_GF_ACCUM, batch=batch, bsA=M * K, bsB=K * N, bsC=M * N * 4,
                   bias=bias, alpha=0.5, beta=2.0, bdiv=bdiv))
    for i in range(batch):
        ref = 0.5 * (a[i].astype(np.int64) @ b[i // bdiv].astype(np.int64)).astype(np.float32) + 2.0 * C0[i] + bias
        np.testing.assert_allclose(C[i], ref, rtol=1e-6, atol=1e-3)


def test_gemm_bf16():
    M, N, K = 5, 17, 96
    a = torch.randn(M, K).bfloat16()
    b = torch.randn(N, K).bfloat16()
    c = torch.zeros(M, N, dtype=torch.bfloat16)
    sim.run(P.gemm(M, N, K, a, b, c, P.NPU_DT_BF16, P.NPU_DT_BF16, P.NPU_DT_BF16, K * 2, K * 2, N * 2))
    ref = (a.double() @ b.double().T)
    torch.testing.assert_close(c.double(), ref, rtol=1e-2, atol=1e-2)


def test_quant_q8_then_gemm_matches_dequant():
    M, K, N = 4, 128, 32
    x = torch.randn(M, K)
    q = torch.zeros(M, K, dtype=torch.int8)
    s = torch.zeros(M, K // 32, dtype=torch.float16)
    sim.run(P.vec(P.NPU_V_QUANT_Q8, M, K, x, q, P.NPU_DT_F32, P.NPU_DT_I8, rs0=K * 4, rsD=K,
                  src2=s, dt2=P.NPU_DT_F16, rs2=(K // 32) * 2))
    # numpy reference of the quantiser
    xb = x.numpy().reshape(M, K // 32, 32)
    sref = (np.abs(xb).max(-1) / np.float32(127)).astype(np.float16)
    inv = (np.float32(1) / sref.astype(np.float32))[..., None]
    qref = np.clip(np.rint(xb * inv), -127, 127).astype(np.int8).reshape(M, K)
    assert np.array_equal(s.numpy(), sref)
    # rcp is within 1 ulp of 1/s: allow rare off-by-one at rounding ties
    diff = np.abs(q.numpy().astype(int) - qref.astype(int))
    assert diff.max() <= 1 and (diff > 0).mean() < 0.01
    deq = (q.float().reshape(M, K // 32, 32) * s.float()[..., None]).reshape(M, K)
    assert (deq - x).abs().max() < 0.03


VEC_UNARY = [
    (P.NPU_V_EXP, torch.exp), (P.NPU_V_SILU, torch.nn.functional.silu), (P.NPU_V_SIGMOID, torch.sigmoid),
    (P.NPU_V_TANH, torch.tanh), (P.NPU_V_GELU, torch.nn.functional.gelu),
    (P.NPU_V_GELU_TANH, lambda t: torch.nn.functional.gelu(t, approximate="tanh")),
    (P.NPU_V_RELU, torch.relu), (P.NPU_V_ABS, torch.abs), (P.NPU_V_NEG, torch.neg),
    (P.NPU_V_SOFTPLUS, torch.nn.functional.softplus), (P.NPU_V_SIN, torch.sin), (P.NPU_V_COS, torch.cos),
    (P.NPU_V_ERF, torch.erf), (P.NPU_V_FLOOR, torch.floor), (P.NPU_V_LOG, None), (P.NPU_V_SQRT, None),
    (P.NPU_V_RSQRT, None), (P.NPU_V_RECIP, torch.reciprocal),
]


@pytest.mark.parametrize("fn,ref", VEC_UNARY)
def test_vec_unary(fn, ref):
    if ref is None:
        ref = {P.NPU_V_LOG: torch.log, P.NPU_V_SQRT: torch.sqrt, P.NPU_V_RSQRT: torch.rsqrt}[fn]
    x = torch.randn(3, 50) * 3
    if fn in (P.NPU_V_LOG, P.NPU_V_SQRT, P.NPU_V_RSQRT):
        x = x.abs() + 1e-3
    y = torch.zeros_like(x)
    sim.run(P.vec(fn, 3, 50, x, y, P.NPU_DT_F32, P.NPU_DT_F32, rs0=200, rsD=200))
    torch.testing.assert_close(y, ref(x), rtol=1e-5, atol=1e-5)


def test_vec_broadcast_add_bf16_out():
    x = torch.randn(4, 9)
    b = torch.randn(9)
    y = torch.zeros(4, 9, dtype=torch.bfloat16)
    sim.run(P.vec(P.NPU_V_ADD, 4, 9, x, y, P.NPU_DT_F32, P.NPU_DT_BF16, rs0=36, rsD=18, src1=b, rs1=0, imm0=1.0))
    torch.testing.assert_close(y, (x + b).bfloat16())


def test_softmax_causal():
    R, C = 6, 300
    x = torch.randn(R, C)
    y = torch.zeros(R, C)
    sim.run(P.vec(P.NPU_V_SOFTMAX, R, C, x, y, P.NPU_DT_F32, P.NPU_DT_F32, rs0=C * 4, rsD=C * 4,
                  imm0=0.5, imm2=4))
    t = 0.5 * x
    mask = torch.arange(C)[None, :] > torch.arange(R)[:, None] + 4
    ref = torch.softmax(t.masked_fill(mask, float("-inf")), -1)
    torch.testing.assert_close(y, ref)


def test_rmsnorm_layernorm_rope():
    R, C = 3, 64
    x = torch.randn(R, C)
    w = torch.randn(C)
    y = torch.zeros(R, C)
    sim.run(P.vec(P.NPU_V_RMSNORM, R, C, x, y, P.NPU_DT_F32, P.NPU_DT_F32, rs0=C * 4, rsD=C * 4, src1=w, imm0=1e-6, imm1=1.0,
                  imm3=1.0 / C))
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (w + 1.0)
    torch.testing.assert_close(y, ref)
    b = torch.randn(C)
    sim.run(P.vec(P.NPU_V_LAYERNORM, R, C, x, y, P.NPU_DT_F32, P.NPU_DT_F32, rs0=C * 4, rsD=C * 4, src1=w, src2=b, imm0=1e-5,
                  imm3=1.0 / C))
    torch.testing.assert_close(y, torch.nn.functional.layer_norm(x, (C,), w, b, 1e-5))
    # rope, half-split
    ang = torch.randn(R, C // 2)
    cos, sin = ang.cos().contiguous(), ang.sin().contiguous()
    sim.run(P.vec(P.NPU_V_ROPE, R, C, x, y, P.NPU_DT_F32, P.NPU_DT_F32, rs0=C * 4, rsD=C * 4,
                  src1=cos, rs1=C * 2, src2=sin, rs2=C * 2, imm2=0))
    x1, x2 = x[:, :C // 2], x[:, C // 2:]
    ref = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)
    torch.testing.assert_close(y, ref)


def test_reductions_argmax_rank1_rowdot_coldot():
    R, C = 5, 33
    x = torch.randn(R, C)
    out = torch.zeros(R)
    sim.run(P.vec(P.NPU_V_RMAX, R, C, x, out, P.NPU_DT_F32, P.NPU_DT_F32, rs0=C * 4, rsD=4))
    torch.testing.assert_close(out, x.max(-1).values)
    idx = torch.zeros(R, dtype=torch.int64)
    sim.run(P.vec(P.NPU_V_RARGMAX, R, C, x, idx, P.NPU_DT_F32, P.NPU_DT_I64, rs0=C * 4, rsD=8))
    assert torch.equal(idx, x.argmax(-1))
    u, v = torch.randn(R), torch.randn(C)
    y = torch.zeros(R, C)
    sim.run(P.vec(P.NPU_V_RANK1, R, C, x, y, P.NPU_DT_F32, P.NPU_DT_F32, rs0=C * 4, rsD=C * 4,
                  src1=u, rs1=4, cs1=0, src2=v, cs2=1, imm0=0.9))
    torch.testing.assert_close(y, 0.9 * x + u[:, None] * v[None, :])
    sim.run(P.vec(P.NPU_V_ROWDOT, R, C, x, out, P.NPU_DT_F32, P.NPU_DT_F32, rs0=C * 4, rsD=4, src1=v, cs1=1))
    torch.testing.assert_close(out, x @ v)


def test_gather_copy2d_pregs():
    table = torch.randn(10, 8)
    idx = torch.tensor([3, 0, 9], dtype=torch.int64)
    out = torch.zeros(3, 8)
    sim.run(P.gather(3, 32, table, idx, out, P.NPU_DT_I64, 32, 32))
    assert torch.equal(out, table[idx])
    dst = torch.zeros(4, 8)
    # COPY2D with destination address taken from P-register 5 (command-buffer replay)
    sim.setr(5, dst[1].data_ptr())
    d = P.copy2d(2, 32, table, 0, 32, 32).indirect(10, 5)
    sim.run(d)
    assert torch.equal(dst[1:3], table[0:2])


def test_waitr_cross_context_and_timeout():
    """Two NPU contexts in two threads: B bumps a counter with STORER, A's WAITR releases on it."""
    import threading
    import time
    flag = torch.zeros(8, dtype=torch.int64)
    out = torch.zeros(8)
    src = torch.arange(8, dtype=torch.float32)
    a, b = P.Sim(), P.Sim()
    a.setr(1, 3)
    th = threading.Thread(target=a.run, args=(P.waitr(1, flag, 16), P.copy2d(1, 32, src, out, 32, 32)))
    th.start()
    time.sleep(0.05)
    assert th.is_alive() and not out.any()  # still waiting (flag 0 < 3)
    b.run(P.setr(1, 2), P.storer(1, flag))
    time.sleep(0.02)
    assert th.is_alive()
    b.run(P.addr_reg(1, 1), P.storer(1, flag))  # flag = 3: released
    th.join(5)
    assert not th.is_alive() and torch.equal(out, src) and int(flag[0]) == 3
    # bounded wait on a word that never arrives: error bit, later descriptors still execute
    a.setr(2, 100)
    with pytest.raises(RuntimeError, match="0x8"):
        a.run(P.waitr(2, flag, 4, 4))
    assert a.perf(P.NPU_PERF_BYTES_RD) >= 4 * 8
