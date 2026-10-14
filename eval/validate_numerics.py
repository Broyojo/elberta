"""Validate eval/npu_numerics.py against the NPU functional model (npu/func via sw/pynpu).

  make -C npu/func && python eval/validate_numerics.py   [writes eval/reports/numerics_validation.json]
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sw", "pynpu"))
import pynpu as P  # noqa: E402

import npu_numerics as N  # noqa: E402

sim = P.Sim()
rng = np.random.default_rng(1234)
res = {}


def q4_pack(w):
    u = (w.astype(np.int16) & 15).astype(np.uint8)
    return np.ascontiguousarray(u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)


def sim_quant(x):
    """x float32 [M,K] -> (q int8, s fp16) from the VXU quant_q8 microprogram."""
    x = np.ascontiguousarray(x, np.float32)
    M, K = x.shape
    nb = (K + 31) // 32
    q = np.zeros((M, K), np.int8)
    s = np.zeros((M, nb), np.float16)
    sim.run(P.vec(P.NPU_V_QUANT_Q8, M, K, x, q, P.NPU_DT_F32, P.NPU_DT_I8, rs0=K * 4, rsD=K,
                  src2=s, dt2=P.NPU_DT_F16, rs2=nb * 2))
    return q, s


def sim_gemm(qa, sa, qw, sw, wbits):
    M, K = qa.shape
    Nn = qw.shape[0]
    B = q4_pack(qw) if wbits == 4 else np.ascontiguousarray(qw.astype(np.int8))
    C = np.zeros((M, Nn), np.float32)
    sa = np.ascontiguousarray(sa, np.float16)
    sw = np.ascontiguousarray(sw, np.float16)
    sim.run(P.gemm(M, Nn, K, np.ascontiguousarray(qa), B, C, P.NPU_DT_I8,
                   P.NPU_DT_I4 if wbits == 4 else P.NPU_DT_I8, P.NPU_DT_F32, K, B.shape[1], Nn * 4,
                   SA=sa, SB=sw, dtS=P.NPU_DT_F16, ldsa=sa.shape[1] * 2, ldsb=sw.shape[1] * 2))
    return C


def ulp_diff(a, b):
    a = np.ascontiguousarray(a, np.float32).view(np.int32).astype(np.int64)
    b = np.ascontiguousarray(b, np.float32).view(np.int32).astype(np.int64)
    a = np.where(a < 0, -(a & 0x7FFFFFFF), a)
    b = np.where(b < 0, -(b & 0x7FFFFFFF), b)
    return np.abs(a - b)


# 1. reciprocal table over every finite fp16 value ------------------------------------------
h = np.arange(65536, dtype=np.uint32).astype(np.uint16).view(np.float16)
a = h.astype(np.float32)
fin = np.isfinite(a) & (a != 0)
y = np.zeros_like(a)
sim.run(P.vec(P.NPU_V_RECIP, 1, 65536, np.ascontiguousarray(a), y, P.NPU_DT_F32, P.NPU_DT_F32))
tab = N.RCP16.numpy()
mism = int((y[fin].view(np.uint32) != tab[fin].view(np.uint32)).sum())
res["rcp_fp16_table"] = {"values": int(fin.sum()), "mismatches": mism}
print("rcp table mismatches:", mism, "of", int(fin.sum()))

# 2. activation quantiser ---------------------------------------------------------------------
tot = 0
qmis = smis = 0
for trial in range(12):
    M, K = int(rng.integers(1, 9)), int(32 * rng.integers(1, 40))
    scale = float(10 ** rng.uniform(-6, 4))
    kind = trial % 4
    if kind == 0:
        x = rng.standard_normal((M, K)) * scale
    elif kind == 1:
        x = rng.standard_t(2, (M, K)) * scale  # heavy tails / outliers
    elif kind == 2:
        x = (rng.integers(-127, 128, (M, K)) * scale / 127)  # exact ties x*r at .5 boundaries
    else:
        x = rng.standard_normal((M, K)) * scale
        x[:, ::7] *= 300
        x[0, :32] = 0  # all-zero block
    x = x.astype(np.float32)
    qs, ss = sim_quant(x)
    qe, se = N.quant_q8(torch.from_numpy(x))
    qmis += int((qe.numpy().astype(np.int8) != qs).sum())
    smis += int((se.numpy().view(np.uint16) != ss.view(np.uint16)).sum())
    tot += x.size
res["quant_q8"] = {"elements": tot, "q_mismatches": qmis, "scale_mismatches": smis}
print("quant_q8 mismatches q/s:", qmis, smis, "of", tot)

# 3. block-scaled GEMMs (W4A8, W8A8) ----------------------------------------------------------
gem = []
for (M, Nn, K, wb) in [(1, 64, 256, 4), (7, 96, 1024, 4), (16, 128, 4096, 4), (5, 80, 2048, 8), (32, 64, 512, 8)]:
    x = (rng.standard_normal((M, K)) * 2).astype(np.float32)
    x[:, rng.integers(0, K, 4)] *= 40  # outlier channels
    W = torch.from_numpy((rng.standard_normal((Nn, K)) * 0.02).astype(np.float32))
    qw, dw = (N.quant_w_q4_rtn(W) if wb == 4 else N.quant_w_q8(W))
    qa, sa = sim_quant(x)
    Cs = sim_gemm(qa, sa, qw.numpy(), dw.numpy(), wb)
    qe, se = N.quant_q8(torch.from_numpy(x))
    Ce = N.gemm_exact(qe, se, qw, dw).numpy()
    # fast path (what the model evaluation uses): fake-quant + fp32 matmul
    lin = N.NPULinear(N.dequant_w(qw, dw), None, a8=True)
    Cf = lin(torch.from_numpy(x)).detach().numpy()
    u = ulp_diff(Cs, Ce)
    rel_fast = float(np.abs(Cf - Cs).max() / np.abs(Cs).max())
    r = {"M": M, "N": Nn, "K": K, "wbits": wb, "exact_bitexact_frac": float((u == 0).mean()),
         "exact_max_ulp": int(u.max()), "fast_max_rel_err_vs_sim": rel_fast,
         "fast_max_ulp": int(ulp_diff(Cs, Cf).max())}
    gem.append(r)
    print("gemm", r)
res["gemm"] = gem

# 4. attention path: S = Q8.K8^T (block scales along head_dim), P' = P*v_scale, P'8 . V8 -------
Dh, T, S = 128, 200, 5
q = (rng.standard_normal((S, Dh))).astype(np.float32)
k = (rng.standard_normal((T, Dh)) * 1.5).astype(np.float32)
v = (rng.standard_normal((T, Dh))).astype(np.float32)
qq, qs_ = sim_quant(q)
kq, ks_ = sim_quant(k)
sc = sim_gemm(qq, qs_, kq.astype(np.int8), ks_, 8) * np.float32(Dh ** -0.5)
p = torch.softmax(torch.from_numpy(sc), -1).numpy()
# V: one scale per token per head -> quantiser with block = head_dim (block of 128 = 4 seg32 blocks
# would differ); emulate it with the generic block quantiser at blk=Dh
vq_t, vs_t = N.quant_q8(torch.from_numpy(v), blk=Dh)
p2 = (p * vs_t.float().numpy()[:, 0][None, :]).astype(np.float32)
Tp = (T + 31) // 32 * 32
p2p = np.zeros((S, Tp), np.float32)
p2p[:, :T] = p2
pq, ps_ = sim_quant(p2p)
vqp = np.zeros((Tp, Dh), np.int8)
vqp[:T] = vq_t.numpy().astype(np.int8)
Cpv = np.zeros((S, Dh), np.float32)
sim.run(P.gemm(S, Dh, Tp, pq, vqp, Cpv, P.NPU_DT_I8, P.NPU_DT_I8, P.NPU_DT_F32, Tp, Dh, Dh * 4,
               SA=ps_, dtS=P.NPU_DT_F16, ldsa=ps_.shape[1] * 2, flags=P.NPU_GF_B_KN))
out_e, _ = N.npu_attention_core(torch.from_numpy(q)[None, None], torch.from_numpy(k)[None, None],
                                torch.from_numpy(v)[None, None], None, Dh ** -0.5, kv8=True)
out_e = out_e[0, :, 0].numpy()
ref = (torch.softmax(torch.from_numpy(q @ k.T * Dh ** -0.5), -1) @ torch.from_numpy(v)).numpy()
res["attention"] = {"emul_vs_sim_max_abs": float(np.abs(out_e - Cpv).max()),
                    "sim_vs_fp32_ref_max_abs": float(np.abs(Cpv - ref).max()),
                    "ref_max_abs": float(np.abs(ref).max())}
print("attention", res["attention"])

os.makedirs(os.path.join(HERE, "reports"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "reports", "numerics_validation.json"), "w"), indent=1)
ok = (res["rcp_fp16_table"]["mismatches"] == 0 and res["quant_q8"]["q_mismatches"] == 0
      and res["quant_q8"]["scale_mismatches"] == 0 and all(g["exact_max_ulp"] <= 1 for g in gem))
print("PASS" if ok else "FAIL")
