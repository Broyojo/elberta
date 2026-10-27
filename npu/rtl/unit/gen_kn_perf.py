"""Engine-side throughput of attention-shaped GEMMs (decode P.V over a K x N V cache, the same with V transposed):
M = 4 query heads, K = 2048 tokens, int8 P' with f32 block scales, int8 / int4 V of head size N.  Run the vectors with
an MXU whose n-group (nt x fmaLat columns) is 32 (the FPGA tile) or 128 (the headline design) to see whether the
engine takes a K x N row per cycle when the DMA delivers it.
Usage: python gen_kn_perf.py <outdir>   (writes gemm_kn_perf.tests)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_tests import Case, P, arr, rng  # noqa: E402


def cases():
    out = []
    M, K = 4, 2048
    a = arr(rng.integers(-127, 128, (M, K), dtype=np.int8))
    sa = arr((rng.random((M, K // 32)) * 0.01).astype(np.float32))
    for N, dt in ((256, P.NPU_DT_I8), (128, P.NPU_DT_I8), (256, P.NPU_DT_I4)):
        rowb = N if dt == P.NPU_DT_I8 else N // 2
        b = arr(rng.integers(0, 256, (K, rowb), dtype=np.uint8))
        C = arr(np.zeros((M, N), np.float32))
        nm = f"pv_kn_{'i8' if dt == P.NPU_DT_I8 else 'i4'}_d{N}"
        out.append(Case(nm).inp(a, sa, b, C).run(
            P.gemm(M, N, K, a, b, C, P.NPU_DT_I8, dt, P.NPU_DT_F32, K, rowb, N * 4, SA=sa, dtS=P.NPU_DT_F32,
                   ldsa=K // 32 * 4, flags=P.NPU_GF_B_KN)).out(C))
    N = 256
    bt = arr(rng.integers(-127, 128, (N, K), dtype=np.int8))
    C = arr(np.zeros((M, N), np.float32))
    out.append(Case("pv_nk_i8_d256").inp(a, sa, bt, C).run(
        P.gemm(M, N, K, a, bt, C, P.NPU_DT_I8, P.NPU_DT_I8, P.NPU_DT_F32, K, K, N * 4, SA=sa, dtS=P.NPU_DT_F32,
               ldsa=K // 32 * 4)).out(C))
    return out


if __name__ == "__main__":
    od = sys.argv[1]
    os.makedirs(od, exist_ok=True)
    cs = cases()
    with open(os.path.join(od, "gemm_kn_perf.tests"), "wb") as f:
        for c in cs:
            c.write(f)
    print(f"{len(cs)} cases -> {od}/gemm_kn_perf.tests")
