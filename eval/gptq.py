"""GPTQ (Frantar et al. 2022) restricted to the NPU's Q4 block-32 format.

Columns (input dim) are quantised left to right; each group of 32 columns gets its fp16 scale
chosen (when the group is reached, from the error-compensated weights) by a small search that
minimises the diag(H)-weighted squared error, so the result is plain Q4_0: int4 [-8,7] + one fp16
scale per 32 weights.  The quantisation error of each column is propagated to the not-yet-
quantised columns through the inverse Hessian (lazy batch updates, block 128).  No act-order
(it would break the contiguous 32-blocks unless static groups are used).
"""
import torch

QBLK = 32


def _group_scale(Wg, hdiag, ngrid=20):
    """Wg [N,32] current weights, hdiag [32] -> fp16 scale [N] minimising weighted error."""
    idx = Wg.abs().argmax(-1, keepdim=True)
    mx = torch.gather(Wg, -1, idx).squeeze(-1)
    w = hdiag.clamp_min(1e-12)[None, :]
    best_e, best_d = None, None
    for den in (-8.0, 7.0):
        for i in range(ngrid + 1):
            f = 0.8 + 0.3 * i / ngrid
            d = (mx / den * f).half()
            df = d.float()[:, None]
            inv = torch.where(df != 0, 1.0 / df, torch.zeros_like(df))
            q = torch.round(Wg * inv).clamp(-8, 7)
            e = ((Wg - q * df) ** 2 * w).sum(-1)
            if best_e is None:
                best_e, best_d = e, d
            else:
                b = e < best_e
                best_e = torch.where(b, e, best_e)
                best_d = torch.where(b, d, best_d)
    return best_d


@torch.no_grad()
def gptq_q4(W: torch.Tensor, H: torch.Tensor, percdamp=0.01, blocksize=128):
    """W [N,K] float, H [K,K] = sum x x^T.  Returns (q int8 [N,K], d fp16 [N,K/32])."""
    W = W.float().clone()
    N, K = W.shape
    assert K % QBLK == 0 and blocksize % QBLK == 0
    H = H.float().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    hdiag0 = torch.diag(H).clone()
    damp = percdamp * torch.mean(torch.diag(H))
    H += damp * torch.eye(K)
    Hd = H.double()
    L = torch.linalg.cholesky(Hd)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True).float()
    Q = torch.zeros(N, K, dtype=torch.int8)
    D = torch.zeros(N, K // QBLK, dtype=torch.float16)
    for i1 in range(0, K, blocksize):
        i2 = min(i1 + blocksize, K)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % QBLK == 0:
                g = col // QBLK
                d = _group_scale(W1[:, i:i + QBLK], hdiag0[col:col + QBLK])
                D[:, g] = d
                df = d.float()
                inv = torch.where(df != 0, 1.0 / df, torch.zeros_like(df))
            w = W1[:, i]
            q = torch.round(w * inv).clamp(-8, 7)
            Q[:, col] = q.to(torch.int8)
            err = (w - q * df) / Hinv1[i, i]
            W1[:, i:] -= err[:, None] * Hinv1[i, i:][None, :]
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q, D
