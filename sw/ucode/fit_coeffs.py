"""Fit polynomial coefficients (float32) for the VXU transcendental microcode.
Least-squares on Chebyshev nodes in float64, then rounded to float32 and the
achieved error evaluated with float32 Horner/FMA emulation."""
import json
import numpy as np


def fit(fn, lo, hi, deg, basis=lambda x: x, nodes=4000, rel=True, odd_even=None):
    x = np.cos(np.pi * (np.arange(nodes) + 0.5) / nodes) * (hi - lo) / 2 + (hi + lo) / 2
    t = basis(x)
    y = fn(x)
    V = np.vander(t, deg + 1, increasing=True)
    w = 1 / np.abs(y) if rel else np.ones_like(y)
    c, *_ = np.linalg.lstsq(V * w[:, None], y * w, rcond=None)
    c32 = c.astype(np.float32)
    # evaluate in float32 Horner with fused ops (emulated via float64 then round)
    xs = np.linspace(lo, hi, 200001)
    ts = basis(xs).astype(np.float32)
    p = np.full_like(ts, c32[-1])
    for k in range(deg - 1, -1, -1):
        p = (p.astype(np.float64) * ts.astype(np.float64) + np.float64(c32[k])).astype(np.float32)
    ref = fn(xs)
    err = np.max(np.abs(p - ref) / (np.abs(ref) if rel else 1))
    return [float(v) for v in c32], float(err)


out = {}
# exp(r), r in [-ln2/2, ln2/2]
out["exp"] = fit(np.exp, -0.3466, 0.3466, 7)
# log1p(u)/u , u in [sqrt(.5)-1, sqrt(2)-1]
out["log1p_div_u"] = fit(lambda u: np.where(u == 0, 1.0, np.log1p(u) / np.where(u == 0, 1, u)), -0.2929, 0.4143, 10)
# sin(r)/r as poly in r^2 ; cos(r) as poly in r^2 ; r in [-pi/4, pi/4]
out["sin_div_r"] = fit(lambda r: np.sin(r) / r, 1e-6, np.pi / 4, 5, basis=lambda r: r * r)
out["cos"] = fit(np.cos, 0, np.pi / 4, 6, basis=lambda r: r * r)
# tanh(x)/x for |x| < 0.625, poly in x^2
out["tanh_div_x"] = fit(lambda x: np.tanh(x) / x, 1e-6, 0.625, 7, basis=lambda x: x * x)
# erf(x)/x for |x| < 1.0 (poly in x^2)
from math import erf, erfc
verf = np.vectorize(erf)
verfc = np.vectorize(erfc)
out["erf_div_x"] = fit(lambda x: verf(x) / x, 1e-6, 1.0, 8, basis=lambda x: x * x)
# erfc(x)*exp(x^2) for x in [1, 4] as poly in 1/x   (erf = 1 - exp(-x^2)*P(1/x))
# g(t) = erfc(1/t) * exp(1/t^2) / t, t = 1/x in [0.1, 1]  (erfc(x) = exp(-x^2) * g(1/x) / x)
from scipy.special import erfcx
out["erfc_g"] = fit(lambda t: erfcx(1.0 / t) / t, 0.1, 1.0, 12)
for k, (c, e) in out.items():
    print(f"{k:14s} deg={len(c)-1:2d} max_rel_err={e:.3e}")
json.dump({k: v[0] for k, v in out.items()}, open("coeffs.json", "w"), indent=1)
