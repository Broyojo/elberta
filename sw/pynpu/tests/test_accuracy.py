"""Accuracy sweep of the VXU transcendental microcode vs float64 references
(max relative error and max ulp error over wide input ranges)."""
import numpy as np
import pytest
import torch

import pynpu as P

sim = P.Sim()

CASES = {
    "exp": (P.NPU_V_EXP, np.exp, (-87, 88)),
    "log": (P.NPU_V_LOG, np.log, (1e-30, 1e30)),
    "rsqrt": (P.NPU_V_RSQRT, lambda x: 1 / np.sqrt(x), (1e-30, 1e30)),
    "sqrt": (P.NPU_V_SQRT, np.sqrt, (1e-30, 1e30)),
    "recip": (P.NPU_V_RECIP, lambda x: 1 / x, (-1e30, 1e30)),
    "tanh": (P.NPU_V_TANH, np.tanh, (-10, 10)),
    "sigmoid": (P.NPU_V_SIGMOID, lambda x: 1 / (1 + np.exp(-x)), (-80, 80)),
    "silu": (P.NPU_V_SILU, lambda x: x / (1 + np.exp(-x)), (-80, 80)),
    "sin": (P.NPU_V_SIN, np.sin, (-100, 100)),
    "cos": (P.NPU_V_COS, np.cos, (-100, 100)),
    "erf": (P.NPU_V_ERF, None, (-6, 6)),
    "gelu": (P.NPU_V_GELU, None, (-14, 10)),
    "gelu_tanh": (P.NPU_V_GELU_TANH, lambda x: x / (1 + np.exp(-1.5957691216057308 * (x + 0.044715 * x ** 3))), (-10, 10)),
}


def _ulp_err(y, ref):
    ref32 = ref.astype(np.float32)
    ulp = np.spacing(np.abs(ref32)).astype(np.float64)
    return np.abs(y.astype(np.float64) - ref) / ulp


@pytest.mark.parametrize("name", list(CASES))
def test_accuracy(name):
    fn, ref, (lo, hi) = CASES[name]
    if name == "erf":
        from math import erf
        ref = np.vectorize(erf)
    if name == "gelu":
        from math import erfc
        ref = np.vectorize(lambda v: 0.5 * v * erfc(-v / np.sqrt(2)))
    n = 1 << 16
    if lo > 0:
        x = np.exp(np.random.default_rng(1).uniform(np.log(lo), np.log(hi), n)).astype(np.float32)
    elif name == "recip":
        x = (np.sign(np.random.default_rng(1).standard_normal(n)) * np.exp(np.random.default_rng(2).uniform(-69, 69, n))).astype(np.float32)
    else:
        x = np.random.default_rng(1).uniform(lo, hi, n).astype(np.float32)
    y = np.zeros_like(x)
    sim.run(P.vec(fn, 1, n, x, y, P.NPU_DT_F32, P.NPU_DT_F32))
    r = ref(x.astype(np.float64))
    # gelu's negative tail underflows in fp32 (1 + tanh -> 0); compare where |ref| is representable
    mask = np.abs(r) > 1e-30
    rel = np.max(np.abs(y[mask] - r[mask]) / np.abs(r[mask]))
    ulp = np.max(_ulp_err(y[mask], r[mask]))
    print(f"{name:10s} max_rel={rel:.2e} max_ulp={ulp:.1f}")
    # gelu tails: fp32 rounding of the exp argument (~t^2) is amplified by the
    # function's condition number (~2 t^2 eps); inherent to any fp32 evaluation
    tol = 3e-5 if name in ("gelu", "gelu_tanh") else 2e-6
    assert rel < tol, (name, rel)


def test_special_values():
    x = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -1.0], np.float32)
    def run(fn):
        y = np.zeros_like(x)
        sim.run(P.vec(fn, 1, len(x), x, y, P.NPU_DT_F32, P.NPU_DT_F32))
        return y
    e = run(P.NPU_V_EXP)
    assert e[0] == 1 and e[2] == np.inf and e[3] == 0 and np.isnan(e[4])
    lg = run(P.NPU_V_LOG)
    assert lg[0] == -np.inf and lg[2] == np.inf and np.isnan(lg[3]) and np.isnan(lg[6]) and lg[5] == 0
    r = run(P.NPU_V_RECIP)
    assert r[0] == np.inf and r[2] == 0 and r[3] == 0 and r[5] == 1 and r[6] == -1
    s = run(P.NPU_V_SIGMOID)
    assert s[0] == 0.5 and s[2] == 1 and s[3] == 0
    t = run(P.NPU_V_TANH)
    assert t[2] == 1 and t[3] == -1 and t[0] == 0
    q = run(P.NPU_V_SQRT)
    assert q[0] == 0 and q[2] == np.inf and np.isnan(q[6])
