"""Unit tests: every native NPU kernel vs the PyTorch CPU implementation.

Each check also asserts that the op really ran on the NPU (native stats, no
fallback for the op under test)."""
import math

import pytest
import torch
import torch.nn.functional as F

import torch_npu

torch.manual_seed(0)
NPU = "npu"

F32_TOL = dict(rtol=1e-5, atol=1e-5)       # microcoded fp32 transcendentals
F32_ARITH = dict(rtol=1.3e-6, atol=1e-6)   # +,-,*,max,...: exact up to op order
BF16_TOL = dict(rtol=1.6e-2, atol=1e-2)
F16_TOL = dict(rtol=1e-3, atol=1e-3)
TOL = {torch.float32: F32_TOL, torch.bfloat16: BF16_TOL, torch.float16: F16_TOL}


def run_both(fn, *args, **kw):
    """fn on CPU args and on npu copies; returns (cpu_out, npu_out_on_cpu, stats, fallbacks)."""
    cargs = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
    nargs = [a.to(NPU) if isinstance(a, torch.Tensor) else a for a in args]
    ref = fn(*cargs, **kw)
    torch_npu.reset_stats()
    out = fn(*nargs, **kw)
    st, fb = torch_npu.stats(), torch_npu.fallback_stats()
    to_cpu = lambda o: o.cpu() if isinstance(o, torch.Tensor) else type(o)(to_cpu(x) for x in o)
    return ref, to_cpu(out), st, fb, cargs, [a.cpu() if isinstance(a, torch.Tensor) else a for a in nargs]


def check(fn, *args, native=(), tol=None, **kw):
    ref, out, st, fb, cargs, nargs = run_both(fn, *args, **kw)
    for op in native:  # an op, or a tuple of ops of which one must have run natively (a lowering may use another op)
        alts = op if isinstance(op, tuple) else (op,)
        assert any(o in st and st[o]["calls"] > 0 for o in alts), f"{op} not run natively; native={list(st)} fallback={fb}"
        assert not any(o in fb for o in alts), f"{op} fell back: {fb}"
    dt = next((a.dtype for a in args if isinstance(a, torch.Tensor) and a.is_floating_point()), torch.float32)
    t = tol or TOL.get(dt, F32_TOL)
    if isinstance(ref, torch.Tensor):
        ref, out = (ref,), (out,)
    for i, (r, o) in enumerate(zip(ref, out)):
        assert r.dtype == o.dtype, (r.dtype, o.dtype)
        assert r.shape == o.shape, (r.shape, o.shape)
        if r.is_floating_point():
            try:
                torch.testing.assert_close(o, r, **t, equal_nan=True)
            except AssertionError:
                if dt not in (torch.float16, torch.bfloat16):
                    raise
                # the CPU kernels round some intermediates to the 16-bit type (e.g. alpha * b in sub/add
                # with alpha); the NPU computes in fp32 and rounds once: accept the op evaluated in fp32
                up = [a.float() if isinstance(a, torch.Tensor) and a.is_floating_point() else a for a in args]
                r32 = fn(*up, **kw)
                r32 = r32 if isinstance(r32, torch.Tensor) else r32[i]
                torch.testing.assert_close(o, r32.to(r.dtype), **t, equal_nan=True)
        else:
            assert torch.equal(o, r)
    # in-place side effects
    for a, b in zip(cargs, nargs):
        if isinstance(a, torch.Tensor) and a.is_floating_point():
            torch.testing.assert_close(b, a, **t, equal_nan=True)
    return st


# ------------------------------------------------------------- binary -----
SHAPES = [((5, 7), (5, 7)), ((4, 1, 6), (3, 1)), ((2, 3, 4, 5), (5,)), ((), (3, 4)), ((300,), ()), ((2, 1), (1, 70000))]


@pytest.mark.parametrize("sa,sb", SHAPES)
@pytest.mark.parametrize("op,name", [(torch.add, "aten::add"), (torch.sub, "aten::sub"), (torch.mul, "aten::mul"),
                                     (torch.maximum, "aten::maximum"), (torch.minimum, "aten::minimum")])
def test_binary_broadcast(sa, sb, op, name):
    check(op, torch.randn(sa), torch.randn(sb), native=[name], tol=F32_ARITH)


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16, torch.float16])
def test_div_and_alpha(dt):
    a, b = torch.randn(33, 17, dtype=dt), torch.rand(17, dtype=dt) + 0.5
    check(torch.div, a, b, native=["aten::div"])
    check(lambda x, y: torch.add(x, y, alpha=0.25), a, b, native=["aten::add"])
    check(lambda x, y: torch.sub(x, y, alpha=3), a, b, native=["aten::sub"])
    check(lambda x, y: torch.rsub(x, y, alpha=2), a, b, native=["aten::rsub"])


def test_mixed_dtype_and_scalars():
    a = torch.randn(8, 9, dtype=torch.bfloat16)
    b = torch.randn(8, 9)
    check(torch.add, a, b, native=["aten::add"], tol=F32_ARITH)      # bf16 + f32 -> f32
    check(lambda x: x * 0.3, a, native=["aten::mul"])                # wrapped scalar
    check(lambda x: 2.5 - x, b, native=["aten::sub"], tol=F32_ARITH)   # rsub.Scalar -> sub
    check(lambda x: x / 3, b, native=["aten::div"], tol=F32_TOL)
    check(lambda x: x + torch.tensor(1.5), b, native=["aten::add"], tol=F32_ARITH)  # 0-dim CPU tensor


def test_noncontiguous_and_inplace_out():
    a = torch.randn(6, 10)[:, ::2]           # strided columns
    b = torch.randn(10, 6).t()[:, :5]        # transposed
    check(torch.mul, a, b, native=["aten::mul"], tol=F32_ARITH)

    def inplace(x, y):
        x.add_(y, alpha=2)
        return x
    check(inplace, torch.randn(4, 5), torch.randn(5), native=["aten::add_"], tol=F32_ARITH)

    def out(x, y):
        o = torch.empty(0, device=x.device)
        torch.mul(x, y, out=o)
        return o
    check(out, torch.randn(3, 4), torch.randn(3, 4), native=["aten::mul.out"], tol=F32_ARITH)


@pytest.mark.parametrize("op", ["gt", "lt", "ge", "le", "eq", "ne"])
def test_compare(op):
    a = torch.randint(-3, 3, (7, 9)).float()
    b = torch.randint(-3, 3, (9,)).float()
    a[0, 0] = float("nan")
    f = getattr(torch, op)
    check(f, a, b, native=[f"aten::{op}"])
    check(lambda x: f(x, 1.0), a, native=[f"aten::{op}.Scalar"])


def test_where_masked_fill_clamp():
    c = torch.rand(5, 6) > 0.5
    a, b = torch.randn(5, 6), torch.randn(6)
    check(torch.where, c, a, b, native=["aten::where"], tol=F32_ARITH)
    check(lambda x, m: x.masked_fill(m, float("-inf")), a, c, native=["aten::masked_fill_"], tol=F32_ARITH)
    check(lambda x: x.clamp(-0.5, 0.7), a, native=["aten::clamp"], tol=F32_ARITH)
    check(lambda x: x.clamp(min=0.1), a, native=["aten::clamp"], tol=F32_ARITH)
    check(lambda x: torch.clamp_min(x, 0.1), a, native=["aten::clamp_min"], tol=F32_ARITH)


# -------------------------------------------------------------- unary -----
UNARY = [("exp", torch.exp, 1), ("log", torch.log, 2), ("sqrt", torch.sqrt, 2), ("rsqrt", torch.rsqrt, 2),
         ("reciprocal", torch.reciprocal, 0), ("tanh", torch.tanh, 0), ("sigmoid", torch.sigmoid, 0),
         ("silu", F.silu, 0), ("abs", torch.abs, 0), ("neg", torch.neg, 0), ("sin", torch.sin, 0),
         ("cos", torch.cos, 0), ("erf", torch.erf, 0), ("floor", torch.floor, 0), ("trunc", torch.trunc, 0),
         ("relu", torch.relu, 0), ("gelu", F.gelu, 0), ("gelu", lambda x: F.gelu(x, approximate="tanh"), 0),
         ("softplus", F.softplus, 0)]


@pytest.mark.parametrize("name,fn,dom", UNARY, ids=[f"{u[0]}{i}" for i, u in enumerate(UNARY)])
@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
def test_unary(name, fn, dom, dt):
    x = torch.randn(37, 129) * 3
    if dom == 2:
        x = x.abs() + 1e-3
    if dom == 1:
        x = x.clamp(-80, 80)
    check(fn, x.to(dt), native=[f"aten::{name}"])


def test_unary_inplace_pow():
    def f(x):
        y = x.clone()
        y.exp_()
        return y
    check(f, torch.randn(10, 3), native=["aten::exp_"])
    for e in (2, 0.5, -1, 3, -0.5):
        check(lambda x: x.abs().add(0.1).pow(e), torch.randn(9, 11), native=["aten::pow"])


# --------------------------------------------------------- reductions -----
RED = [((6, 7, 8), -1), ((6, 7, 8), 0), ((6, 7, 8), 1), ((6, 7, 8), (0, 2)), ((6, 7, 8), (0, 1, 2)),
       ((2, 3, 300), (1, 2)), ((1000,), 0)]


@pytest.mark.parametrize("shape,dim", RED)
@pytest.mark.parametrize("keepdim", [False, True])
def test_sum_mean_amax(shape, dim, keepdim):
    x = torch.randn(shape)
    # a sum or mean over a non-innermost dim runs as a GEMM with a ones vector (aten::bmm)
    check(lambda t: t.sum(dim, keepdim=keepdim), x, native=[("aten::sum", "aten::bmm")])
    check(lambda t: t.mean(dim, keepdim=keepdim), x, native=[("aten::mean", "aten::bmm")])
    check(lambda t: t.amax(dim, keepdim=keepdim), x, native=["aten::amax"], tol=F32_ARITH)
    check(lambda t: t.amin(dim, keepdim=keepdim), x, native=["aten::amin"], tol=F32_ARITH)


def test_reductions_noncontig_bf16():
    x = torch.randn(5, 9, 11).transpose(0, 2)
    check(lambda t: t.sum((0, 2)), x, native=["aten::sum"])
    check(lambda t: t.sum(), x, native=["aten::sum"])
    check(lambda t: t.float().mean(-1), torch.randn(4, 64, dtype=torch.bfloat16), native=["aten::mean"])
    check(lambda t: t.sum(-1), torch.randn(4, 64, dtype=torch.bfloat16), native=["aten::sum"])


def test_max_argmax():
    x = torch.randn(7, 50)
    x[3, 7] = float("nan")
    check(lambda t: t.max(-1), x, native=["aten::max.dim"])
    check(lambda t: t.min(0, keepdim=True), x, native=["aten::min.dim"])
    check(lambda t: t.argmax(-1), x, native=["aten::argmax"])
    check(lambda t: t.argmin(0), x, native=["aten::argmin"])
    y = torch.randn(4, 5, 6)
    check(lambda t: t.argmax(), y, native=["aten::argmax"])
    check(lambda t: t.transpose(0, 2).argmax(), y, native=["aten::argmax"])
    check(lambda t: t.max(), y, native=["aten::max"])


# -------------------------------------------------- softmax / norms -------
@pytest.mark.parametrize("dim", [-1, 0, 1])
@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
def test_softmax(dim, dt):
    x = (torch.randn(6, 300, 5) * 4).to(dt)
    check(lambda t: torch.softmax(t, dim), x, native=["aten::_softmax"])
    check(lambda t: torch.log_softmax(t, dim), x, native=["aten::_log_softmax"])
    check(lambda t: torch.softmax(t, dim, dtype=torch.float32), x)


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("affine", [True, False])
def test_layer_norm(dt, affine):
    x = torch.randn(3, 5, 64, dtype=dt)
    w = torch.randn(64, dtype=dt) if affine else None
    b = torch.randn(64, dtype=dt) if affine else None
    check(lambda t, *wb: F.layer_norm(t, (64,), *wb), x, *([w, b] if affine else []), native=["aten::native_layer_norm"])
    check(lambda t: torch.native_layer_norm(t, (5, 64), None, None, 1e-5), x, native=["aten::native_layer_norm"])


def test_rms_norm_custom():
    x = torch.randn(4, 7, 96, dtype=torch.bfloat16)
    w = torch.randn(96, dtype=torch.bfloat16)
    for off in (0.0, 1.0):
        ref = torch.ops.npu.rms_norm(x, w, 1e-6, off)
        exp = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * (w.float() + off)).bfloat16()
        torch.testing.assert_close(ref, exp, **BF16_TOL)
        check(lambda t, ww: torch.ops.npu.rms_norm(t, ww, 1e-6, off), x, w, native=["npu::rms_norm"])


# -------------------------------------------------------------- matmul ----
@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
def test_mm_family(dt):
    tol = dict(rtol=1e-4, atol=1e-4) if dt == torch.float32 else BF16_TOL
    a, b = torch.randn(13, 70, dtype=dt), torch.randn(70, 21, dtype=dt)
    check(torch.mm, a, b, native=["aten::mm"], tol=tol)
    check(lambda x, y: x @ y.t(), a, b.t().contiguous(), native=["aten::mm"], tol=tol)    # NK layout
    check(lambda x, y: x.t() @ y, a.t().contiguous(), b, native=["aten::mm"], tol=tol)    # transposed A
    bias = torch.randn(21, dtype=dt)
    check(lambda c, x, y: torch.addmm(c, x, y, beta=0.5, alpha=2), bias, a, b, native=["aten::addmm"], tol=tol)
    check(lambda c, x, y: torch.addmm(c, x, y), torch.randn(13, 21, dtype=dt), a, b, native=["aten::addmm"], tol=tol)
    A, B = torch.randn(4, 9, 33, dtype=dt), torch.randn(4, 33, 5, dtype=dt)
    check(torch.bmm, A, B, native=["aten::bmm"], tol=tol)
    check(lambda c, x, y: torch.baddbmm(c, x, y, alpha=0.5), torch.randn(5, dtype=dt), A, B, native=["aten::baddbmm"], tol=tol)
    check(torch.matmul, torch.randn(2, 3, 9, 33, dtype=dt), torch.randn(33, 6, dtype=dt), tol=tol)
    check(torch.matmul, torch.randn(2, 3, 9, 33, dtype=dt), torch.randn(3, 33, 6, dtype=dt), tol=tol)
    check(torch.mv, torch.randn(17, 40, dtype=dt), torch.randn(40, dtype=dt), native=["aten::mv"], tol=tol)
    W, bb = torch.randn(48, 70, dtype=dt), torch.randn(48, dtype=dt)
    st = check(F.linear, torch.randn(2, 5, 70, dtype=dt), W, bb, tol=tol)
    assert not torch_npu.fallback_stats()


def test_matmul_k0_and_big_n():
    check(torch.mm, torch.randn(3, 0), torch.randn(0, 4), native=["aten::mm"])
    check(torch.mm, torch.randn(1, 64), torch.randn(64, 3000), native=["aten::mm"], tol=dict(rtol=1e-4, atol=1e-4))


KSPLIT = r"""
import torch, torch.nn.functional as F, torch_npu
torch.manual_seed(1)
for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
    a, b, c = torch.randn(5, 300, dtype=dt), torch.randn(300, 7, dtype=dt), torch.randn(5, 7, dtype=dt)
    A, B = torch.randn(3, 4, 300, dtype=dt), torch.randn(3, 300, 6, dtype=dt)
    for f, args in ((torch.mm, (a, b)), (lambda x, y: x @ y.t().contiguous().t(), (a, b)),
                    (lambda z, x, y: torch.addmm(z, x, y, beta=0.5, alpha=2), (c, a, b)),
                    (lambda x, y, z: F.linear(x, y.t().contiguous(), z[0]), (a, b, c)),
                    (torch.bmm, (A, B))):
        ref = f(*args)
        nargs = [t.to("npu") for t in args]
        torch_npu.reset_stats()
        out = f(*nargs).cpu()
        assert not torch_npu.fallback_stats(), (dt, torch_npu.fallback_stats())
        torch.testing.assert_close(out, ref, rtol=tol, atol=tol)
print("ok")
"""


def test_gemm_k_split():
    # an NPU with a 256-byte A row: K = 300 runs as K chunks (fp32: 64 per chunk, bf16: 128), C accumulated in fp32
    import os, subprocess, sys
    env = dict(os.environ, NPU_ABUF_BYTES="256")
    r = subprocess.run([sys.executable, "-c", KSPLIT], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-2000:]


# ------------------------------------------------------- data movement ----
def test_embedding_index_select():
    W = torch.randn(100, 16)
    idx = torch.randint(0, 100, (3, 5))
    check(F.embedding, idx, W, native=["aten::embedding"])
    check(lambda w, i: w.index_select(0, i), W, torch.tensor([5, 1, 99, 5]), native=["aten::index_select"])
    check(lambda w, i: w.index_select(1, i), torch.randn(4, 10, 3), torch.tensor([9, 0, 2]), native=["aten::index_select"])
    check(F.embedding, idx.int(), W.bfloat16(), native=["aten::embedding"])


def test_copy_cat_contiguous_fill():
    x = torch.randn(4, 6, 8)
    check(lambda t: t.transpose(0, 2).contiguous(), x, native=["aten::copy_"])
    check(lambda t: t[:, 1::2].contiguous(), x, native=["aten::copy_"])
    check(lambda t: t.to(torch.bfloat16), x, native=["aten::copy_"])
    check(lambda t: t.to(torch.bfloat16).float(), x, native=["aten::copy_"])
    check(lambda t: t.long().transpose(0, 1).contiguous(), torch.randint(-9, 9, (5, 7)), native=["aten::copy_"])
    check(lambda t: t.to(torch.float16), torch.randint(-9, 9, (5, 7)), native=["aten::copy_"])
    check(lambda a, b: torch.cat([a, b, a], 1), torch.randn(3, 4, 5), torch.randn(3, 2, 5), native=["aten::cat"])
    check(lambda a, b: torch.cat([a, b], -1), torch.randn(3, 4), torch.randn(3, 2).bfloat16(), native=["aten::cat"])
    check(lambda a, b: torch.stack([a, b]), torch.randn(3, 4), torch.randn(3, 4), native=["aten::cat"])
    t = torch.empty(7, 9, device=NPU)
    t.fill_(2.5)
    assert torch.equal(t.cpu(), torch.full((7, 9), 2.5))
    t = torch.empty(1000, dtype=torch.int64, device=NPU).fill_(2**40 + 3)
    assert torch.equal(t.cpu(), torch.full((1000,), 2**40 + 3))
    z = torch.ones(3, 5, device=NPU)[:, 1:4]
    z.zero_()
    assert z.cpu().abs().sum() == 0
    x = torch.randn(10)
    y = x.to(NPU)
    y[2:5] = torch.tensor([1.0, 2.0, 3.0])
    x[2:5] = torch.tensor([1.0, 2.0, 3.0])
    assert torch.equal(y.cpu(), x)


# ----------------------------------------------------------------- SDPA ---
@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cfg", ["plain", "causal", "boolmask", "floatmask", "gqa", "decode"])
def test_sdpa(dt, cfg):
    B, Hq, Hkv, Lq, Lk, D = 2, 4, 4, 9, 9, 32
    kw = {}
    if cfg == "gqa":
        Hkv = 2
        kw["enable_gqa"] = True
        kw["is_causal"] = True
    if cfg == "decode":
        Lq, Lk, Hkv = 1, 17, 2
        kw["enable_gqa"] = True
    q = torch.randn(B, Hq, Lq, D, dtype=dt)
    k = torch.randn(B, Hkv, Lk, D, dtype=dt)
    v = torch.randn(B, Hkv, Lk, D, dtype=dt)
    args = [q, k, v]
    if cfg == "causal":
        kw["is_causal"] = True
    if cfg == "boolmask":
        m = torch.rand(B, 1, Lq, Lk) > 0.3
        m[..., 0] = True
        args.append(m)
    if cfg == "floatmask":
        args.append(torch.randn(Lq, Lk, dtype=dt))
    tol = dict(rtol=2e-5, atol=2e-5) if dt == torch.float32 else dict(rtol=2e-2, atol=2e-2)
    check(lambda *a: F.scaled_dot_product_attention(*a, **kw), *args,
          native=["aten::_scaled_dot_product_fused_attention_overrideable"], tol=tol)


# ------------------------------------------------------------------ W4A8 ---
def test_w4a8_linear():
    K, N = 256, 96
    w = torch.randn(N, K) * 0.05
    qw, sw = torch_npu.quantize_weight_q4(w)
    assert qw.shape == (N, K // 2) and qw.dtype == torch.uint8 and sw.shape == (N, K // 32) and sw.dtype == torch.float16
    deq = torch_npu.dequantize_weight_q4(qw, sw, K)
    # round-to-nearest: error <= scale/2 per block (clamping at +7 can add one more step)
    step = sw.float().abs().repeat_interleave(32, 1)
    assert ((deq - w).abs() <= step * 1.0 + 1e-6).all()
    x = torch.randn(5, K)
    b = torch.randn(N)
    ref = torch.ops.npu.linear_w4a8(x, qw, sw, b)                     # CPU reference (same arithmetic)
    torch_npu.reset_stats()
    out = torch.ops.npu.linear_w4a8(x.to(NPU), qw.to(NPU), sw.to(NPU), b.to(NPU)).cpu()
    st = torch_npu.stats()
    macs = st["npu::linear_w4a8"]["macs"]
    if torch_npu._C._is_emulated():
        assert macs == 5 * N * K
    else:  # the RTL counts the MXU's issued MAC slots: M rows padded to whole m-tiles
        assert macs >= 5 * N * K and macs % (N * K) == 0
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)
    # close to the float linear
    rel = (out - F.linear(x, deq, b)).norm() / F.linear(x, deq, b).norm()
    assert rel < 0.02
    lin = torch.nn.Linear(K, N).bfloat16()
    q = torch_npu.Q4Linear.from_linear(lin).to(NPU)
    y = q(x.bfloat16().to(NPU))
    assert y.dtype == torch.bfloat16 and y.shape == (5, N)
    rel = (y.cpu().float() - lin(x.bfloat16()).float()).norm() / lin(x.bfloat16()).float().norm()
    assert rel < 0.12   # 4-bit weight quantisation error


def test_quantize_model():
    m = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.GELU(), torch.nn.Linear(128, 32))
    x = torch.randn(3, 64)
    ref = m(x)
    torch_npu.quantize_model_(m)
    assert isinstance(m[0], torch_npu.Q4Linear) and isinstance(m[2], torch_npu.Q4Linear)
    m.to(NPU)
    y = m(x.to(NPU)).cpu()
    assert (y - ref).norm() / ref.norm() < 0.15    # 4-bit weights: ~10% relative error on random weights


# ---------------------------------------------------------- fallback ------
def test_fallback_zero_copy_views_and_inplace():
    x = torch.arange(24.0).reshape(4, 6)
    y = x.to(NPU)
    torch_npu.reset_stats()
    d = torch.diagonal(y)                    # view op (native composite)
    c = torch.cumprod(y, 1)                  # fallback, fresh output
    y.atan_()                                # fallback, in place
    s = torch.sort(y, descending=True)       # fallback, tuple output
    fb = torch_npu.fallback_stats()
    assert any(k.startswith("aten::cumprod") for k in fb) and any(k.startswith("aten::atan") for k in fb)
    assert c.device.type == "npu" and s.values.device.type == "npu"
    torch.testing.assert_close(c.cpu(), torch.cumprod(x, 1))
    x.atan_()
    torch.testing.assert_close(y.cpu(), x)
    torch.testing.assert_close(d.cpu(), torch.diagonal(x))   # view sees the in-place update
    # out= with resize through the fallback
    o = torch.empty(0, device=NPU)
    torch.cumsum(y, 0, out=o)
    torch.testing.assert_close(o.cpu(), torch.cumsum(x, 0))
    # factory functions with device="npu"
    a = torch.arange(10, device=NPU)
    assert a.device.type == "npu" and torch.equal(a.cpu(), torch.arange(10))


def test_autograd_through_npu():
    w = torch.randn(8, 5, requires_grad=True)
    x = torch.randn(3, 8)
    wn = w.detach().to(NPU).requires_grad_()
    (x @ w).tanh().sum().backward()
    (x.to(NPU) @ wn).tanh().sum().backward()
    torch.testing.assert_close(wn.grad.cpu(), w.grad, rtol=1e-4, atol=1e-5)


def test_var_std_norm_prod_cumsum_dot():
    x = torch.randn(6, 7, 8)
    check(lambda t: t.var(-1), x, native=["aten::var"], tol=dict(rtol=1e-4, atol=1e-5))
    check(lambda t: t.std((0, 2), keepdim=True), x, native=["aten::std"], tol=dict(rtol=1e-4, atol=1e-5))
    check(lambda t: t.var(1, correction=0), x, native=["aten::var"], tol=dict(rtol=1e-4, atol=1e-5))
    check(lambda t: torch.linalg.vector_norm(t, dim=-1), x, native=["aten::linalg_vector_norm"], tol=dict(rtol=1e-5, atol=1e-5))
    check(lambda t: torch.linalg.vector_norm(t, 1, dim=(0, 1)), x, native=["aten::linalg_vector_norm"], tol=dict(rtol=1e-5, atol=1e-5))
    check(lambda t: torch.linalg.vector_norm(t, float("inf")), x, native=["aten::linalg_vector_norm"], tol=F32_ARITH)
    check(lambda t: t.prod(1), x * 0.5 + 1, native=["aten::prod"], tol=dict(rtol=1e-5, atol=1e-5))
    check(lambda t: t.cumsum(1), x, native=["aten::cumsum"], tol=dict(rtol=1e-5, atol=1e-5))
    check(lambda t: t.cumsum(-1), x.bfloat16(), native=["aten::cumsum"])
    check(torch.dot, torch.randn(50), torch.randn(50), native=["aten::dot"], tol=dict(rtol=1e-5, atol=1e-5))
    check(lambda t: torch.softmax(t.masked_fill(torch.ones(1, 8, dtype=torch.bool), float("-inf")), -1),
          torch.randn(3, 8), native=["aten::_softmax"])   # fully masked rows -> NaN like PyTorch


def test_addr_rank1():
    for dt in (torch.float32, torch.bfloat16):
        s, u, v = torch.randn(9, 13, dtype=dt), torch.randn(9, dtype=dt), torch.randn(13, dtype=dt)
        check(lambda a, b, c: torch.addr(a, b, c, beta=0.5, alpha=2), s, u, v, native=["aten::addr"])
        check(lambda a, b, c: torch.addr(a, b, c, beta=0), torch.full((13,), float("nan"), dtype=dt), u, v,
              native=["aten::addr"])


@pytest.mark.skipif(not torch_npu._C._is_emulated(), reason="descriptor records come from the functional model")
def test_descriptor_trace():
    recs = []
    a, b = torch.randn(8, 64, device=NPU), torch.randn(64, 16, device=NPU)
    with torch_npu.trace(recs):
        (a @ b).softmax(-1)
    ops = {r["op"] for r in recs}
    assert "aten::mm" in ops and "aten::_softmax" in ops
    g = [r for r in recs if r["op"] == "aten::mm"][0]
    assert g["opcode"] == 0x10 and (g["M"], g["N"], g["K"]) == (8, 16, 64) and g["fmacs"] == 8 * 16 * 64
