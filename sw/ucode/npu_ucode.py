"""VXU microcode assembler and program library.

Generates the microprograms for every library VEC function (npu_vec_fn) and
emits them as a C header (npu/include/npu_ucode_lib.h) used by the runtime,
the functional model tests and the RTL testbenches.  Bit-level semantics of
each uop are defined in npu_isa.h and implemented identically by the
functional model (npu/func) and the RTL.
"""
import json
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pynpu"))
from pynpu import isa as I  # noqa: E402

COEF = json.load(open(os.path.join(HERE, "coeffs.json")))

# runtime-extension program ids (outside the npu_vec_fn enum of npu_isa.h)
NPU_V_LNSTATS = 0x100
NPU_V_SOFTMAX_NANROW = 0x101


def f2u(f):
    return struct.unpack("<I", struct.pack("<f", float(f)))[0]


class Prog:
    def __init__(self, name):
        self.name = name
        self.uops = []
        self.free = list(range(15, -1, -1))  # vreg allocator (stack)
        self.k = None  # pending constant for this uop

    # ------------------------------------------------------------ operands --
    def _sel(self, x):
        if isinstance(x, int):
            return x
        if isinstance(x, float):
            if self.k is not None and self.k != f2u(x):
                raise ValueError("two different constants in one uop")
            self.k = f2u(x)
            return I.NPU_SEL_CONST
        m = re.fullmatch(r"v(\d+)", x)
        if m:
            return int(m.group(1))
        m = re.fullmatch(r"s(\d)", x)
        if m:
            return I.NPU_SEL_S0 + int(m.group(1))
        m = re.fullmatch(r"imm(\d)", x)
        if m:
            return I.NPU_SEL_IMM0 + int(m.group(1))
        return {"row": I.NPU_SEL_ROW, "cols": I.NPU_SEL_COLS, "batch": I.NPU_SEL_BATCH}[x]

    def emit(self, opc, d=0, a=0, b=0, c=0, fl=0, k=None):
        self.k = None if k is None else (k & 0xFFFFFFFF)
        d, a, b, c = (self._sel(x) for x in (d, a, b, c))
        kk = self.k or 0
        self.k = None
        self.uops.append(opc | d << 8 | a << 13 | b << 18 | c << 23 | (fl & 15) << 28 | kk << 32)
        if len(self.uops) > I.NPU_UPROG_MAX:
            raise ValueError(f"{self.name}: program too long")

    # ------------------------------------------------------------ regalloc --
    def tmp(self):
        return f"v{self.free.pop()}"

    def rel(self, *regs):
        for r in regs:
            if isinstance(r, str) and r.startswith("v"):
                self.free.append(int(r[1:]))

    # ---------------------------------------------------------- raw uops --
    def end(self): self.emit(I.NPU_U_END)
    def pass_(self, mode=0): self.emit(I.NPU_U_PASS, k=mode)
    def endpass(self): self.emit(I.NPU_U_ENDPASS)
    def ld(self, d, stream, hi=False): self.emit(I.NPU_U_LD, d, stream, fl=int(hi))
    def st(self, stream, a, hi=False, seg32=False): self.emit(I.NPU_U_ST, stream, a, fl=int(hi) | (2 if seg32 else 0))

    def op(self, name, d, a=0, b=0, c=0):
        self.emit(getattr(I, "NPU_U_" + name), d, a, b, c)
        return d

    # ------------------------------------------------------------ macros ---
    def new(self, name, a=0, b=0, c=0):
        d = self.tmp()
        return self.op(name, d, a, b, c)

    def horner(self, coeffs, t):
        p = self.tmp()
        self.op("MOV", p, float(coeffs[-1]))
        for ck in reversed(coeffs[:-1]):
            self.op("FMA", p, p, t, float(ck))
        return p

    def rcp(self, a):
        y0 = self.new("TBLRCP", a)
        y = self.tmp()
        e = self.tmp()
        self.op("FNMA", e, a, y0, 1.0)
        self.op("FMA", y, y0, e, y0)
        self.op("FNMA", e, a, y, 1.0)
        self.op("FMA", y, y, e, y)
        self.op("ISNAN", e, y)
        self.op("SEL", y, e, y0, y)
        self.rel(y0, e)
        return y

    def rsqrt(self, a):
        y0 = self.new("TBLRSQ", a)
        h = self.new("MUL", a, 0.5)
        y = self.tmp()
        t = self.tmp()
        self.op("MOV", y, y0)
        for _ in range(3):
            self.op("MUL", t, y, y)
            self.op("FNMA", t, h, t, 1.5)
            self.op("MUL", y, y, t)
        self.op("ISNAN", t, y)
        self.op("SEL", y, t, y0, y)
        self.rel(y0, h, t)
        return y

    def sqrt(self, a):
        r = self.rsqrt(a)
        y = self.new("MUL", a, r)
        z = self.new("CMPEQ", a, 0.0)          # sqrt(0)=0 (0*inf)
        self.op("SEL", y, z, a, y)
        self.op("CMPEQ", z, a, float("inf"))   # sqrt(inf)=inf (inf*0)
        self.op("SEL", y, z, a, y)
        self.rel(r, z)
        return y

    def exp(self, x):
        """exp(x) by Cody-Waite reduction, degree-7 polynomial, LDEXP."""
        xc = self.new("MAX", x, -104.0)
        self.op("MIN", xc, xc, 89.0)
        n = self.new("MUL", xc, 1.4426950408889634)
        self.op("RNE", n, n)
        r = self.new("FNMA", n, 0.693145751953125, xc)          # ln2 hi (exact in 16 bits)
        self.op("FNMA", r, n, 1.4286068203094172e-06, r)       # ln2 lo
        p = self.horner(COEF["exp"], r)
        self.op("LDEXP", p, p, n)
        self.rel(xc, n, r)
        return p

    def log(self, x):
        e = self.new("GETEXP", x)
        m = self.new("GETMANT", x)
        c = self.new("CMPGT", m, 1.4142135381698608)
        h = self.new("MUL", m, 0.5)
        self.op("SEL", m, c, h, m)
        self.op("ADD", e, e, c)
        u = self.new("SUB", m, 1.0)
        p = self.horner(COEF["log1p_div_u"], u)
        self.op("MUL", p, p, u)
        self.op("FMA", p, e, 1.4286068203094172e-06, p)
        self.op("FMA", p, e, 0.693145751953125, p)
        # specials: x==0 -> -inf, x<0 -> nan, x==inf -> inf, nan -> nan
        self.op("CMPEQ", c, x, 0.0)
        self.op("SEL", p, c, float("-inf"), p)
        self.op("CMPGT", c, 0.0, x)
        self.op("SEL", p, c, float("nan"), p)
        self.op("CMPEQ", c, x, float("inf"))
        self.op("SEL", p, c, x, p)
        self.op("ISNAN", c, x)
        self.op("SEL", p, c, x, p)
        self.rel(e, m, c, h, u)
        return p

    def sigmoid(self, x):
        nx = self.new("NEG", x)
        t = self.exp(nx)
        self.op("ADD", t, t, 1.0)
        y = self.rcp(t)
        self.rel(nx, t)
        return y

    def tanh(self, x):
        ax = self.new("ABS", x)
        # large: 1 - 2/(exp(2|x|)+1)
        t2 = self.new("ADD", ax, ax)
        e = self.exp(t2)
        self.op("ADD", e, e, 1.0)
        r = self.rcp(e)
        big = self.new("ADD", r, r)
        self.op("SUB", big, 1.0, big)
        # small: x * P(x^2)
        x2 = self.new("MUL", ax, ax)
        p = self.horner(COEF["tanh_div_x"], x2)
        self.op("MUL", p, p, ax)
        c = self.new("CMPGT", ax, 0.625)
        self.op("SEL", p, c, big, p)
        self.op("COPYSIGN", p, p, x)
        self.rel(ax, t2, e, r, big, x2, c)
        return p

    def erfc_big(self, s):
        """erfc(s) for s >= 1 (s clamped to <= 10): exp(-s^2) * P(1/s)."""
        sc = self.new("MIN", s, 10.0)
        sc2 = self.new("MUL", sc, sc)
        self.op("NEG", sc2, sc2)
        ex = self.exp(sc2)
        inv = self.rcp(sc)
        p = self.horner(COEF["erfc_g"], inv)
        self.op("MUL", p, p, inv)
        self.op("MUL", p, p, ex)
        self.rel(sc, sc2, ex, inv)
        return p

    def erf(self, x):
        ax = self.new("ABS", x)
        x2 = self.new("MUL", ax, ax)
        small = self.horner(COEF["erf_div_x"], x2)
        self.op("MUL", small, small, ax)
        ec = self.erfc_big(ax)
        big = self.new("SUB", 1.0, ec)
        c = self.new("CMPGT", ax, 1.0)
        self.op("SEL", small, c, big, small)
        self.op("COPYSIGN", small, small, x)
        self.rel(ax, x2, ec, big, c)
        return small

    def sincos(self, x, want):
        k = self.new("MUL", x, 0.6366197723675814)
        self.op("RNE", k, k)
        r = self.new("FNMA", k, 1.5707963705062866, x)
        self.op("FNMA", r, k, -4.371139000186241e-08, r)
        r2 = self.new("MUL", r, r)
        s = self.horner(COEF["sin_div_r"], r2)
        self.op("MUL", s, s, r)
        c = self.horner(COEF["cos"], r2)
        # q = k mod 4 (k integer-valued), for cos use k+1
        q = self.new("ADD", k, 1.0) if want == "cos" else self.new("MOV", k)
        t = self.new("MUL", q, 0.25)
        self.op("FLOOR", t, t)
        self.op("FNMA", q, t, 4.0, q)       # q in {0,1,2,3}
        odd = self.tmp()
        self.op("CMPEQ", odd, q, 1.0)
        self.op("CMPEQ", t, q, 3.0)
        self.op("ADD", odd, odd, t)         # q odd -> use cos
        y = self.new("SEL", odd, c, s)
        self.op("CMPGT", t, q, 1.5)         # q in {2,3} -> negate
        neg = self.new("NEG", y)
        self.op("SEL", y, t, neg, y)
        self.rel(k, r, r2, s, c, q, t, odd, neg)
        return y

    def gelu_tanh(self, x):
        # 0.5*x*(1+tanh(u)) == x*sigmoid(2u): no cancellation for x << 0
        x3 = self.new("MUL", x, x)
        self.op("MUL", x3, x3, x)
        u = self.new("FMA", x3, 0.044715, x)
        self.op("MUL", u, u, 1.5957691216057308)   # 2*sqrt(2/pi)
        sg = self.sigmoid(u)
        self.op("MUL", sg, sg, x)
        self.rel(x3, u)
        return sg

    def gelu_erf(self, x):
        # Phi(x) = 0.5*(1+erf(t)) for t >= -1, 0.5*erfc(-t) below (no cancellation)
        t = self.new("MUL", x, 0.7071067811865476)
        e = self.erf(t)
        self.op("ADD", e, e, 1.0)
        nt = self.new("NEG", t)
        ec = self.erfc_big(nt)
        c = self.new("CMPGT", nt, 1.0)
        self.op("SEL", e, c, ec, e)
        self.op("MUL", e, e, x)
        self.op("MUL", e, e, 0.5)
        self.rel(t, nt, ec, c)
        return e

    def softplus(self, x):
        e = self.exp(x)
        a = self.new("ADD", e, 1.0)
        lg = self.log(a)
        c = self.new("CMPGT", x, 20.0)
        self.op("SEL", lg, c, x, lg)
        self.op("CMPGT", c, -15.0, x)
        self.op("SEL", lg, c, e, lg)
        self.rel(e, a, c)
        return lg

    def binary(self, a):
        return a

    # --------------------------------------------------------------- out --
    def words(self):
        return list(self.uops)


# ------------------------------------------------------------- library -----
def elementwise(name, body, need=(0,), out_d=0):
    """Single pass: load needed streams, compute body(P, regs) -> vreg, store to dst."""
    P = Prog(name)
    P.pass_(0)
    regs = {}
    for s in need:
        r = P.tmp()
        P.ld(r, s)
        regs[s] = r
    y = body(P, regs)
    P.st(out_d, y)
    P.endpass()
    P.end()
    return P


def unary(name, fn):
    return elementwise(name, lambda P, r: fn(P, r[0]))


def build_library():
    L = {}
    V = I
    L[V.NPU_V_COPY] = unary("copy", lambda P, x: x)
    L[V.NPU_V_ADD] = elementwise("add", lambda P, r: P.new("FMA", r[1], "imm0", r[0]), (0, 1))
    L[V.NPU_V_SUB] = elementwise("sub", lambda P, r: P.new("SUB", r[0], r[1]), (0, 1))
    L[V.NPU_V_SUBR] = elementwise("subr", lambda P, r: P.new("SUB", r[1], r[0]), (0, 1))
    L[V.NPU_V_MUL] = elementwise("mul", lambda P, r: P.new("MUL", r[0], r[1]), (0, 1))
    L[V.NPU_V_DIV] = elementwise("div", lambda P, r: P.new("MUL", r[0], P.rcp(r[1])), (0, 1))
    L[V.NPU_V_MAX] = elementwise("max", lambda P, r: P.new("MAX", r[0], r[1]), (0, 1))
    L[V.NPU_V_MIN] = elementwise("min", lambda P, r: P.new("MIN", r[0], r[1]), (0, 1))
    L[V.NPU_V_FMA] = elementwise("fma", lambda P, r: P.new("FMA", r[0], r[1], r[2]), (0, 1, 2))
    L[V.NPU_V_AXPBY] = unary("axpby", lambda P, x: P.new("FMA", x, "imm0", "imm1"))
    L[V.NPU_V_EXP] = unary("exp", lambda P, x: P.exp(x))
    L[V.NPU_V_LOG] = unary("log", lambda P, x: P.log(x))
    L[V.NPU_V_SQRT] = unary("sqrt", lambda P, x: P.sqrt(x))
    L[V.NPU_V_RSQRT] = unary("rsqrt", lambda P, x: P.rsqrt(x))
    L[V.NPU_V_RECIP] = unary("recip", lambda P, x: P.rcp(x))
    L[V.NPU_V_TANH] = unary("tanh", lambda P, x: P.tanh(x))
    L[V.NPU_V_SIGMOID] = unary("sigmoid", lambda P, x: P.sigmoid(x))
    L[V.NPU_V_SILU] = unary("silu", lambda P, x: P.new("MUL", x, P.sigmoid(x)))
    L[V.NPU_V_GELU] = unary("gelu", lambda P, x: P.gelu_erf(x))
    L[V.NPU_V_GELU_TANH] = unary("gelu_tanh", lambda P, x: P.gelu_tanh(x))
    L[V.NPU_V_RELU] = unary("relu", lambda P, x: P.new("SEL", P.new("CMPGT", x, 0.0), x, P.new("MUL", x, 0.0)))
    L[V.NPU_V_ABS] = unary("abs", lambda P, x: P.new("ABS", x))
    L[V.NPU_V_NEG] = unary("neg", lambda P, x: P.new("NEG", x))
    L[V.NPU_V_SOFTPLUS] = unary("softplus", lambda P, x: P.softplus(x))
    L[V.NPU_V_SWIGLU] = elementwise("swiglu", lambda P, r: P.new("MUL", P.new("MUL", r[0], P.sigmoid(r[0])), r[1]), (0, 1))
    L[V.NPU_V_GEGLU] = elementwise("geglu", lambda P, r: P.new("MUL", P.gelu_tanh(r[0]), r[1]), (0, 1))
    L[V.NPU_V_POW] = elementwise("pow", lambda P, r: P.exp(P.new("MUL", r[1], P.log(r[0]))), (0, 1))
    L[V.NPU_V_POWS] = unary("pows", lambda P, x: P.exp(P.new("MUL", "imm0", P.log(x))))
    L[V.NPU_V_CMP_GT] = elementwise("cmpgt", lambda P, r: P.new("CMPGT", r[0], r[1]), (0, 1))
    L[V.NPU_V_CMP_EQ] = elementwise("cmpeq", lambda P, r: P.new("CMPEQ", r[0], r[1]), (0, 1))
    L[V.NPU_V_WHERE] = elementwise("where", lambda P, r: P.new("SEL", r[0], r[1], r[2]), (0, 1, 2))
    L[V.NPU_V_SIN] = unary("sin", lambda P, x: P.sincos(x, "sin"))
    L[V.NPU_V_COS] = unary("cos", lambda P, x: P.sincos(x, "cos"))
    L[V.NPU_V_ERF] = unary("erf", lambda P, x: P.erf(x))
    L[V.NPU_V_FLOOR] = unary("floor", lambda P, x: P.new("FLOOR", x))
    L[V.NPU_V_TRUNC] = unary("trunc", lambda P, x: P.new("TRUNC", x))
    L[V.NPU_V_SOFTCAP] = unary("softcap", lambda P, x: P.new("MUL", P.tanh(P.new("MUL", x, P.rcp("imm0"))), "imm0"))

    # ------------------------------------------------------- reductions --
    def reduction(name, kind, init, scale=False, need=(0,), sq=False, dot=False):
        P = Prog(name)
        P.op("SET", "s0", init)
        if kind in ("RARGMAX", "RARGMIN"):
            P.op("SET", "s1", 0.0)
        P.pass_(0)
        x = P.tmp()
        P.ld(x, 0)
        if sq:
            P.op("MUL", x, x, x)
        if dot:
            y = P.tmp()
            P.ld(y, 1)
            P.op("MUL", x, x, y)
        P.op(kind, "s0", x)
        P.endpass()
        out = P.tmp()
        src = "s1" if kind in ("RARGMAX", "RARGMIN") else "s0"
        P.op("MOV", out, src)
        if scale:
            sc = P.tmp()
            c = P.new("CMPEQ", "imm0", 0.0)
            P.op("SEL", sc, c, 1.0, "imm0")
            P.op("MUL", out, out, sc)
        # one-element pass to store the scalar result at column 0
        P.emit(I.NPU_U_PASS, k=3)
        P.st(0, out)
        P.endpass()
        P.end()
        return P

    L[V.NPU_V_RSUM] = reduction("rsum", "RSUM", 0.0, scale=True)
    L[V.NPU_V_RMAX] = reduction("rmax", "RMAX", float("-inf"))
    L[V.NPU_V_RMIN] = reduction("rmin", "RMIN", float("inf"))
    L[V.NPU_V_RARGMAX] = reduction("rargmax", "RARGMAX", float("-inf"))
    L[V.NPU_V_RARGMIN] = reduction("rargmin", "RARGMIN", float("inf"))
    L[V.NPU_V_RSUMSQ] = reduction("rsumsq", "RSUM", 0.0, sq=True)
    L[V.NPU_V_RDOT] = reduction("rdot", "RSUM", 0.0, dot=True)
    L[V.NPU_V_ROWDOT] = reduction("rowdot", "RSUM", 0.0, dot=True)
    L[V.NPU_V_RPROD] = reduction("rprod", "RMUL", 1.0)

    # ---------------------------------------------------- fused row ops --
    def softmax(name, log=False, masked_row=0.0):
        P = Prog(name)

        def logits():
            x = P.tmp()
            P.ld(x, 0)
            P.op("MUL", x, x, "imm0")
            # additive mask from stream 2 (absent stream loads zeros)
            m = P.tmp()
            P.ld(m, 2)
            P.op("ADD", x, x, m)
            # causal: c > r + imm2 (only when imm2 >= 0)
            io = P.new("IOTA")
            lim = P.new("ADD", "row", "imm2")
            P.op("CMPGT", io, io, lim)
            P.op("CMPGT", lim, 0.0, "imm2")    # imm2 < 0 -> disabled
            P.op("SUB", io, io, lim)           # io = mask - disabled  (1-0 or 1-1 / 0-1)
            P.op("CMPGT", io, io, 0.5)
            P.op("SEL", x, io, float("-inf"), x)
            P.rel(m, io, lim)
            return x

        P.op("SET", "s0", float("-inf"))
        P.pass_(0)
        x = logits()
        P.op("RMAX", "s0", x)
        P.rel(x)
        P.endpass()
        # all -inf row: use 0 as the shift so exp() gives 0 not NaN
        P.pass_(0)
        x = logits()
        mx = P.new("MOV", "s0")
        c = P.new("CMPEQ", mx, float("-inf"))
        P.op("SEL", mx, c, 0.0, mx)
        P.op("SUB", x, x, mx)
        e = P.exp(x)
        P.op("RSUM", "s1", e)
        P.rel(x, mx, c, e)
        P.endpass()
        P.pass_(0)
        x = logits()
        mx = P.new("MOV", "s0")
        c = P.new("CMPEQ", mx, float("-inf"))
        P.op("SEL", mx, c, 0.0, mx)
        P.op("SUB", x, x, mx)
        if log:
            ls = P.log(P.new("MOV", "s1"))
            y = P.new("SUB", x, ls)
        else:
            e = P.exp(x)
            inv = P.rcp(P.new("MOV", "s1"))
            y = P.new("MUL", e, inv)
            P.op("SEL", y, c, masked_row, y)
        P.st(0, y)
        P.endpass()
        P.end()
        return P

    L[V.NPU_V_SOFTMAX] = softmax("softmax")
    L[V.NPU_V_LOGSOFTMAX] = softmax("logsoftmax", log=True)
    # PyTorch semantics for fully masked rows (all logits -inf): NaN instead of 0
    L[NPU_V_SOFTMAX_NANROW] = softmax("softmax_nanrow", masked_row=float("nan"))

    def rmsnorm(name, l2=False):
        P = Prog(name)
        P.pass_(0)
        x = P.tmp()
        P.ld(x, 0)
        P.op("MUL", x, x, x)
        P.op("RSUM", "s0", x)
        P.rel(x)
        P.endpass()
        P.pass_(0)
        x = P.tmp()
        P.ld(x, 0)
        ms = P.new("MOV", "s0")
        if l2:
            P.op("ADD", ms, ms, "imm0")
        else:
            P.op("FMA", ms, ms, "imm3", "imm0")
        r = P.rsqrt(ms)
        y = P.new("MUL", x, r)
        if not l2:
            w = P.tmp()
            P.ld(w, 1)
            P.op("ADD", w, w, "imm1")
            P.op("MUL", y, y, w)
        P.st(0, y)
        P.endpass()
        P.end()
        return P

    L[V.NPU_V_RMSNORM] = rmsnorm("rmsnorm")
    L[V.NPU_V_L2NORM] = rmsnorm("l2norm", l2=True)

    P = Prog("layernorm")
    P.pass_(0)
    x = P.tmp(); P.ld(x, 0); P.op("RSUM", "s0", x); P.rel(x)
    P.endpass()
    P.pass_(0)  # variance around the mean (two-pass, stable)
    x = P.tmp(); P.ld(x, 0)
    mu = P.new("MUL", "s0", "imm3")
    P.op("SUB", x, x, mu); P.op("MUL", x, x, x)
    io = P.new("IOTA"); P.op("CMPGT", io, "cols", io)  # valid lanes only (invalid are 0-mu)
    P.op("MUL", x, x, io)
    P.op("RSUM", "s1", x); P.rel(x, mu, io)
    P.endpass()
    P.pass_(0)
    x = P.tmp(); P.ld(x, 0)
    mu = P.new("MUL", "s0", "imm3")
    v = P.new("FMA", "s1", "imm3", "imm0")
    r = P.rsqrt(v)
    P.op("SUB", x, x, mu); P.op("MUL", x, x, r)
    w = P.tmp(); P.ld(w, 1); b = P.tmp(); P.ld(b, 2)
    P.op("FMA", x, x, w, b)
    P.st(0, x)
    P.endpass(); P.end()
    L[V.NPU_V_LAYERNORM] = P

    # Runtime-extension programs (fn ids >= 0x100; not part of the npu_vec_fn
    # enum, the fn slot is informational).  lnstats: per-row statistics with
    # exactly the arithmetic of the layernorm program above:
    #   out0[r] = mean = sum*imm3,  out1[r] (aux stream, dt2) = rsqrt(var*imm3 + imm0)
    # (used for native_layer_norm's mean/rstd outputs).
    P = Prog("lnstats")
    P.pass_(0)
    x = P.tmp(); P.ld(x, 0); P.op("RSUM", "s0", x); P.rel(x)
    P.endpass()
    P.pass_(0)
    x = P.tmp(); P.ld(x, 0)
    mu = P.new("MUL", "s0", "imm3")
    P.op("SUB", x, x, mu); P.op("MUL", x, x, x)
    io = P.new("IOTA"); P.op("CMPGT", io, "cols", io)
    P.op("MUL", x, x, io)
    P.op("RSUM", "s1", x); P.rel(x, mu, io)
    P.endpass()
    mu = P.new("MUL", "s0", "imm3")
    v = P.new("FMA", "s1", "imm3", "imm0")
    r = P.rsqrt(v)
    P.emit(I.NPU_U_PASS, k=3)
    P.st(0, mu)
    P.st(1, r)
    P.endpass(); P.end()
    L[NPU_V_LNSTATS] = P

    P = Prog("rope")
    P.pass_(1)
    x1 = P.tmp(); P.ld(x1, 0)
    x2 = P.tmp(); P.ld(x2, 0, hi=True)
    cs = P.tmp(); P.ld(cs, 1)
    sn = P.tmp(); P.ld(sn, 2)
    y1 = P.new("MUL", x1, cs); P.op("FNMA", y1, x2, sn, y1)
    y2 = P.new("MUL", x2, cs); P.op("FMA", y2, x1, sn, y2)
    P.st(0, y1); P.st(0, y2, hi=True)
    P.endpass(); P.end()
    L[V.NPU_V_ROPE] = P

    def quant(name, prescale):
        P = Prog(name)
        P.pass_(0)
        x = P.tmp(); P.ld(x, 0)
        if prescale:
            w = P.tmp(); P.ld(w, 1); P.op("MUL", x, x, w)
        a = P.new("ABS", x)
        mx = P.new("SEG32MAX", a)
        P.op("MUL", mx, mx, 1.0 / 127.0)
        P.op("RNDDT", mx, mx)       # round to the scale stream's dtype (dt2)
        P.st(1, mx, seg32=True)
        s = P.new("EXPAND32", mx)
        r = P.rcp(s)
        z = P.new("CMPEQ", s, 0.0)
        P.op("SEL", r, z, 0.0, r)
        P.op("MUL", x, x, r)
        P.op("RNE", x, x)
        P.op("MIN", x, x, 127.0)
        P.op("MAX", x, x, -127.0)
        P.st(0, x)
        P.endpass(); P.end()
        return P

    L[V.NPU_V_QUANT_Q8] = quant("quant_q8", False)
    L[0x200 | V.NPU_V_QUANT_Q8] = quant("quant_q8_prescale", True)

    P = Prog("cumsum")
    P.pass_(0)
    x = P.tmp(); P.ld(x, 0)
    P.op("SCAN", x, x, 0, "s0")
    P.st(0, x)
    P.endpass(); P.end()
    L[V.NPU_V_CUMSUM] = P

    P = Prog("rank1")
    P.pass_(0)
    x = P.tmp(); P.ld(x, 0)
    u = P.tmp(); P.ld(u, 1)      # s1 with cs1 = 0: row value broadcast
    v = P.tmp(); P.ld(v, 2)
    P.op("MUL", x, x, "imm0")
    P.op("FMA", x, u, v, x)
    P.st(0, x)
    P.endpass(); P.end()
    L[V.NPU_V_RANK1] = P
    return L


def emit_header(L, path):
    lines = ["/* Generated by sw/ucode/npu_ucode.py -- do not edit. */",
             "#ifndef NPU_UCODE_LIB_H", "#define NPU_UCODE_LIB_H", "#include <stdint.h>", ""]
    names = []
    for fn, P in sorted(L.items()):
        w = P.words()
        lines.append(f"static const uint64_t npu_uprog_{P.name}[{len(w)}] = {{")
        for i in range(0, len(w), 4):
            lines.append("  " + ", ".join(f"0x{x:016x}ull" for x in w[i:i + 4]) + ",")
        lines.append("};")
        names.append((fn, P.name, len(w)))
    lines.append("")
    lines.append("typedef struct { unsigned fn; const char *name; const uint64_t *prog; unsigned len; } npu_uprog_entry_t;")
    lines.append("static const npu_uprog_entry_t npu_uprog_table[] = {")
    for fn, name, n in names:
        lines.append(f"  {{0x{fn:x}, \"{name}\", npu_uprog_{name}, {n}}},")
    lines.append("};")
    lines.append(f"#define NPU_UPROG_TABLE_LEN {len(names)}")
    lines.append(f"#define NPU_V_QUANT_Q8_PRESCALE 0x{0x200 | I.NPU_V_QUANT_Q8:x}")
    lines.append(f"#define NPU_V_LNSTATS 0x{NPU_V_LNSTATS:x}")
    lines.append(f"#define NPU_V_SOFTMAX_NANROW 0x{NPU_V_SOFTMAX_NANROW:x}")
    lines.append("#endif")
    open(path, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    L = build_library()
    out = os.path.join(HERE, "..", "..", "npu", "include", "npu_ucode_lib.h")
    emit_header(L, out)
    for fn, P in sorted(L.items()):
        print(f"{fn:#05x} {P.name:18s} {len(P.uops):3d} uops")
