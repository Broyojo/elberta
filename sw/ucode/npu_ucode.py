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


LOG2E = 1.4426950408889634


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
    # row=j (NPU_CAPS_LDOFF): + j x cols elements, the j-th [cols] row after the stream's row
    def ld(self, d, stream, hi=False, row=0):
        self.emit(I.NPU_U_LD, d, stream, fl=int(hi) | (4 if row else 0), k=row or None)
    def st(self, stream, a, hi=False, seg32=False, row=0):
        self.emit(I.NPU_U_ST, stream, a, fl=int(hi) | (2 if seg32 else 0) | (4 if row else 0), k=row or None)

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

    # Fast forms on the EXP2 uop, for consumers that quantise the result to int8 right away (fused *_Q8 programs,
    # decode attention P'): exp error <= ~1 ulp + |x| * 2^-24 relative, reciprocal ~2^-14 (one Newton step).
    def exp_fast(self, x):
        t = self.new("MUL", x, LOG2E)
        self.op("EXP2", t, t)
        return t

    def rcp_fast(self, a):
        y0 = self.new("TBLRCP", a)
        e = self.new("FNMA", a, y0, 1.0)
        y = self.new("FMA", y0, e, y0)
        self.op("ISNAN", e, y)
        self.op("SEL", y, e, y0, y)
        self.rel(y0, e)
        return y

    def sigmoid_fast(self, x):
        t = self.new("MUL", x, -LOG2E)
        self.op("EXP2", t, t)
        self.op("ADD", t, t, 1.0)
        y = self.rcp_fast(t)
        self.rel(t)
        return y

    def gelu_tanh_fast(self, x):
        """0.5 x (1 + tanh(z)) = x * sigmoid(2z), z = sqrt(2/pi) (x + 0.044715 x^3)."""
        x2 = self.new("MUL", x, x)
        self.op("MUL", x2, x2, x)
        self.op("FMA", x2, x2, 0.044715, x)
        self.op("MUL", x2, x2, 2.0 * 0.7978845608028654)
        s = self.sigmoid_fast(x2)
        self.op("MUL", s, s, x)
        self.rel(x2)
        return s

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
        # loop invariants (computed once per row, outside the chunk loops):
        # all -inf row: use 0 as the shift so exp() gives 0 not NaN
        mx = P.new("MOV", "s0")
        c = P.new("CMPEQ", mx, float("-inf"))
        P.op("SEL", mx, c, 0.0, mx)
        P.pass_(0)
        x = logits()
        P.op("SUB", x, x, mx)
        e = P.exp(x)
        P.op("RSUM", "s1", e)
        P.rel(x, e)
        P.endpass()
        if log:
            inv = P.log(P.new("MOV", "s1"))
        else:
            inv = P.rcp(P.new("MOV", "s1"))
        P.pass_(0)
        x = logits()
        P.op("SUB", x, x, mx)
        if log:
            y = P.new("SUB", x, inv)
        else:
            e = P.exp(x)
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
        # loop invariant: r = rsqrt(sumsq*imm3 + imm0) once per row
        ms = P.new("MOV", "s0")
        if l2:
            P.op("ADD", ms, ms, "imm0")
        else:
            P.op("FMA", ms, ms, "imm3", "imm0")
        r = P.rsqrt(ms)
        P.pass_(0)
        x = P.tmp()
        P.ld(x, 0)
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
    mu = P.new("MUL", "s0", "imm3")  # loop invariant
    P.pass_(0)  # variance around the mean (two-pass, stable)
    x = P.tmp(); P.ld(x, 0)
    P.op("SUB", x, x, mu); P.op("MUL", x, x, x)
    io = P.new("IOTA"); P.op("CMPGT", io, "cols", io)  # valid lanes only (invalid are 0-mu)
    P.op("MUL", x, x, io)
    P.op("RSUM", "s1", x); P.rel(x, io)
    P.endpass()
    v = P.new("FMA", "s1", "imm3", "imm0")
    r = P.rsqrt(v)
    P.pass_(0)
    x = P.tmp(); P.ld(x, 0)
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
    mu = P.new("MUL", "s0", "imm3")  # loop invariant
    P.pass_(0)
    x = P.tmp(); P.ld(x, 0)
    P.op("SUB", x, x, mu); P.op("MUL", x, x, x)
    io = P.new("IOTA"); P.op("CMPGT", io, "cols", io)
    P.op("MUL", x, x, io)
    P.op("RSUM", "s1", x); P.rel(x, io)
    P.endpass()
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

    L[V.NPU_V_QUANT_Q8] = _quant_prog("quant_q8", False)
    L[0x200 | V.NPU_V_QUANT_Q8] = _quant_prog("quant_q8_prescale", True)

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
    _llm_programs(L)
    return L



# ------------------------------------------------------------------ npu-llm --
# Programs of the native LLM engine (sw/npu_llm).  Runtime-extension ids
# 0x300..0x3ff; the fn slot is informational.  Fused "*_Q8" variants end in
# exactly the arithmetic of quant_q8 (int8 to out0, fp16/dt2 block scales to
# out1 = the aux stream), so a fused op is bit-identical to op + QUANT_Q8.
LLM_IDS = {
    "NPU_V_RMSNORM_Q8": 0x300,     # rmsnorm (as NPU_V_RMSNORM) then quant_q8
    "NPU_V_SWIGLU_Q8": 0x301,      # cols = 2I: silu(s0[0:I]) * s0[I:2I] (LD hi) then quant_q8
    "NPU_V_SIGMUL": 0x302,         # d = s0 * sigmoid(s1)
    "NPU_V_SIGMUL_Q8": 0x303,      # s0 * sigmoid(s1) then quant_q8
    "NPU_V_QUANT_Q8_ROW": 0x304,   # one scale per row: s = rnd_dt2(amax_row/127) -> out1[r,0]
    "NPU_V_GDN_GATE": 0x305,       # cols = 2H, rows = H: out0 = exp(s1hi*softplus(s0+s1)), out1 = sigmoid(s0hi)
    "NPU_V_GDN_STEP": 0x306,       # fused gated-delta-rule step (see _gdn_step)
    "NPU_V_RMSNORM_GATED": 0x307,  # d = rmsnorm(s0) * s2 * silu(s1)
    "NPU_V_CONV2": 0x308,          # cols = 2C: d = s0*s1 + s0hi*s1hi
    "NPU_V_CONV2_SILU": 0x309,     # cols = 2C: d = silu(s2 + s0*s1 + s0hi*s1hi)
    "NPU_V_GEGLU_Q8": 0x30a,       # cols = 2I: gelu_tanh(s0[0:I]) * s0[I:2I] then quant_q8
    "NPU_V_GEGLU2": 0x30b,         # cols = 2I: gelu_tanh(s0[0:I]) * s0[I:2I] (f32 out, cols/2 wide)
    "NPU_V_SWIGLU2": 0x30c,        # cols = 2I: silu(s0[0:I]) * s0[I:2I]
    "NPU_V_RMSNORM_ADD": 0x30d,    # d = s2 + rmsnorm(s0) * (s1 + imm1)   (post-norm residual add)
    "NPU_V_SCALE_ADD": 0x30e,      # d = (s0 + s2) * imm0 ... see _llm_programs
    "NPU_V_SOFTMAX_WIN": 0x30f,    # softmax(imm0*s0 + s2) masked where c > r + imm2 or c < r + imm1 (sliding window)
    "NPU_V_GDN_DELTA_OUT": 0x310,  # cols = 2Dv: s0 = [u | p], s1 = v, s2 = [beta, kq, ..]: d = [delta | o]
    "NPU_V_DECAY_MASK": 0x311,     # d[r,c] = c <= r ? exp(s0[r] - s1[c]) : 0   (chunked delta rule)
    "NPU_V_TRI_UNIT": 0x312,       # d[r,c] = c < r ? s0*s1 : (c == r ? 1 : 0)   (I + strictly-lower part)
    "NPU_V_GDN_GATE_LOG": 0x313,   # as GDN_GATE but out0 = log-decay -A*softplus(a+dt_bias)
    "NPU_V_SOFTMAX_DEC": 0x314,    # decode attention: softmax(imm0*s0), no mask stream / causal logic
    "NPU_V_SOFTMAX_PQ_DEC": 0x315, # softmax_dec, * s1 (V scale per column), block-32 int8 quant -> out0, scales -> out1
    "NPU_V_GDN_GATE_ROWS_LOG": 0x316,  # one row per token, cols = 2H: d = [log-decay (H) | beta (H)] (s0 = [a | b], s1 = [dt_bias | -A])
    "NPU_V_SOFTMAX_PQ2_DEC": 0x317,    # two-pass decode softmax + P' quant: q from e*s1 (unnormalised), block scales *= 1/sum
    "NPU_V_QUANT_Q4": 0x318,       # as QUANT_Q8 with qmax 7: int4 (out0 dtD = I4, even cols) + block-32 scales
    "NPU_V_QUANT_Q4_ROW": 0x319,   # as QUANT_Q8_ROW with qmax 7 (int4 V cache: one scale per token and head)
    "NPU_V_SOFTMAX_PQ2_CAUSAL": 0x31a,  # SOFTMAX_PQ2_DEC with columns c > r + imm2 masked (P' = 0): speculative verify
    "NPU_V_SOFTMAX_PQ2_WIN": 0x31b,     # the same with c < r + imm1 masked too (sliding-window layers)
    "NPU_V_GDN_GATE_ROWS": 0x31c,  # one row per token, cols = 2H: d = [decay (H) | beta (H)] (GDN_GATE's arithmetic)
    # NPU_CAPS_LDOFF: a depthwise causal conv (kernel 4) over the T new rows of a [3 + T][C] window, one row per
    # sequence: d row t = sum_j s0 row (t + j) * s1 row j (cols = C; CONV2 + CONV2_SILU's arithmetic before the SiLU)
    **{f"NPU_V_CONVT_{t}": 0x31c + t for t in range(1, 9)},
    "NPU_V_DECAY_STEP": 0x325,     # one row (rows = 1): d[c] = c == imm0 ? 1 : s0[c] * s1   (D row i from row i - 1 and g_i)
    "NPU_V_TRI_NEG": 0x326,        # d[r,c] = c < r ? -s0*s1 : 0   (the strictly lower part, negated)
    # the short conv's SiLU applied by its readers instead of a pass of its own (npu-llm's verify step): the same uops
    # as SILU then L2NORM / MUL, so the results are bit-identical
    "NPU_V_L2NORM_SILU": 0x327,    # l2norm(silu(s0))
    "NPU_V_SILU_MUL": 0x328,       # d = silu(s0) * s1
    # cols <= NPU_VCHUNK: L2NORM_SILU in one pass (the row is one chunk: the same reduction tree and uops), the result
    # stored to out0 and out1 (two heads sharing these rows; out1 absent: dropped)
    "NPU_V_L2NORM_SILU2": 0x329,
}


def _quant_prog(name, prescale, qmax=127):
    """Block-32 quantisation to +-qmax with scales rnd_dt2(amax32/qmax) -> out1."""
    P = Prog(name)
    P.pass_(0)
    x = P.tmp(); P.ld(x, 0)
    if prescale:
        w = P.tmp(); P.ld(w, 1); P.op("MUL", x, x, w)
    a = P.new("ABS", x)
    mx = P.new("SEG32MAX", a)
    P.op("MUL", mx, mx, 1.0 / qmax)
    P.op("RNDDT", mx, mx)       # round to the scale stream's dtype (dt2)
    P.st(1, mx, seg32=True)
    s = P.new("EXPAND32", mx)
    r = P.rcp(s)
    z = P.new("CMPEQ", s, 0.0)
    P.op("SEL", r, z, 0.0, r)
    P.op("MUL", x, x, r)
    P.op("RNE", x, x)
    P.op("MIN", x, x, float(qmax))
    P.op("MAX", x, x, -float(qmax))
    P.st(0, x)
    P.endpass(); P.end()
    return P


def _quant_tail(P, x, nonneg=False):
    """Block-32 int8 quantisation of vreg x (identical uop sequence to quant_q8).  nonneg: x >= 0 (softmax P'),
    so no ABS and no +-127 clamp (x * 127/amax <= 127.5 and the int8 store saturates)."""
    a = x if nonneg else P.new("ABS", x)
    mx = P.new("SEG32MAX", a)
    P.op("MUL", mx, mx, 1.0 / 127.0)
    P.op("RNDDT", mx, mx)
    P.st(1, mx, seg32=True)
    s = P.new("EXPAND32", mx)
    r = P.rcp_fast(s) if nonneg else P.rcp(s)  # (P': 2^-14 reciprocal is far below the int8 step)
    z = P.new("CMPEQ", s, 0.0)
    P.op("SEL", r, z, 0.0, r)
    P.op("MUL", x, x, r)
    P.op("RNE", x, x)
    if not nonneg:
        P.op("MIN", x, x, 127.0)
        P.op("MAX", x, x, -127.0)
    P.st(0, x)
    P.rel(*([] if nonneg else [a]), mx, s, r, z)


def _llm_programs(L):
    ID = LLM_IDS

    def rmsnorm_body(P, quant, add_res=False):
        P.pass_(0)
        x = P.tmp(); P.ld(x, 0); P.op("MUL", x, x, x); P.op("RSUM", "s0", x); P.rel(x)
        P.endpass()
        ms = P.new("MOV", "s0")        # loop invariant
        P.op("FMA", ms, ms, "imm3", "imm0")
        r = P.rsqrt(ms)
        P.pass_(0)
        x = P.tmp(); P.ld(x, 0)
        y = P.new("MUL", x, r)
        w = P.tmp(); P.ld(w, 1); P.op("ADD", w, w, "imm1"); P.op("MUL", y, y, w)
        if quant:
            _quant_tail(P, y)
        else:
            if add_res:
                rr = P.tmp(); P.ld(rr, 2); P.op("ADD", y, rr, y); P.rel(rr)
            P.st(0, y)
        P.rel(x, y, w)
        P.endpass(); P.end()
        return P

    L[ID["NPU_V_RMSNORM_Q8"]] = rmsnorm_body(Prog("rmsnorm_q8"), True)
    L[ID["NPU_V_RMSNORM_ADD"]] = rmsnorm_body(Prog("rmsnorm_add"), False, add_res=True)

    def glu(name, act, quant):
        P = Prog(name)
        P.pass_(1)
        g = P.tmp(); P.ld(g, 0)
        u = P.tmp(); P.ld(u, 0, hi=True)
        if act == "silu":
            sg = P.sigmoid_fast(g) if quant else P.sigmoid(g)
            y = P.new("MUL", P.new("MUL", g, sg), u)              # == library swiglu (exact when not quantised)
        else:
            y = P.new("MUL", P.gelu_tanh_fast(g) if quant else P.gelu_tanh(g), u)  # == library geglu
        if quant:
            _quant_tail(P, y)
        else:
            P.st(0, y)
        P.endpass(); P.end()
        return P

    L[ID["NPU_V_SWIGLU_Q8"]] = glu("swiglu_q8", "silu", True)
    L[ID["NPU_V_SWIGLU2"]] = glu("swiglu2", "silu", False)
    L[ID["NPU_V_GEGLU_Q8"]] = glu("geglu_q8", "gelu", True)
    L[ID["NPU_V_GEGLU2"]] = glu("geglu2", "gelu", False)

    def sigmul(name, quant):
        P = Prog(name)
        P.pass_(0)
        x = P.tmp(); P.ld(x, 0)
        g = P.tmp(); P.ld(g, 1)
        y = P.new("MUL", x, P.sigmoid_fast(g) if quant else P.sigmoid(g))
        if quant:
            _quant_tail(P, y)
        else:
            P.st(0, y)
        P.endpass(); P.end()
        return P

    L[ID["NPU_V_SIGMUL"]] = sigmul("sigmul", False)
    L[ID["NPU_V_SIGMUL_Q8"]] = sigmul("sigmul_q8", True)

    # per-row quantisation (V cache: one scale per token and head), int8 (qmax 127) or int4 (qmax 7)
    def quant_row(name, qmax):
        P = Prog(name)
        P.op("SET", "s0", 0.0)
        P.pass_(0)
        x = P.tmp(); P.ld(x, 0); a = P.new("ABS", x); P.op("RMAX", "s0", a); P.rel(x, a)
        P.endpass()
        mx = P.new("MOV", "s0")
        P.op("MUL", mx, mx, 1.0 / qmax)
        P.op("RNDDT", mx, mx)
        r = P.rcp(mx)
        z = P.new("CMPEQ", mx, 0.0)
        P.op("SEL", r, z, 0.0, r)
        P.emit(I.NPU_U_PASS, k=3)
        P.st(1, mx)
        P.endpass()
        P.pass_(0)
        x = P.tmp(); P.ld(x, 0)
        P.op("MUL", x, x, r); P.op("RNE", x, x); P.op("MIN", x, x, float(qmax)); P.op("MAX", x, x, -float(qmax))
        P.st(0, x)
        P.endpass(); P.end()
        return P
    L[ID["NPU_V_QUANT_Q8_ROW"]] = quant_row("quant_q8_row", 127)
    L[ID["NPU_V_QUANT_Q4_ROW"]] = quant_row("quant_q4_row", 7)
    L[ID["NPU_V_QUANT_Q4"]] = _quant_prog("quant_q4", False, 7)

    # Gated DeltaNet gates, one row per head, cols = 2*H (so LD hi reaches the
    # second half): s0 = [a_0..a_{H-1} | b_0..b_{H-1}] (projection row, rs0 = 4),
    # s1 = [dt_bias | -exp(A_log)] (rs1 = 4).  out0 = decay = exp(-A*softplus(a+dt_bias)),
    # out1 (aux) = beta = sigmoid(b).
    P = Prog("gdn_gate")
    P.emit(I.NPU_U_PASS, k=3)
    a = P.tmp(); P.ld(a, 0)
    b = P.tmp(); P.ld(b, 0, hi=True)
    dtb = P.tmp(); P.ld(dtb, 1)
    na = P.tmp(); P.ld(na, 1, hi=True)
    P.op("ADD", a, a, dtb)
    sp = P.softplus(a)
    P.op("MUL", sp, na, sp)
    g = P.exp(sp)
    P.st(0, g)
    beta = P.sigmoid(b)
    P.st(1, beta)
    P.endpass(); P.end()
    L[ID["NPU_V_GDN_GATE"]] = P

    # Fused gated-delta-rule recurrence step for one token (Qwen3.5 / Qwen3-Next
    # linear attention).  batch = heads, rows = v-dim index r, cols = 2*(Dk+1),
    # single PASS-1 chunk (requires Dk+1 <= 256):
    #   s0 (state, rs0=(Dk+1)*4):  lanes [0 | S_r[0..Dk)]   (lane 0 = pad, kept 0)
    #   s1 (pack, rs1=0):          lanes [g | k[0..Dk)],  hi: [beta | q[0..Dk)]
    #   s2 (cs2=0, rs2=4):         v_r (all lanes); out1 = same address <- o_r
    #   m = S_r.k ; delta = beta*(v_r - g*m) ; S_r' = g*S_r + delta*k ; o_r = imm0 * S_r'.q
    # dst (out0) = new state row (may alias s0).
    P = Prog("gdn_step")
    P.pass_(1)
    x = P.tmp(); P.ld(x, 0)
    kv = P.tmp(); P.ld(kv, 1)
    qv = P.tmp(); P.ld(qv, 1, hi=True)
    P.op("SET", "s3", kv)
    P.op("SET", "s4", qv)
    io = P.new("IOTA")
    P.op("CMPGT", io, io, 0.5)
    P.op("MUL", kv, kv, io)
    P.op("MUL", qv, qv, io)
    t = P.new("MUL", x, kv)
    P.op("RSUM", "s0", t)
    vr = P.tmp(); P.ld(vr, 2)
    P.op("FNMA", vr, "s0", "s3", vr)
    P.op("MUL", vr, vr, "s4")
    P.op("MUL", x, x, "s3")
    P.op("FMA", x, kv, vr, x)
    P.st(0, x)
    P.op("MUL", t, x, qv)
    P.op("RSUM", "s1", t)
    P.endpass()
    o = P.new("MOV", "s1")
    P.op("MUL", o, o, "imm0")
    P.emit(I.NPU_U_PASS, k=3)
    P.st(1, o)
    P.endpass(); P.end()
    L[ID["NPU_V_GDN_STEP"]] = P

    # gated RMSNorm of the DeltaNet output: d = s0*rsqrt(mean(s0^2)+imm0) * s2 * silu(s1)
    P = Prog("rmsnorm_gated")
    P.pass_(0)
    x = P.tmp(); P.ld(x, 0); P.op("MUL", x, x, x); P.op("RSUM", "s0", x); P.rel(x)
    P.endpass()
    ms = P.new("MOV", "s0")            # loop invariant
    P.op("FMA", ms, ms, "imm3", "imm0")
    r = P.rsqrt(ms)
    P.pass_(0)
    x = P.tmp(); P.ld(x, 0)
    y = P.new("MUL", x, r)
    w = P.tmp(); P.ld(w, 2); P.op("MUL", y, w, y)
    z = P.tmp(); P.ld(z, 1)
    sz = P.new("MUL", z, P.sigmoid(z))
    P.op("MUL", y, y, sz)
    P.st(0, y)
    P.endpass(); P.end()
    L[ID["NPU_V_RMSNORM_GATED"]] = P

    # depthwise causal conv (kernel 4) as two descriptors over a row window
    # (cols = 2C so that LD hi reads the next row / next tap)
    P = Prog("conv2")
    P.pass_(1)
    x0 = P.tmp(); P.ld(x0, 0)
    x1 = P.tmp(); P.ld(x1, 0, hi=True)
    w0 = P.tmp(); P.ld(w0, 1)
    w1 = P.tmp(); P.ld(w1, 1, hi=True)
    y = P.new("MUL", x0, w0)
    P.op("FMA", y, x1, w1, y)
    P.st(0, y)
    P.endpass(); P.end()
    L[ID["NPU_V_CONV2"]] = P

    P = Prog("conv2_silu")
    P.pass_(1)
    x0 = P.tmp(); P.ld(x0, 0)
    x1 = P.tmp(); P.ld(x1, 0, hi=True)
    w0 = P.tmp(); P.ld(w0, 1)
    w1 = P.tmp(); P.ld(w1, 1, hi=True)
    y = P.tmp(); P.ld(y, 2)
    P.op("FMA", y, x0, w0, y)
    P.op("FMA", y, x1, w1, y)
    s = P.sigmoid(y)
    P.op("MUL", y, y, s)
    P.st(0, y)
    P.endpass(); P.end()
    L[ID["NPU_V_CONV2_SILU"]] = P

    # the conv of T rows in one pass (NPU_CAPS_LDOFF): the 3 + T window rows and 4 weight rows read once per sequence
    # (CONV2 + CONV2_SILU read 4 window rows and the 4 weight rows per output row); the same fma order, then the
    # library SILU (x * sigmoid(x), as CONV2_SILU) in place
    for T in range(1, 9):
        P = Prog(f"convt_{T}")
        P.pass_(0)
        w = [P.tmp() for _ in range(4)]
        for j in range(4):
            P.ld(w[j], 1, row=j)
        x = [P.tmp() for _ in range(3)]
        for j in range(3):
            P.ld(x[j], 0, row=j)
        for t in range(T):
            x.append(P.tmp()); P.ld(x[-1], 0, row=t + 3)
            y = P.new("MUL", x[0], w[0])
            for j in range(1, 4):
                P.op("FMA", y, x[j], w[j], y)
            P.st(0, y, row=t)
            P.rel(y, x.pop(0))
        P.endpass(); P.end()
        L[ID[f"NPU_V_CONVT_{T}"]] = P

    # d = (s0 + s2) * imm0 + imm1 * s1   (Gemma: scaled residual / embedding scale helpers)
    P = Prog("scale_add")
    P.pass_(0)
    x = P.tmp(); P.ld(x, 0)
    y = P.tmp(); P.ld(y, 2)
    P.op("ADD", x, x, y)
    P.op("MUL", x, x, "imm0")
    z = P.tmp(); P.ld(z, 1)
    P.op("FMA", x, z, "imm1", x)
    P.st(0, x)
    P.endpass(); P.end()
    L[ID["NPU_V_SCALE_ADD"]] = P

    # sliding-window softmax: like the library softmax, columns outside
    # [r + imm1, r + imm2] are masked (-inf); rows with no valid column give 0
    P = Prog("softmax_win")

    def win_logits():
        x = P.tmp(); P.ld(x, 0)
        P.op("MUL", x, x, "imm0")
        m = P.tmp(); P.ld(m, 2)
        P.op("ADD", x, x, m)
        io = P.new("IOTA")
        hi = P.new("ADD", "row", "imm2")
        lo = P.new("ADD", "row", "imm1")
        P.op("CMPGT", hi, io, hi)        # c > r + imm2
        P.op("CMPGT", lo, lo, io)        # c < r + imm1
        P.op("ADD", hi, hi, lo)
        P.op("CMPGT", hi, hi, 0.5)
        P.op("SEL", x, hi, float("-inf"), x)
        P.rel(m, io, hi, lo)
        return x

    P.op("SET", "s0", float("-inf"))
    P.pass_(0)
    x = win_logits(); P.op("RMAX", "s0", x); P.rel(x)
    P.endpass()
    mx = P.new("MOV", "s0")            # loop invariants
    c = P.new("CMPEQ", mx, float("-inf"))
    P.op("SEL", mx, c, 0.0, mx)
    P.pass_(0)
    x = win_logits()
    P.op("SUB", x, x, mx)
    e = P.exp(x)
    P.op("RSUM", "s1", e)
    P.rel(x, e)
    P.endpass()
    inv = P.rcp(P.new("MOV", "s1"))
    P.pass_(0)
    x = win_logits()
    P.op("SUB", x, x, mx)
    e = P.exp(x)
    y = P.new("MUL", e, inv)
    P.op("SEL", y, c, 0.0, y)
    P.st(0, y)
    P.endpass(); P.end()
    L[ID["NPU_V_SOFTMAX_WIN"]] = P

    # Gated-DeltaNet output stage for the MXU mapping (one row per head):
    #   s0 row = [u | p] (u = (gS)^T k, p = (gS)^T q from one FP32 GEMM), s1 = v,
    #   s2 = per-head scalars [beta, k.q] (cs2 = 1, read through an 8-lane pass)
    #   delta = beta*(v - u) -> d[0:Dv];  o = imm0*(p + (k.q)*delta) -> d[Dv:2Dv]
    P = Prog("gdn_delta_out")
    P.emit(I.NPU_U_PASS, k=2)
    x = P.tmp(); P.ld(x, 2)
    P.op("SET", "s3", x)
    io = P.new("IOTA")
    P.op("CMPEQ", io, io, 1.0)
    P.op("MUL", io, io, x)
    P.op("RSUM", "s4", io)
    P.rel(x, io)
    P.endpass()
    P.pass_(1)
    u = P.tmp(); P.ld(u, 0)
    pp = P.tmp(); P.ld(pp, 0, hi=True)
    v = P.tmp(); P.ld(v, 1)
    P.op("SUB", v, v, u)
    P.op("MUL", v, v, "s3")
    P.st(0, v)
    P.op("FMA", pp, v, "s4", pp)
    P.op("MUL", pp, pp, "imm0")
    P.st(0, pp, hi=True)
    P.endpass(); P.end()
    L[ID["NPU_V_GDN_DELTA_OUT"]] = P

    # decay mask of the chunked gated delta rule: s0 = cumulative log-decay
    # per row (cs0 = 0, rs0 = 4), s1 = the same vector along columns (rs1 = 0)
    P = Prog("decay_mask")
    P.pass_(0)
    a = P.tmp(); P.ld(a, 0)
    b = P.tmp(); P.ld(b, 1)
    P.op("SUB", a, a, b)
    io = P.new("IOTA")
    m = P.new("CMPGT", io, "row")      # c > r -> 0
    P.op("MIN", a, a, 0.0)             # masked entries may be positive: keep exp finite
    e = P.exp(a)
    P.op("SEL", e, m, 0.0, e)
    P.st(0, e)
    P.endpass(); P.end()
    L[ID["NPU_V_DECAY_MASK"]] = P

    P = Prog("tri_unit")
    P.pass_(0)
    a = P.tmp(); P.ld(a, 0)
    b = P.tmp(); P.ld(b, 1)
    P.op("MUL", a, a, b)
    io = P.new("IOTA")
    lt = P.new("CMPGT", "row", io)    # c < r
    eq = P.new("CMPEQ", io, "row")
    P.op("SEL", a, lt, a, 0.0)
    P.op("SEL", a, eq, 1.0, a)
    P.st(0, a)
    P.endpass(); P.end()
    L[ID["NPU_V_TRI_UNIT"]] = P

    # the chunk's decay mask by recurrence: D[i, j] = D[i - 1, j] g_i, D[i, i] = 1 (no exp per element; one row per pair
    # costs its uops one after another, so seven uops instead of decay_mask's ~20)
    P = Prog("decay_step")
    P.pass_(0)
    a = P.tmp(); P.ld(a, 0)
    b = P.tmp(); P.ld(b, 1)
    P.op("MUL", a, a, b)
    io = P.new("IOTA")
    eq = P.new("CMPEQ", io, "imm0")
    P.op("SEL", a, eq, 1.0, a)
    P.st(0, a)
    P.endpass(); P.end()
    L[ID["NPU_V_DECAY_STEP"]] = P

    P = Prog("tri_neg")
    P.pass_(0)
    a = P.tmp(); P.ld(a, 0)
    b = P.tmp(); P.ld(b, 1)
    P.op("MUL", a, a, b)
    P.op("NEG", a, a)
    io = P.new("IOTA")
    lt = P.new("CMPGT", "row", io)    # c < r
    P.op("SEL", a, lt, a, 0.0)
    P.st(0, a)
    P.endpass(); P.end()
    L[ID["NPU_V_TRI_NEG"]] = P

    def silu(P, x):  # in place: x = x * sigmoid(x) (the library SILU's uops)
        s = P.sigmoid(x)
        P.op("MUL", x, x, s)
        P.rel(s)

    # L2NORM's two passes, each on silu(s0)
    P = Prog("l2norm_silu")
    P.pass_(0)
    x = P.tmp()
    P.ld(x, 0)
    silu(P, x)
    P.op("MUL", x, x, x)
    P.op("RSUM", "s0", x)
    P.rel(x)
    P.endpass()
    ms = P.new("MOV", "s0")
    P.op("ADD", ms, ms, "imm0")
    r = P.rsqrt(ms)
    P.pass_(0)
    x = P.tmp()
    P.ld(x, 0)
    silu(P, x)
    y = P.new("MUL", x, r)
    P.st(0, y)
    P.endpass()
    P.end()
    L[ID["NPU_V_L2NORM_SILU"]] = P

    P = Prog("l2norm_silu2")
    P.pass_(0)
    x = P.tmp()
    P.ld(x, 0)
    silu(P, x)
    q = P.new("MUL", x, x)
    P.op("RSUM", "s0", q)
    P.rel(q)
    ms = P.new("MOV", "s0")
    P.op("ADD", ms, ms, "imm0")
    r = P.rsqrt(ms)
    y = P.new("MUL", x, r)
    P.st(0, y)
    P.st(1, y)
    P.endpass()
    P.end()
    L[ID["NPU_V_L2NORM_SILU2"]] = P

    P = Prog("silu_mul")
    P.pass_(0)
    x = P.tmp(); P.ld(x, 0)
    b = P.tmp(); P.ld(b, 1)
    silu(P, x)
    y = P.new("MUL", x, b)
    P.st(0, y)
    P.endpass(); P.end()
    L[ID["NPU_V_SILU_MUL"]] = P

    P = Prog("gdn_gate_log")
    P.emit(I.NPU_U_PASS, k=3)
    a = P.tmp(); P.ld(a, 0)
    b = P.tmp(); P.ld(b, 0, hi=True)
    dtb = P.tmp(); P.ld(dtb, 1)
    na = P.tmp(); P.ld(na, 1, hi=True)
    P.op("ADD", a, a, dtb)
    sp = P.softplus(a)
    P.op("MUL", sp, na, sp)
    P.st(0, sp)
    beta = P.sigmoid(b)
    P.st(1, beta)
    P.endpass(); P.end()
    L[ID["NPU_V_GDN_GATE_LOG"]] = P

    # Decode-attention softmax (one query row attends to every cached key: no
    # mask stream, no causal / window logic).  Max shift and 1/sum are row
    # invariants computed once; z = fma(x, imm0, -max) is fused.
    def softmax_dec(name, pq):
        P = Prog(name)
        P.op("SET", "s0", float("-inf"))
        P.pass_(0)
        x = P.tmp(); P.ld(x, 0)
        P.op("MUL", x, x, "imm0")
        P.op("RMAX", "s0", x)
        P.rel(x)
        P.endpass()
        nm = P.new("NEG", "s0")
        P.pass_(0)
        x = P.tmp(); P.ld(x, 0)
        P.op("FMA", x, x, "imm0", nm)
        e = P.exp(x)
        P.op("RSUM", "s1", e)
        P.rel(x, e)
        P.endpass()
        inv = P.rcp(P.new("MOV", "s1"))
        P.pass_(0)
        x = P.tmp(); P.ld(x, 0)
        P.op("FMA", x, x, "imm0", nm)
        e = P.exp(x)
        y = P.new("MUL", e, inv)
        if pq:   # P' = P * v_scale[column], quantised in blocks of 32 columns (as QUANT_Q8_PRESCALE)
            vs = P.tmp(); P.ld(vs, 1)
            P.op("MUL", y, y, vs)
            _quant_tail(P, y)
        else:
            P.st(0, y)
        P.endpass(); P.end()
        return P

    # gates with all heads of a token in one row (same per-element arithmetic as gdn_gate_log)
    P = Prog("gdn_gate_rows_log")
    P.pass_(1)
    a = P.tmp(); P.ld(a, 0)
    b = P.tmp(); P.ld(b, 0, hi=True)
    dtb = P.tmp(); P.ld(dtb, 1)
    na = P.tmp(); P.ld(na, 1, hi=True)
    P.op("ADD", a, a, dtb)
    sp = P.softplus(a)
    P.op("MUL", sp, na, sp)
    P.st(0, sp)
    beta = P.sigmoid(b)
    P.st(0, beta, hi=True)
    P.endpass(); P.end()
    L[ID["NPU_V_GDN_GATE_ROWS_LOG"]] = P

    # the same with decay = exp(.) instead of its log: per element exactly gdn_gate's uops, but all heads of a token
    # in one row (gdn_gate runs one single-lane row per head: a chain of ~60 dependent uops per head, latency-bound)
    P = Prog("gdn_gate_rows")
    P.pass_(1)
    a = P.tmp(); P.ld(a, 0)
    b = P.tmp(); P.ld(b, 0, hi=True)
    dtb = P.tmp(); P.ld(dtb, 1)
    na = P.tmp(); P.ld(na, 1, hi=True)
    P.op("ADD", a, a, dtb)
    sp = P.softplus(a)
    P.op("MUL", sp, na, sp)
    g = P.exp(sp)
    P.st(0, g)
    beta = P.sigmoid(b)
    P.st(0, beta, hi=True)
    P.endpass(); P.end()
    L[ID["NPU_V_GDN_GATE_ROWS"]] = P

    # Two-pass decode softmax with fused P' quantisation.  The int8 values of a
    # block of P' = (e/sum)*v_scale do not depend on 1/sum, so pass 2 quantises
    # y = e*v_scale directly (quant_q8 arithmetic, fp16 block scales of y) while it
    # accumulates sum(e); a short pass over the ceil(cols/32) scales then
    # multiplies them by 1/sum (rounded to dt2).  No second exp pass.
    # EXP2 form: imm0 > 0 (attention scale), so max(imm0*x) = imm0*max(x) (monotone rounding) and pass 1 is a
    # bare max; pass 2 computes e = 2^((imm0*x - max) * log2 e) with one FMA + EXP2, and P' >= 0 skips the
    # ABS / clamp of the quantiser.
    P = Prog("softmax_pq2_dec")
    P.op("SET", "s0", float("-inf"))
    P.pass_(0)
    x = P.tmp(); P.ld(x, 0)
    P.op("RMAX", "s0", x)
    P.rel(x)
    P.endpass()
    nm = P.new("MOV", "s0")
    P.op("MUL", nm, nm, "imm0")
    P.op("MUL", nm, nm, -LOG2E)
    k = P.new("MOV", "imm0")
    P.op("MUL", k, k, LOG2E)
    P.pass_(0)
    e = P.tmp(); P.ld(e, 0)
    P.op("FMA", e, e, k, nm)
    P.op("EXP2", e, e)
    P.op("RSUM", "s1", e)
    vs = P.tmp(); P.ld(vs, 1)
    P.op("MUL", e, e, vs)
    _quant_tail(P, e, nonneg=True)
    P.rel(vs)
    P.endpass()
    inv = P.rcp(P.new("MOV", "s1"))
    P.emit(I.NPU_U_PASS, k=2)
    P.emit(I.NPU_U_WFENCE)  # pass 3 reads back the block scales pass 2 stored through out1 (= stream 2)
    sc = P.tmp(); P.ld(sc, 2)
    P.op("MUL", sc, sc, inv)
    P.op("RNDDT", sc, sc)
    P.st(1, sc)
    P.endpass(); P.end()
    L[ID["NPU_V_SOFTMAX_PQ2_DEC"]] = P

    # The same with a causal mask (row r of a speculative verify attends to columns c <= r + imm2, imm2 = the
    # position of row 0): masked columns are -inf for the max and exactly 0 after EXP2, so a row's P' and block
    # scales equal SOFTMAX_PQ2_DEC's over its own length, followed by zeros (blocks wholly past it get scale 0).
    # One P.V GEMM over the longest row then gives every row the decode step's result bit for bit.
    def softmax_pq2_masked(name, window):
        P = Prog(name)

        def mask(P):  # 1 where c > r + imm2 (or, with window, c < r + imm1)
            io = P.new("IOTA")
            hi = P.new("ADD", "row", "imm2")
            if window:
                lo = P.new("ADD", "row", "imm1")
                P.op("CMPGT", hi, io, hi)
                P.op("CMPGT", lo, lo, io)
                P.op("ADD", hi, hi, lo)
                P.op("CMPGT", io, hi, 0.5)
                P.rel(hi, lo)
            else:
                P.op("CMPGT", io, io, hi)
                P.rel(hi)
            return io

        P.op("SET", "s0", float("-inf"))
        P.pass_(0)
        x = P.tmp(); P.ld(x, 0)
        m = mask(P)
        P.op("SEL", x, m, float("-inf"), x)
        P.op("RMAX", "s0", x)
        P.rel(x, m)
        P.endpass()
        nm = P.new("MOV", "s0")
        P.op("MUL", nm, nm, "imm0")
        P.op("MUL", nm, nm, -LOG2E)
        k = P.new("MOV", "imm0")
        P.op("MUL", k, k, LOG2E)
        P.pass_(0)
        e = P.tmp(); P.ld(e, 0)
        m = mask(P)
        P.op("SEL", e, m, 0.0, e)            # finite input to EXP2; the result is zeroed below
        P.op("FMA", e, e, k, nm)
        P.op("EXP2", e, e)
        P.op("SEL", e, m, 0.0, e)
        P.op("RSUM", "s1", e)
        vs = P.tmp(); P.ld(vs, 1)
        P.op("MUL", e, e, vs)
        _quant_tail(P, e, nonneg=True)
        P.rel(vs, m)
        P.endpass()
        inv = P.rcp(P.new("MOV", "s1"))
        P.emit(I.NPU_U_PASS, k=2)
        P.emit(I.NPU_U_WFENCE)
        sc = P.tmp(); P.ld(sc, 2)
        P.op("MUL", sc, sc, inv)
        P.op("RNDDT", sc, sc)
        P.st(1, sc)
        P.endpass(); P.end()
        return P

    L[ID["NPU_V_SOFTMAX_PQ2_CAUSAL"]] = softmax_pq2_masked("softmax_pq2_causal", False)
    # rows whose window holds no column are not supported (every verify / prefill row keeps its own position)
    L[ID["NPU_V_SOFTMAX_PQ2_WIN"]] = softmax_pq2_masked("softmax_pq2_win", True)

    L[ID["NPU_V_SOFTMAX_DEC"]] = softmax_dec("softmax_dec", False)
    L[ID["NPU_V_SOFTMAX_PQ_DEC"]] = softmax_dec("softmax_pq_dec", True)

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
    for name, fid in LLM_IDS.items():
        lines.append(f"#define {name} 0x{fid:x}")
    lines.append("#endif")
    open(path, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    L = build_library()
    out = os.path.join(HERE, "..", "..", "npu", "include", "npu_ucode_lib.h")
    emit_header(L, out)
    for fn, P in sorted(L.items()):
        print(f"{fn:#05x} {P.name:18s} {len(P.uops):3d} uops")
