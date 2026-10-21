"""Descriptor builders (mirror of the layouts documented in npu_isa.h)."""
import struct

import numpy as np

from . import isa as I


class Desc:
    def __init__(self, opcode, flags=0, x=0):
        self.s = [0] * I.NPU_DESC_WORDS
        self.s[0] = (opcode & 0xFF) | ((flags & 0xFF) << 8) | ((x & 0xFFFF) << 16)

    def set(self, slot, v):
        self.s[slot] = int(v) & 0xFFFFFFFF
        return self

    def addr(self, slot, a):
        a = int(a)
        self.s[slot] = a & 0xFFFFFFFF
        self.s[slot + 1] = (a >> 32) & 0xFFFFFFFF
        return self

    def f32(self, slot, f):
        self.s[slot] = struct.unpack("<I", struct.pack("<f", float(f)))[0]
        return self

    def indirect(self, slot, preg):
        """Take slot `slot` from P-register `preg` at execution time."""
        self.s[1] |= 1 << slot
        self.s[slot] = preg
        return self

    def bytes(self):
        return struct.pack("<32I", *self.s)


def _p(x):
    if x is None:
        return 0
    if isinstance(x, int):
        return x
    if hasattr(x, "data_ptr"):
        return x.data_ptr()
    return x.ctypes.data


def gemm(M, N, K, A, B, C, dtA, dtB, dtC, lda, ldb, ldc, SA=None, SB=None, dtS=None, ldsa=0, ldsb=0,
         flags=0, batch=1, bsA=0, bsB=0, bsC=0, bsSA=0, bsSB=0, bias=None, alpha=1.0, beta=0.0, bdiv=1, sstride=0):
    dtS = I.NPU_DT_F16 if dtS is None else dtS
    d = Desc(I.NPU_OP_GEMM, flags, dtA | dtB << 4 | dtC << 8 | dtS << 12)
    d.set(2, M).set(3, N).set(4, K).set(5, batch)
    d.addr(6, _p(A)).addr(8, _p(SA)).addr(10, _p(B)).addr(12, _p(SB)).addr(14, _p(C))
    d.set(16, lda).set(17, ldb).set(18, ldc).set(19, ldsa).set(20, ldsb)
    d.set(21, bsA).set(22, bsB).set(23, bsC).set(24, bsSA).set(25, bsSB)
    d.addr(26, _p(bias)).f32(28, alpha).f32(29, beta).set(30, bdiv).set(31, sstride)
    return d


_UPROGS = None


def uprog(fn):
    """numpy array holding the library microprogram for `fn` (kept alive)."""
    global _UPROGS
    if _UPROGS is None:
        import os
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "ucode"))
        import npu_ucode
        lib = npu_ucode.build_library()
        _UPROGS = {}
        for k, P in lib.items():
            w = np.zeros(I.NPU_UPROG_MAX, np.uint64)
            w[:len(P.uops)] = P.uops
            _UPROGS[k] = w
    return _UPROGS[fn]


def vec(fn, rows, cols, src0, dst, dt0, dtD, rs0=0, cs0=1, rsD=0, csD=1, src1=None, dt1=None, rs1=0, cs1=1,
        src2=None, dt2=None, rs2=0, cs2=1, imm0=0.0, imm1=0.0, imm2=0, imm3=0.0, batch=1, bs0=0, bs1=0, bsD=0, bs2=0, prog=None):
    dt1 = I.NPU_DT_F32 if dt1 is None else dt1
    dt2 = I.NPU_DT_F32 if dt2 is None else dt2
    d = Desc(I.NPU_OP_VEC, 0, dt0 | dt1 << 4 | dtD << 8 | dt2 << 12)
    d.set(2, rows).set(3, cols).set(4, fn).set(5, batch)
    d.addr(6, _p(src0)).addr(8, _p(src1)).addr(10, _p(dst)).addr(12, _p(src2))
    d.set(14, rs0).set(15, rs1).set(16, rsD).set(17, rs2)
    d.set(18, cs0).set(19, cs1).set(20, csD).set(21, cs2)
    d.f32(22, imm0).f32(23, imm1).f32(24, imm2)
    d.set(25, bs0).set(26, bs1).set(27, bsD).set(28, bs2).f32(29, imm3)
    d.addr(30, _p(uprog(fn) if prog is None else prog))
    return d


def gather(count, row_bytes, src, idx, dst, idx_dt, src_rs, dst_rs):
    d = Desc(I.NPU_OP_GATHER)
    d.set(2, count).set(3, row_bytes).set(4, idx_dt).addr(6, _p(src)).addr(8, _p(idx)).addr(10, _p(dst))
    d.set(14, src_rs).set(16, dst_rs)
    return d


def copy2d(rows, row_bytes, src, dst, src_rs, dst_rs):
    d = Desc(I.NPU_OP_COPY2D)
    d.set(2, rows).set(3, row_bytes).addr(6, _p(src)).addr(10, _p(dst)).set(14, src_rs).set(16, dst_rs)
    return d


def setr(idx, value):
    return Desc(I.NPU_OP_SETR).set(2, idx).addr(6, value)


def addr_reg(idx, imm):
    return Desc(I.NPU_OP_ADDR).set(2, idx).addr(6, imm)


def storer(idx, dst):
    return Desc(I.NPU_OP_STORER).set(2, idx).addr(6, _p(dst))


def waitr(idx, word, interval=0, max_polls=0):
    """wait until the uint64 at `word` has reached P[idx] (wrap-safe); at most max_polls reads (0 = unbounded)"""
    return Desc(I.NPU_OP_WAITR).set(2, idx).set(3, interval).set(4, max_polls).addr(6, _p(word))


def pack(descs):
    buf = np.frombuffer(b"".join(d.bytes() for d in descs), dtype=np.uint8).copy()
    return buf
