"""ctypes binding to the functional model (host-emulation: identity memory)."""
import ctypes
import os

from .desc import pack

_LIB = os.environ.get("NPUSIM_LIB", os.path.join(os.path.dirname(__file__), "..", "..", "..", "npu", "func", "build", "libnpusim.so"))


class Sim:
    def __init__(self, lib=_LIB):
        self.lib = ctypes.CDLL(os.path.abspath(lib))
        L = self.lib
        L.npusim_new.restype = ctypes.c_void_p
        L.npusim_exec.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong]
        L.npusim_setr.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_ulonglong]
        L.npusim_getr.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        L.npusim_getr.restype = ctypes.c_ulonglong
        L.npusim_perf.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        L.npusim_perf.restype = ctypes.c_ulonglong
        L.npusim_error.argtypes = [ctypes.c_void_p]
        L.npusim_error.restype = ctypes.c_ulonglong
        L.npusim_free.argtypes = [ctypes.c_void_p]
        L.npusim_perf_reset.argtypes = [ctypes.c_void_p]
        L.npusim_set_abuf.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        self.h = L.npusim_new()

    def run(self, *descs):
        buf = pack(descs)
        self.lib.npusim_exec(self.h, buf.ctypes.data, len(descs))
        err = self.lib.npusim_error(self.h)
        if err:
            raise RuntimeError(f"npu error {err:#x}")

    def setr(self, i, v):
        self.lib.npusim_setr(self.h, i, v)

    def set_abuf(self, nbytes):
        """Model an NPU whose A buffer holds `nbytes` per row (a power of two, NpuParams.abufBytes)."""
        self.lib.npusim_set_abuf(self.h, nbytes)

    def getr(self, i):
        return self.lib.npusim_getr(self.h, i)

    def perf(self, i):
        return self.lib.npusim_perf(self.h, i)

    def __del__(self):
        try:
            self.lib.npusim_free(self.h)
        except Exception:
            pass
