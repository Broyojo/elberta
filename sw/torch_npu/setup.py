"""Build the torch_npu extension (PyTorch PrivateUse1 backend "npu").

Host emulation (x86-64 / AArch64 Linux or macOS): the NPU instructions are
provided by the functional model (npu/func), compiled into the extension.
riscv64 Linux: set NPU_TARGET=riscv to build against the real Xnpu
instructions (sw/libnpu/npu_rocc.h inline asm) without the functional model.

    pip install -e sw/torch_npu --no-build-isolation      # or
    python setup.py build_ext --inplace
"""
import glob
import os
import platform
import sys

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LIBNPU = os.path.join(ROOT, "sw", "libnpu")
FUNC = os.path.join(ROOT, "npu", "func")
INC = os.path.join(ROOT, "npu", "include")

target = os.environ.get("NPU_TARGET", "riscv" if platform.machine() == "riscv64" else "host")
rel = lambda p: os.path.relpath(p, HERE)  # setuptools wants relative source paths
sources = sorted(rel(p) for p in glob.glob(os.path.join(HERE, "csrc", "*.cpp")))
sources += [rel(os.path.join(LIBNPU, f)) for f in ("npu_runtime.cc", "npu_kernels.cc")]
if target == "host":
    sources += [rel(os.path.join(LIBNPU, "npu_host.cc")), rel(os.path.join(FUNC, "npusim.cpp")),
                rel(os.path.join(FUNC, "npusim_vec.cpp"))]

# -ffp-contract=off: the functional model must not fuse multiplies and adds
cxx = ["-O2", "-std=c++20", "-ffp-contract=off", "-Wno-unused-parameter", "-Wno-unused-function"]
ldflags = []
if target == "host" and os.environ.get("NPU_OPENMP", "1") == "1":
    import torch
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if sys.platform == "darwin":
        # Apple clang: compile with libomp's headers but do not link an OpenMP
        # runtime: the __kmpc_* symbols bind at load time (-undefined
        # dynamic_lookup, the default for Python extensions) to the libomp that
        # PyTorch already loaded -- one OpenMP runtime per process.
        omp_inc = next((d for d in ("/opt/homebrew/opt/libomp/include", "/usr/local/opt/libomp/include")
                        if os.path.exists(os.path.join(d, "omp.h"))), None)
        if omp_inc and os.path.exists(os.path.join(torch_lib, "libomp.dylib")):
            cxx += ["-Xpreprocessor", "-fopenmp", "-I" + omp_inc]
            ldflags += ["-Wl,-undefined,dynamic_lookup"]
    else:
        cxx += ["-fopenmp"]
        ldflags += ["-fopenmp"]

ext = CppExtension(
    "torch_npu._C",
    sources,
    include_dirs=[os.path.join(HERE, "csrc"), LIBNPU, INC, FUNC],
    extra_compile_args={"cxx": cxx},
    extra_link_args=ldflags,
)

setup(
    name="torch_npu",
    version="0.1.0",
    description="PyTorch backend for the edge-LLM SoC NPU (host emulation via the functional model)",
    packages=["torch_npu"],
    ext_modules=[ext],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
