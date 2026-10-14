# Static riscv64 Linux builds of the NPU tests (run from the initramfs as /bin/npu_*)
CC = $(HOME)/opt/riscv64-lp64d--glibc--stable-2024.05-1/bin/riscv64-linux-gcc
CFLAGS = -O2 -static -I. -I../../libnpu -I../../../npu/include -I../../baremetal
all: build/npu_gemm build/npu_mlp build/npu_vec
build/npu_%: ../../baremetal/test_%.c common.h
	@mkdir -p build
	$(CC) $(CFLAGS) -include common.h -o $@ $< -lm
