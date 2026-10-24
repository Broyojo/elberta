# kern_test: libnpu kernel sequences as torch_npu issues them, on deterministic inputs, with output digests.
#   make host                 host emulation (functional model; needs ../build/libnpu.a from `make -C ..`)
#   make                      bare metal (Chipyard env: htif runtime, machine mode, physical addresses)
#   simulator +permissive +loadmem=build/kern_test.riscv +permissive-off build/kern_test.riscv
#   fpga/host/vcu128.py run build/kern_test.riscv
#   make linux                riscv64 Linux user program (static) build/npu_kern_test; /init runs /bin/npu_* at boot
CXX = riscv64-unknown-elf-g++
FLAGS = -O2 -march=rv64gc -mabi=lp64d -mcmodel=medany -DNPU_BAREMETAL -DNPU_TARGET_RISCV -ffp-contract=off \
        -I.. -I../../../npu/include
SRC = kern_test.cc ../npu_runtime.cc ../npu_kernels.cc
all: build/kern_test.riscv
build/kern_test.riscv: $(SRC)
	@mkdir -p build
	$(CXX) $(FLAGS) -std=gnu++17 $(SRC) -o $@ -static -specs=htif.specs -T ../../npu_llm/bm/htif_big.ld -lm
host: $(SRC)
	@mkdir -p build
	c++ -O2 -std=c++17 -ffp-contract=off -I.. -I../../../npu/include -I../../../npu/func kern_test.cc ../build/libnpu.a -o build/kern_test_host
LINUX_CXX ?= $(HOME)/opt/riscv64-lp64d--glibc--stable-2024.05-1/bin/riscv64-linux-g++
linux: $(SRC)
	@mkdir -p build
	$(LINUX_CXX) -O2 -std=gnu++17 -march=rv64gc -ffp-contract=off -DNPU_TARGET_RISCV -I.. -I../../../npu/include $(SRC) \
	  -o build/npu_kern_test -static -pthread
.PHONY: all host linux
