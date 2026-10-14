# libnpu: NPU runtime + kernel library.
#
#   make                      host emulation (x86-64 / AArch64): links the functional
#                             model (npu/func) behind the npu_rocc.h instruction API
#   make CROSS=riscv64-linux-gnu-   riscv64 Linux: real Xnpu instructions (inline asm in
#                             npu_rocc.h), no functional model
#
# Outputs build[-riscv]/libnpu.a (and libnpu.so on the host).
CROSS ?=
CXX := $(CROSS)$(if $(CROSS),g++,c++)
ROOT := ../..
FUNC := $(ROOT)/npu/func
INC := -I. -I$(ROOT)/npu/include -I$(FUNC)
# -ffp-contract=off keeps the functional model bit-exact (no implicit FMA)
CXXFLAGS ?= -O2 -std=c++17 -fPIC -ffp-contract=off -Wall -Wextra -Wno-unused-parameter
RT_SRC := npu_runtime.cc npu_kernels.cc

ifeq ($(CROSS),)
BUILD ?= build
SRC := $(RT_SRC) npu_host.cc $(FUNC)/npusim.cpp $(FUNC)/npusim_vec.cpp
else
BUILD ?= build-riscv
SRC := $(RT_SRC)
CXXFLAGS += -march=rv64gc
endif
OBJ := $(patsubst %,$(BUILD)/%.o,$(notdir $(SRC)))

all: $(BUILD)/libnpu.a $(if $(CROSS),,$(BUILD)/libnpu.so)

$(BUILD)/%.cc.o: %.cc npu_runtime.h npu_kernels.h npu_host.h npu_rocc.h npu_desc.h $(ROOT)/npu/include/npu_isa.h $(ROOT)/npu/include/npu_ucode_lib.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@
$(BUILD)/%.cpp.o: $(FUNC)/%.cpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@
$(BUILD)/libnpu.a: $(OBJ)
	ar rcs $@ $^
$(BUILD)/libnpu.so: $(OBJ)
	$(CXX) $(CXXFLAGS) -shared -o $@ $^
clean:
	rm -rf build build-riscv
.PHONY: all clean

$(BUILD)/test_libnpu: test_libnpu.cc $(BUILD)/libnpu.a
	$(CXX) $(CXXFLAGS) $(INC) $< $(BUILD)/libnpu.a -o $@
test: $(BUILD)/test_libnpu
	./$(BUILD)/test_libnpu
.PHONY: test
