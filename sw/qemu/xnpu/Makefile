# libxnpu.a: NPU functional model (npu/func) + QEMU glue (xnpu_glue.cc), linked
# into qemu-riscv64 by the patch in ../patches.  Built for the machine that
# runs QEMU (x86-64 / AArch64 host).
#
#   make [CXX=g++] [BUILD=build] [ARCHFLAGS=-march=native]
ROOT := ../../..
FUNC := $(ROOT)/npu/func
CXX ?= g++
ARCHFLAGS ?= -march=native
# -ffp-contract=off keeps the functional model bit-exact (no implicit FMA)
CXXFLAGS ?= -O3 $(ARCHFLAGS) -std=c++17 -ffp-contract=off -fPIC -fopenmp -Wall -Wextra -Wno-unused-parameter
INC := -I. -I$(ROOT)/npu/include -I$(FUNC)
BUILD ?= build
OBJ := $(BUILD)/npusim.o $(BUILD)/npusim_vec.o $(BUILD)/xnpu_glue.o

all: $(BUILD)/libxnpu.a
$(BUILD)/%.o: $(FUNC)/%.cpp $(FUNC)/npusim.h $(FUNC)/vxu_ops.h $(ROOT)/npu/include/npu_isa.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@
$(BUILD)/xnpu_glue.o: xnpu_glue.cc xnpu.h $(FUNC)/npusim.h $(ROOT)/npu/include/npu_isa.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@
$(BUILD)/libxnpu.a: $(OBJ)
	rm -f $@
	ar rcs $@ $^
clean:
	rm -rf $(BUILD)
.PHONY: all clean
