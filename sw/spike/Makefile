# Spike extension library: spike --extlib=build/libxnpu.so --extension=xnpu <elf>
RISCV ?= $(HOME)/work/chipyard/.conda-env/riscv-tools
CXX ?= g++
CXXFLAGS = -O2 -std=c++17 -fPIC -ffp-contract=off -I$(RISCV)/include -I../../npu/include -I../../npu/func
SRCS = xnpu_spike.cc ../../npu/func/npusim.cpp ../../npu/func/npusim_vec.cpp
build/libxnpu.so: $(SRCS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -shared -o $@ $(SRCS)
