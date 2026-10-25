# Unit simulation of one NPU engine:  make ENGINE=vxu|gemm|copy [PARAMS="mt nt fmaLat vlanes [mres]"] test
# Runs on eic inside the Chipyard environment (sbt, verilator).
ENGINE ?= vxu
PARAMS ?= 2 4 4 8
OUT ?= out/$(ENGINE)
TOPNAME_vxu = VxuEngine
TOPNAME_gemm = GemmEngine
TOPNAME_copy = CopyEngine
NRD_vxu = 4
NWR_vxu = 2
NRD_gemm = 5
NWR_gemm = 1
NRD_copy = 2
NWR_copy = 1
TOPNAME = $(TOPNAME_$(ENGINE))
SRCS = $(wildcard ../src/main/scala/npu/core/*.scala)
VFLAGS = $(if $(TRACE),--trace -CFLAGS -DTB_TRACE,) -O3 --x-assign fast --x-initial fast --noassert -Wno-fatal -Wno-WIDTH -Wno-UNUSED --threads 1

all: $(OUT)/tb

$(OUT)/$(TOPNAME).sv: $(SRCS)
	@mkdir -p $(OUT)
	sbt -batch "runMain npu.Emit $(ENGINE) $(abspath $(OUT)) $(PARAMS)" > $(OUT)/sbt.log 2>&1 || (grep -E "error|Error" $(OUT)/sbt.log | head -30; false)
	python3 hold_mem.py $@

$(OUT)/tb: $(OUT)/$(TOPNAME).sv tb/engine_tb.cpp
	cd $(OUT) && verilator --cc --exe $(VFLAGS) --top-module $(TOPNAME) \
	  -CFLAGS "-O2 -DTB_TOP=V$(TOPNAME) -DTOP_HEADER='\"V$(TOPNAME).h\"' -DNRD=$(NRD_$(ENGINE)) -DNWR=$(NWR_$(ENGINE))" \
	  -o tb $(TOPNAME).sv $(abspath tb/engine_tb.cpp) > verilator.log 2>&1 || (tail -30 verilator.log; false)
	$(MAKE) -C $(OUT)/obj_dir -f V$(TOPNAME).mk -j 32 >> $(OUT)/verilator.log 2>&1 || (grep -E "error" $(OUT)/verilator.log | head; false)
	cp $(OUT)/obj_dir/tb $(OUT)/tb.new && mv -f $(OUT)/tb.new $(OUT)/tb

test: $(OUT)/tb
	$(OUT)/tb vectors/$(ENGINE).tests $(TBARGS)

clean:
	rm -rf out
.PHONY: all test clean
