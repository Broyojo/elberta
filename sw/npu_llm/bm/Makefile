# Bare-metal npu-llm for RTL simulation (Chipyard htif_nano runtime, machine mode, physical addresses).
#   make MODEL=/path/model.npullm [BM_ARGS="--prompt-ids 1,2,3 -n 8"]   (in the Chipyard env, RISCV set)
#   simulator +permissive +loadmem=build/npu-llm-bm.riscv +permissive-off build/npu-llm-bm.riscv
MODEL ?= model.npullm
BM_ARGS ?= --prompt-ids 760,312,314,1000,7 -n 8 --ctx 128
CXX = riscv64-unknown-elf-g++
CC = riscv64-unknown-elf-gcc
FLAGS = -O2 -march=rv64gc -mabi=lp64d -mcmodel=medany -DNPU_BAREMETAL -DNPU_TARGET_RISCV \
        -I../src -I../../libnpu -I../../../npu/include
CXXFLAGS = $(FLAGS) -std=gnu++17
SRC = ../src/engine.cc ../src/qwen35.cc ../src/gemma4_engine.cc ../src/graph.cc ../src/tiles.cc ../src/generate.cc \
      ../src/tokenizer.cc ../src/json.cc ../src/fileio.cc ../../libnpu/npu_runtime.cc ../../libnpu/npu_kernels.cc
CY ?= $(HOME)/work/chipyard
LDFLAGS = -static -specs=htif.specs -T htif_big.ld
all: build/npu-llm-bm.riscv
build/npu-llm-bm.riscv: $(SRC) ../src/main.cc bm_main.cc embed.S $(MODEL)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Dmain=npu_llm_main -c ../src/main.cc -o build/main.o
	$(CXX) $(CXXFLAGS) '-DBM_ARGS="$(BM_ARGS)"' -c bm_main.cc -o build/bm_main.o
	$(CC) $(FLAGS) '-DMODEL="$(MODEL)"' -c embed.S -o build/embed.o
	$(CXX) $(CXXFLAGS) $(SRC) build/main.o build/bm_main.o build/embed.o -o $@ $(LDFLAGS) -lm
.PHONY: all
