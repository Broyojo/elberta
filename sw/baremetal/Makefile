# Bare-metal NPU tests for the Chipyard RTL simulator (run on eic in the Chipyard env)
CY ?= $(HOME)/work/chipyard
CC = riscv64-unknown-elf-gcc
CFLAGS = -std=gnu11 -O2 -Wall -march=rv64imafd -mabi=lp64d -mcmodel=medany -specs=htif_nano.specs \
         -fno-common -fno-builtin-printf -I../libnpu -I../../npu/include -I. 
LDFLAGS = -static -T $(CY)/tests/htif.ld
BUILD ?= build
TESTS = $(patsubst %.c,%,$(wildcard test_*.c))
all: $(addprefix $(BUILD)/,$(addsuffix .riscv,$(TESTS)))
$(BUILD)/%.riscv: %.c common.h ../libnpu/*.h ../../npu/include/*.h
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS) -lm
clean:
	rm -rf $(BUILD)
