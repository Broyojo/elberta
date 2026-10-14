CXX ?= c++
OMP ?= $(shell $(CXX) -fopenmp -x c++ -E /dev/null >/dev/null 2>&1 && echo -fopenmp)
CXXFLAGS ?= -O3 -march=native -std=c++17 -ffp-contract=off -fPIC -Wall -Wextra -Wno-unused-parameter $(OMP) -I../include
BUILD ?= build
all: $(BUILD)/libnpusim.so $(BUILD)/libnpusim.a
$(BUILD)/%.o: %.cpp npusim.h vxu_ops.h ../include/npu_isa.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(BUILD)/libnpusim.so: $(BUILD)/npusim.o $(BUILD)/npusim_vec.o $(BUILD)/npusim_c.o
	$(CXX) $(CXXFLAGS) -shared -o $@ $^
$(BUILD)/libnpusim.a: $(BUILD)/npusim.o $(BUILD)/npusim_vec.o $(BUILD)/npusim_c.o
	ar rcs $@ $^
clean:
	rm -rf $(BUILD)
