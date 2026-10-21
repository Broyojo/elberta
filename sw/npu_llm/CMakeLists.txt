# npu-llm: native C++17 LLM inference on the edge-LLM SoC NPU.
#
#   host emulation (x86-64 / AArch64; Xnpu instructions executed by the functional model):
#     cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
#   riscv64 Linux (real Xnpu custom-0 instructions):
#     cmake -B build-riscv -DNPU_TARGET=riscv -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64-linux.cmake \
#           -DRISCV_PREFIX=$HOME/opt/riscv64-lp64d--glibc--stable-2024.05-1/bin/riscv64-linux- && cmake --build build-riscv -j
cmake_minimum_required(VERSION 3.16)
project(npu_llm CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(NPU_TARGET "host" CACHE STRING "host (functional-model emulation) or riscv (real instructions)")

set(ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
set(LIBNPU ${ROOT}/sw/libnpu)
set(FUNC ${ROOT}/npu/func)
include_directories(${ROOT}/npu/include ${LIBNPU} ${FUNC} ${CMAKE_CURRENT_SOURCE_DIR}/src)

# -ffp-contract=off keeps the functional model (and our fp32 reference arithmetic) bit-exact
add_compile_options(-ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

set(NPU_SRC ${LIBNPU}/npu_runtime.cc ${LIBNPU}/npu_kernels.cc)
if(NPU_TARGET STREQUAL "host")
  list(APPEND NPU_SRC ${LIBNPU}/npu_host.cc ${FUNC}/npusim.cpp ${FUNC}/npusim_vec.cpp)
  if(APPLE AND EXISTS /opt/homebrew/opt/libomp)
    set(OpenMP_ROOT /opt/homebrew/opt/libomp)
  endif()
  find_package(OpenMP)
elseif(NPU_TARGET STREQUAL "riscv")
  add_compile_options(-march=rv64gc -mabi=lp64d)
  # no functional model on the target; binaries are linked statically (no libgomp)
else()
  message(FATAL_ERROR "NPU_TARGET must be host or riscv")
endif()

add_library(npu_rt STATIC ${NPU_SRC})
if(OpenMP_CXX_FOUND)
  target_link_libraries(npu_rt PUBLIC OpenMP::OpenMP_CXX)
endif()

add_library(nl_common STATIC src/json.cc src/fileio.cc)
if(OpenMP_CXX_FOUND)
  target_link_libraries(nl_common PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(npu-llm src/main.cc src/engine.cc src/qwen35.cc src/gemma4_engine.cc src/graph.cc src/tiles.cc src/generate.cc src/tokenizer.cc)
find_package(Threads REQUIRED)
target_link_libraries(npu-llm nl_common npu_rt Threads::Threads)

add_executable(npu-llm-convert src/convert.cc src/gemma4.cc)
target_link_libraries(npu-llm-convert nl_common)

if(NPU_TARGET STREQUAL "riscv")
  target_link_options(npu-llm PRIVATE -static)
  target_link_options(npu-llm-convert PRIVATE -static)
endif()

add_executable(test_ops tests/test_ops.cc src/graph.cc src/tiles.cc)
target_link_libraries(test_ops nl_common npu_rt Threads::Threads)
