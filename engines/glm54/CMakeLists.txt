cmake_minimum_required(VERSION 3.24)

# Target NVIDIA Blackwell DGX Spark GB10 (sm_121a) and RTX PRO 6000 (sm_120a)
set(GLM54_CUDA_ARCH "121a" CACHE STRING "CUDA SM architecture(s) (121a=DGX Spark GB10, 120a=RTX PRO)")
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES "${GLM54_CUDA_ARCH}")
endif()

project(glm54 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

find_library(IBVERBS_LIB ibverbs)
find_path(IBVERBS_INCLUDE_DIR infiniband/verbs.h)
if(IBVERBS_LIB AND IBVERBS_INCLUDE_DIR)
  set(GLM54_HAS_IBVERBS ON)
  message(STATUS "glm54: libibverbs found (${IBVERBS_LIB}) - 4x200GbE ConnectX-7 RoCEv2 ENABLED")
else()
  set(GLM54_HAS_IBVERBS OFF)
  message(STATUS "glm54: libibverbs not found - TP=1 only")
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -Wall -Wextra -Wno-unused-parameter")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -lineinfo --expt-relaxed-constexpr -Xcompiler=-Wall,-Wno-unused-parameter -Xptxas=-v")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include ${CUDAToolkit_INCLUDE_DIRS})

set(GLM54_CORE_SRCS
  src/comm/glm54_comm.cpp
  src/comm/glm54_comm_kernels.cu
  src/comm/glm54_comm_pcie_stub.cu
  src/weights/glm54_loader.cpp
  src/kernels/glm54_bf16_gemm.cu
  src/kernels/glm54_nvfp4_moe.cu
  src/kernels/glm54_mla_loop.cu
  src/kernels/glm54_vision.cu
  src/model/glm54_dflash2.cu
  src/model/glm54_engine.cu
)

add_library(glm54 SHARED ${GLM54_CORE_SRCS})
set_target_properties(glm54 PROPERTIES
  CUDA_ARCHITECTURES "${GLM54_CUDA_ARCH}"
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(glm54 PUBLIC
  CUDA::cudart
  CUDA::cuda_driver
  CUDA::cublasLt
  CUDA::cublas
  Threads::Threads
)
if(GLM54_HAS_IBVERBS)
  target_compile_definitions(glm54 PUBLIC GLM54_HAS_IBVERBS=1)
  target_link_libraries(glm54 PUBLIC ${IBVERBS_LIB})
endif()

# Single-pass streaming safetensors -> rank{0..3}.glm54 packer
add_executable(glm54_pack src/packer/glm54_pack.cpp)
target_link_libraries(glm54_pack PRIVATE Threads::Threads)

# Headless worker daemon for Ranks 1, 2, 3 on 4x DGX Spark
add_executable(glm54_worker src/worker/glm54_worker.cpp)
target_link_libraries(glm54_worker PRIVATE glm54 Threads::Threads)

# Standalone Blackwell NVFP4 / MLA / Indexer / Loop kernel parity & bandwidth test
add_executable(test_glm54_kernels tests/test_glm54_kernels.cu)
set_target_properties(test_glm54_kernels PROPERTIES CUDA_ARCHITECTURES "${GLM54_CUDA_ARCH}")
target_link_libraries(test_glm54_kernels PRIVATE glm54 CUDA::cudart CUDA::cublasLt Threads::Threads)

# End-to-end 4x DGX Spark benchmark & parity harness
add_executable(glm54_bench tests/glm54_bench.cpp)
target_link_libraries(glm54_bench PRIVATE glm54 CUDA::cudart Threads::Threads)

# Zero-dependency OpenAI-compatible HTTP/1.1 + SSE server (/v1/chat/completions, /v1/models, /health)
add_executable(glm54_serve serve/glm54_serve.cpp)
target_link_libraries(glm54_serve PRIVATE glm54 Threads::Threads)
