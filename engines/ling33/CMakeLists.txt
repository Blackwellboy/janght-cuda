cmake_minimum_required(VERSION 3.24)

# Target NVIDIA Blackwell DGX Spark GB10 (sm_121a) and RTX PRO 6000 (sm_120a)
set(LING33_CUDA_ARCH "121a" CACHE STRING "CUDA SM architecture(s) (121a=DGX Spark GB10, 120a=RTX PRO)")
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES "${LING33_CUDA_ARCH}")
endif()

project(ling33 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

find_library(IBVERBS_LIB ibverbs)
find_path(IBVERBS_INCLUDE_DIR infiniband/verbs.h)
if(IBVERBS_LIB AND IBVERBS_INCLUDE_DIR)
  set(LING33_HAS_IBVERBS ON)
  message(STATUS "ling33: libibverbs found (${IBVERBS_LIB}) - 2x DGX Spark ConnectX-7 RoCEv2 ENABLED")
else()
  set(LING33_HAS_IBVERBS OFF)
  message(STATUS "ling33: libibverbs not found - TP=1 only")
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -Wall -Wextra -Wno-unused-parameter")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -lineinfo --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter -Xptxas=-v")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include ${CUDAToolkit_INCLUDE_DIRS})

set(LING33_CORE_SRCS
  src/comm/ling33_comm.cpp
  src/comm/ling33_comm_kernels.cu
  src/weights/ling33_weights.cpp
  src/kernels/ling33_core_ops.cu
  src/kernels/ling33_mxfp8.cu
  src/kernels/ling33_spark_i4.cu
  src/kernels/ling33_kda.cu
  src/kernels/ling33_mla_csa.cu
  src/kernels/ling33_janght_moe.cu
  src/model/ling33_dspark.cu
  src/model/ling33_engine.cu
  src/server/ling33_tokenizer.cpp
)

add_library(ling33 STATIC ${LING33_CORE_SRCS})
set_target_properties(ling33 PROPERTIES
  CUDA_ARCHITECTURES "${LING33_CUDA_ARCH}"
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
)
target_compile_definitions(ling33 PUBLIC LING33_WITH_CUDA=1)
target_link_libraries(ling33 PUBLIC
  CUDA::cudart
  CUDA::cuda_driver
  CUDA::cublasLt
  CUDA::cublas
  Threads::Threads
)
if(LING33_HAS_IBVERBS)
  target_compile_definitions(ling33 PUBLIC LING33_HAS_IBVERBS=1)
  target_link_libraries(ling33 PUBLIC ${IBVERBS_LIB})
endif()

# Single-pass multi-threaded safetensors -> rank{0..TP-1}.ling33 packer (JANGT1.5 & JANGHT3.0 + bundled DSpark)
add_executable(ling33_pack src/packer/ling33_pack.cpp)
target_link_libraries(ling33_pack PRIVATE Threads::Threads)

# Headless distributed worker for Rank 1 on 2x DGX Spark
add_executable(ling33_worker src/ling33_worker.cpp)
target_link_libraries(ling33_worker PRIVATE ling33 CUDA::cudart Threads::Threads)

# Comprehensive parity, NLL, NIAH, AR, DSpark+SAM, multi-turn & prefill benchmark harness
add_executable(ling33_bench src/ling33_bench.cpp)
target_link_libraries(ling33_bench PRIVATE ling33 CUDA::cudart Threads::Threads)

# Zero-dependency OpenAI + /v1/responses + Anthropic HTTP/1.1 + SSE Agent server
add_executable(ling33_serve src/server/ling33_server.cpp)
target_link_libraries(ling33_serve PRIVATE ling33 CUDA::cudart Threads::Threads)
