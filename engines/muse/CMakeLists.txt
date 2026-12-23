cmake_minimum_required(VERSION 3.24)

# Target Blackwell architectures:
#   - sm_121a: NVIDIA DGX Spark GB10 (48 SMs, 273 GB/s UMA, ConnectX-7 400GbE RoCEv2, 2x INT8 TC)
#   - sm_120a: RTX PRO 6000 Blackwell Workstation / Max-Q (188 SMs)
set(MUSE_CUDA_ARCH "121a" CACHE STRING "CUDA SM architecture(s) (121a=DGX Spark, 120a=RTX PRO)")
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES "${MUSE_CUDA_ARCH}")
endif()

project(musej LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

find_library(IBVERBS_LIB ibverbs)
find_path(IBVERBS_INCLUDE_DIR infiniband/verbs.h)
if(IBVERBS_LIB AND IBVERBS_INCLUDE_DIR)
  set(MUSE_HAS_IBVERBS ON)
  message(STATUS "musej: libibverbs found (${IBVERBS_LIB}) - 2x DGX Spark ConnectX-7 RoCEv2 ENABLED")
else()
  set(MUSE_HAS_IBVERBS OFF)
  message(STATUS "musej: libibverbs not found - building TP=1 only")
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -Wall -Wextra -Wno-unused-parameter")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -lineinfo --expt-relaxed-constexpr -Xcompiler=-Wall,-Wno-unused-parameter -Xptxas=-v")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include ${CUDAToolkit_INCLUDE_DIRS})

set(MUSE_CORE_SRCS
  src/muse_safetensors.cpp
  src/muse_comm.cpp
  src/muse_comm_kernels.cu
  src/muse_kernels_int8.cu
  src/muse_fp8_prefill.cu
  src/muse_kernels_ops.cu
  src/muse_dflash2.cu
  src/muse_engine.cpp
)

add_library(musej SHARED ${MUSE_CORE_SRCS})
set_target_properties(musej PROPERTIES
  CUDA_ARCHITECTURES "${MUSE_CUDA_ARCH}"
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
)
target_compile_definitions(musej PUBLIC MUSE_WITH_CUDA=1)
target_link_libraries(musej PUBLIC
  CUDA::cudart
  CUDA::cuda_driver
  CUDA::cublasLt
  CUDA::cublas
  Threads::Threads
)
if(MUSE_HAS_IBVERBS)
  target_compile_definitions(musej PUBLIC MUSE_HAS_IBVERBS=1)
  target_link_libraries(musej PUBLIC ${IBVERBS_LIB})
endif()

add_executable(muse_bench src/muse_bench.cpp)
target_link_libraries(muse_bench PRIVATE musej CUDA::cudart Threads::Threads)

add_executable(muse_worker src/muse_worker.cpp)
target_link_libraries(muse_worker PRIVATE musej CUDA::cudart Threads::Threads)

add_executable(muse_server src/muse_server.cpp)
target_link_libraries(muse_server PRIVATE musej CUDA::cudart Threads::Threads)
