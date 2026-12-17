cmake_minimum_required(VERSION 3.24)
project(ds41j LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# Target GB10 Blackwell (sm_121a); allow override via -DDS41J_CUDA_ARCH=...
set(DS41J_CUDA_ARCH "121a" CACHE STRING "CUDA SM architecture (default 121a for NVIDIA DGX Spark GB10)")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -Wall -Wextra -Wno-unused-parameter")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -lineinfo --expt-relaxed-constexpr -Xcompiler=-Wall,-Wno-unused-parameter -Xptxas=-v")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include ${CUDAToolkit_INCLUDE_DIRS})

# Core CUDA/C++ library exporting the C ABI (libds41j.so)
set(DS41J_CORE_SRCS
  src/weights/ds41j_loader.cpp
  src/comm/ds41j_comm.cpp
  src/comm/ds41j_comm_kernels.cu
  src/engram/ds41j_engram.cpp
  src/kernels/ds41j_mxfp8.cu
  src/kernels/ds41j_janght_moe.cu
  src/kernels/ds41j_attn_csa2.cu
  src/kernels/ds41j_affine_head.cu
  src/kernels/ds41j_vision.cu
  src/model/ds41j_dspark.cu
  src/model/ds41j_engine.cu
)

add_library(ds41j SHARED ${DS41J_CORE_SRCS})
set_target_properties(ds41j PROPERTIES
  CUDA_ARCHITECTURES "${DS41J_CUDA_ARCH}"
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(ds41j PUBLIC
  CUDA::cudart
  CUDA::cuda_driver
  CUDA::cublasLt
  CUDA::cublas
  ibverbs
  Threads::Threads
)

# Standalone C++ streaming packer (HF safetensors -> 4KiB O_DIRECT rank{r}.ds41j)
add_executable(ds41j_pack src/packer/ds41j_pack.cpp)
target_link_libraries(ds41j_pack PRIVATE Threads::Threads)

# Standalone Rank-1 worker daemon for 2x DGX Spark TP=2
add_executable(ds41j_worker src/worker/ds41j_worker.cpp)
target_link_libraries(ds41j_worker PRIVATE ds41j Threads::Threads)

# Standalone kernel parity & GB10 roofline microbenchmark suite
add_executable(test_janght_kernels
  tests/test_janght_kernels.cu
  src/kernels/ds41j_janght_moe.cu
  src/kernels/ds41j_mxfp8.cu
  src/kernels/ds41j_affine_head.cu
)
set_target_properties(test_janght_kernels PROPERTIES CUDA_ARCHITECTURES "${DS41J_CUDA_ARCH}")
target_link_libraries(test_janght_kernels PRIVATE CUDA::cudart CUDA::cuda_driver CUDA::cublasLt CUDA::cublas Threads::Threads)

# Standalone 2x DGX Spark 200GbE/400GbE direct-2 RoCE latency/BW & 0-ULP parity test
add_executable(test_comm_tp2
  tests/test_comm_tp2.cu
  src/comm/ds41j_comm.cpp
  src/comm/ds41j_comm_kernels.cu
)
set_target_properties(test_comm_tp2 PROPERTIES CUDA_ARCHITECTURES "${DS41J_CUDA_ARCH}")
target_link_libraries(test_comm_tp2 PRIVATE CUDA::cudart CUDA::cuda_driver ibverbs Threads::Threads)

# Standalone io_uring 512B STATX_DIOALIGN Engram SSD benchmark & bit-exact test
add_executable(test_engram_uring
  tests/test_engram_uring.cpp
  src/engram/ds41j_engram.cpp
)
target_link_libraries(test_engram_uring PRIVATE Threads::Threads)
