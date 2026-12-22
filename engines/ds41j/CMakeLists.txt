cmake_minimum_required(VERSION 3.24)

# Target Blackwell architecture (must be set before project(LANGUAGES CUDA) for CMake 3.28+ / CUDA 13!):
#   - sm_120a: RTX PRO 6000 Blackwell Workstation / Max-Q (188 SMs, PCIe P2P)
#   - sm_121a: NVIDIA DGX Spark GB10 (48 SMs, ConnectX-7 RoCEv2)
# Override via -DDS41J_CUDA_ARCH=120a (RTX PRO), 121a (Spark), or "120a;121a" (fatbin).
set(DS41J_CUDA_ARCH "120a;121a" CACHE STRING "CUDA SM architecture(s) (120a=RTX PRO, 121a=DGX Spark)")
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES "${DS41J_CUDA_ARCH}")
endif()

project(ds41j LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

find_library(IBVERBS_LIB ibverbs)
find_path(IBVERBS_INCLUDE_DIR infiniband/verbs.h)
if(IBVERBS_LIB AND IBVERBS_INCLUDE_DIR)
  set(DS41J_HAS_IBVERBS ON)
  message(STATUS "ds41j: libibverbs found (${IBVERBS_LIB}) - RoCEv2 transport ENABLED")
else()
  set(DS41J_HAS_IBVERBS OFF)
  message(STATUS "ds41j: libibverbs not found - building with PCIe P2P / TP=1 transport only")
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -Wall -Wextra -Wno-unused-parameter")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -lineinfo --expt-relaxed-constexpr -Xcompiler=-Wall,-Wno-unused-parameter -Xptxas=-v")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include ${CUDAToolkit_INCLUDE_DIRS})

# Core CUDA/C++ library exporting the C ABI (libds41j.so)
set(DS41J_CORE_SRCS
  src/weights/ds41j_loader.cpp
  src/comm/ds41j_comm.cpp
  src/comm/ds41j_comm_kernels.cu
  src/comm/ds41j_comm_pcie.cu
  src/engram/ds41j_engram.cpp
  src/kernels/ds41j_mxfp8.cu
  src/kernels/ds41j_spark_i4.cu
  src/kernels/ds41j_pf.cu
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
  Threads::Threads
)
if(DS41J_HAS_IBVERBS)
  target_compile_definitions(ds41j PUBLIC DS41J_HAS_IBVERBS=1)
  target_include_directories(ds41j PUBLIC ${IBVERBS_INCLUDE_DIR})
  target_link_libraries(ds41j PUBLIC ${IBVERBS_LIB})
endif()

# Standalone C++ streaming packer (HF safetensors -> 4KiB O_DIRECT rank{r}.ds41j, TP in {1,2,4})
add_executable(ds41j_pack src/packer/ds41j_pack.cpp)
target_link_libraries(ds41j_pack PRIVATE Threads::Threads)

# Standalone Rank-1 worker daemon for 2x DGX Spark TP=2
add_executable(ds41j_worker src/worker/ds41j_worker.cpp)
target_link_libraries(ds41j_worker PRIVATE ds41j Threads::Threads)

# Standalone kernel parity & Blackwell roofline microbenchmark suite
add_executable(test_janght_kernels
  tests/test_janght_kernels.cu
)
set_target_properties(test_janght_kernels PROPERTIES CUDA_ARCHITECTURES "${DS41J_CUDA_ARCH}")
target_link_libraries(test_janght_kernels PRIVATE ds41j CUDA::cudart CUDA::cuda_driver CUDA::cublasLt CUDA::cublas Threads::Threads)

# Standalone multi-GPU PCIe P2P collective parity, CUDA-Graph & bandwidth benchmark (TP=2 & TP=4)
add_executable(test_comm_pcie
  tests/test_comm_pcie.cu
)
set_target_properties(test_comm_pcie PROPERTIES CUDA_ARCHITECTURES "${DS41J_CUDA_ARCH}")
target_link_libraries(test_comm_pcie PRIVATE ds41j CUDA::cudart CUDA::cuda_driver Threads::Threads)
if(DS41J_HAS_IBVERBS)
  target_compile_definitions(test_comm_pcie PRIVATE DS41J_HAS_IBVERBS=1)
  target_link_libraries(test_comm_pcie PRIVATE ${IBVERBS_LIB})
endif()

# Standalone 2x DGX Spark 200GbE/400GbE direct-2 RoCE latency/BW & 0-ULP parity test
if(DS41J_HAS_IBVERBS)
  add_executable(test_comm_tp2
    tests/test_comm_tp2.cu
  )
  set_target_properties(test_comm_tp2 PROPERTIES CUDA_ARCHITECTURES "${DS41J_CUDA_ARCH}")
  target_compile_definitions(test_comm_tp2 PRIVATE DS41J_HAS_IBVERBS=1)
  target_link_libraries(test_comm_tp2 PRIVATE ds41j CUDA::cudart CUDA::cuda_driver ${IBVERBS_LIB} Threads::Threads)
endif()

# Multi-rank RoCE transport test (2 or 4 Sparks). Without a network: configure with
#   -DIBVERBS_LIB=pthread -DIBVERBS_INCLUDE_DIR=<this dir>/tests/mock_verbs   and run   test_comm_mesh --threads 4
if(DS41J_HAS_IBVERBS)
  add_executable(test_comm_mesh
    tests/test_comm_mesh.cu
  )
  set_target_properties(test_comm_mesh PROPERTIES CUDA_ARCHITECTURES "${DS41J_CUDA_ARCH}")
  target_link_libraries(test_comm_mesh PRIVATE ds41j CUDA::cudart CUDA::cuda_driver ${IBVERBS_LIB} Threads::Threads)
endif()

# Message order of the multi-rank mesh under random delays; needs neither a GPU nor a network
if(DS41J_HAS_IBVERBS)
  add_executable(test_mesh_order tests/test_mesh_order.cpp)
  set_target_properties(test_mesh_order PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  target_include_directories(test_mesh_order BEFORE PRIVATE tests/mock_verbs include src/comm)
  target_include_directories(test_mesh_order PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(test_mesh_order PRIVATE Threads::Threads)
  # Ranks that are out of step must be reported, never served wrong bytes
  add_executable(test_mesh_divergence tests/test_mesh_divergence.cpp)
  set_target_properties(test_mesh_divergence PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  target_include_directories(test_mesh_divergence BEFORE PRIVATE tests/mock_verbs include src/comm)
  target_include_directories(test_mesh_divergence PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(test_mesh_divergence PRIVATE Threads::Threads)
endif()

# Standalone io_uring 512B STATX_DIOALIGN Engram SSD benchmark & bit-exact test
add_executable(test_engram_uring
  tests/test_engram_uring.cpp
  src/engram/ds41j_engram.cpp
)
target_link_libraries(test_engram_uring PRIVATE Threads::Threads)

# Standalone end-to-end C++ benchmark & parity harness (1x/2x/4x AR, DSpark, Prefix Cache, 1M NIAH, Batching)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ds41j_bench.cpp")
  add_executable(ds41j_bench tests/ds41j_bench.cpp)
  target_link_libraries(ds41j_bench PRIVATE ds41j CUDA::cudart Threads::Threads)
endif()
