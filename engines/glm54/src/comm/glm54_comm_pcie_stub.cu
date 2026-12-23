#define GLM54_WITH_CUDA 1
#include "glm54_comm.h"
#include <cstdio>
#include <cstdlib>
namespace glm54::comm::pcie_detail {
static void unsupported(const char* fn) { std::fprintf(stderr, "glm54: %s requires RoCEv2 or TP=1\n", fn); std::abort(); }
void allreduce_bf16_inplace(PcieCommGroup&, int, __nv_bfloat16*, size_t, cudaStream_t) { unsupported("allreduce_bf16"); }
void allreduce_f32_inplace(PcieCommGroup&, int, float*, size_t, cudaStream_t) { unsupported("allreduce_f32"); }
void allreduce_f32_to_bf16(PcieCommGroup&, int, const float*, __nv_bfloat16*, size_t, cudaStream_t) { unsupported("allreduce_f32_to_bf16"); }
void allgather_bf16(PcieCommGroup&, int, const __nv_bfloat16*, __nv_bfloat16*, size_t, cudaStream_t) { unsupported("allgather_bf16"); }
void allgather_bytes_gpu(PcieCommGroup&, int, const void*, void*, size_t, cudaStream_t, bool) { unsupported("allgather_bytes"); }
void bcast_bf16_from_r0(PcieCommGroup&, int, __nv_bfloat16*, size_t, cudaStream_t) { unsupported("bcast_bf16"); }
void reduce_scatter_bf16(PcieCommGroup&, int, const __nv_bfloat16*, __nv_bfloat16*, size_t, cudaStream_t) { unsupported("reduce_scatter_bf16"); }
void scatter_bytes_from_r0(PcieCommGroup&, int, const void*, void*, size_t, cudaStream_t) { unsupported("scatter_bytes"); }
void gpu_barrier(PcieCommGroup&, int, cudaStream_t) {}
} // namespace glm54::comm::pcie_detail
