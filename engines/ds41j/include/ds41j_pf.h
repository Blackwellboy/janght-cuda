#pragma once
// Early loading of dense weights into L2 on a stream of its own, while the main stream exchanges or attends.
// Only a hint: no result depends on it. DS41J_PF="slots[,piece KiB[,blocks[,MiB per slot]]]", slots = three digits
// (attention inputs during the exchange after the experts, attention outputs during the attention,
// shared expert during the exchange after the attention); 000: off; unset: 101,64,1,6.
#include <cuda_runtime.h>
#include "ds41j_pack.h"
namespace ds41j::pf {
bool on(int slot);
void weights(int slot, const MxFp8Linear* const* w, int cnt, cudaStream_t main);
void join(cudaStream_t main);   // before a graph capture ends
}  // namespace ds41j::pf
