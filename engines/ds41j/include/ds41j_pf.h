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
// Small steps of the main stream that run beside its dense kernels, on a stream of their own.
// DS41J_BESIDE: digits for window key/value norm + commit beside the query projection, key/value compression beside the
// attention inputs, drafter graph in two launches.
bool beside(int what);
void arm(bool on);                       // the caller joins the key/value norm itself
bool armed();
cudaStream_t fork(cudaStream_t main);    // starts after everything main has been given so far
cudaStream_t open_work(cudaStream_t main);   // the side stream if work is open on it, else main
void join_work(cudaStream_t main);       // main waits for the open work
}  // namespace ds41j::pf
