#include <bits/stdc++.h>
using namespace std;
using ds41_status_t=int;
using __nv_bfloat16=int;
#define CUDA_CHECK(x) ((void)0)
constexpr int DS41_OK=0,DS41_ERR_ADMISSION=1,DS41_ERR_INVALID_ARG=2,DS41_ERR_NOT_FOUND=3,DS41_ERR_INTERNAL=4;
constexpr int kEngramPadTokenId=0;
constexpr int kImageTokenId=777,kNumEncoderLayers=20,kNumLayers=40,kSwaWindow=128,kVisionPatchDim=588;
void cudaStreamSynchronize(int){}
int freed=0;
void cudaFree(int*){++freed;}
enum class LogitsMode{None,AllRows};
struct Img{int n_vit_h,n_vit_w;const float* patches_f32;uint32_t span_start=6,span_len=2;};
struct ds41_req_params_t{uint64_t request_id;};
struct ds41_sampling_ext_t{float min_p,repetition_penalty,presence_penalty,frequency_penalty;};
struct ds41_submit_opts_t{uint64_t cache_salt_hash=0;uint32_t bypass_cache=0,cache_breakpoint=0,ignore_eos=0;};
struct ThinkLoopGuard{static constexpr int kThinkEnd=200;void begin(const int*,size_t,bool){}};
namespace attn {struct KvCheckpoint{int seq_len=0,read_by=0,owner=0;bool cut=false;};struct HostSpilledPages{};}
namespace dspark {struct SkeletonSam{void reset(){} void release(){} void feed(const int*,int){}};
struct AdaptiveDepthController{void reset(int,bool){}};}
