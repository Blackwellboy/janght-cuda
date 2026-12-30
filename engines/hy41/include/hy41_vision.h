#pragma once

#include "hy41_config.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(HY41_WITH_CUDA)
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace hy41::vision {

// ============================================================================
// Exact Architectural Constants for Hy4.1-flash Native Vision Tower (vit.*)
// ============================================================================
inline constexpr int   kVisHidden        = 1152;
inline constexpr int   kVisInter         = 4304;
inline constexpr int   kVisHeads         = 16;
inline constexpr int   kVisHeadDim       = 72;   // 1152 / 16
inline constexpr int   kVisLayers        = 27;
inline constexpr int   kVisChannels      = 3;
inline constexpr int   kVisPatchSize     = 16;
inline constexpr int   kVisPatchDim      = kVisChannels * kVisPatchSize * kVisPatchSize; // 768
inline constexpr int   kVisMergeSize     = 2;
inline constexpr int   kVisFactor        = kVisPatchSize * kVisMergeSize; // 32
inline constexpr int   kVisPosEdge       = 128;  // 2048 / 16
inline constexpr int   kVisPerceiveInter = 4608; // 1152 * 4
inline constexpr int   kVisOutHidden     = kHidden; // 3072
inline constexpr float kVisEps           = 1e-5f;
inline constexpr int   kVisMinPixels     = 4096;
inline constexpr int   kVisMaxPixels     = 4194304; // 2048 * 2048

inline constexpr int32_t kImageStartTokId   = 120118;
inline constexpr int32_t kImageEndTokId     = 120119;
inline constexpr int32_t kImageNewlineTokId = 120121;
inline constexpr int32_t kVideoStartTokId   = 120122;
inline constexpr int32_t kVideoEndTokId     = 120123;

struct PreprocessedImage {
    int grid_h = 0; // resized_h / 16 (even)
    int grid_w = 0; // resized_w / 16 (even)
    int rows   = 0; // grid_h / 2
    int cols   = 0; // grid_w / 2 + 1 (includes learned image_newline column)
    int num_patches() const noexcept { return grid_h * grid_w; }
    int num_tokens()  const noexcept { return rows * cols; }
    // Row-major patches: [grid_h * grid_w, 768] BF16 in (C, ph, pw) order, normalized (p/255 - 0.5)/0.5
    std::vector<uint16_t> patches_bf16;
};

// Pure-CPU zero-dependency image decoding (PNG, JPEG, BMP, GIF, TGA, PNM via public-domain stb_image)
bool decode_image_bytes_to_rgb(
    const uint8_t* data, size_t len,
    int& out_w, int& out_h,
    std::vector<uint8_t>& out_rgb,
    std::string* err = nullptr);

bool decode_image_file_to_rgb(
    const std::string& path,
    int& out_w, int& out_h,
    std::vector<uint8_t>& out_rgb,
    std::string* err = nullptr);

// Decode standard Base64 (ignores whitespace, supports optional data:image/...;base64, prefix)
bool decode_base64_image_url(
    const std::string& url_or_b64,
    std::vector<uint8_t>& out_bytes,
    std::string* err = nullptr);

// Exact HYV4VLImageProcessor preprocessing:
//   smart_resize(factor=32, min_pixels=4096, max_pixels=4194304) -> bicubic resize ->
//   rescale (1/255) -> normalize (mean=0.5, std=0.5) -> row-major 16x16 patches BF16
bool preprocess_image_rgb(
    const uint8_t* rgb, int src_w, int src_h,
    PreprocessedImage& out,
    std::string* err = nullptr);

// Exact HYV4VL 3D M-RoPE position builder (mrope_section = [12, 10, 10], interleaved):
// Produces flat [3, prompt_ids.size()] int32 (axis 0=T, 1=H, 2=W) and mrope_delta = max_pos + 1 - N.
bool build_mrope_positions(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<std::pair<int, int>>& image_grids_hw,
    std::vector<int32_t>& out_pos_3n,
    int32_t& out_mrope_delta,
    std::string* err = nullptr);

#if defined(__CUDACC__) || defined(HY41_WITH_CUDA)

struct VisionBlockWeights {
    const __nv_bfloat16* ln1_w = nullptr;
    const __nv_bfloat16* ln1_b = nullptr;
    const __nv_bfloat16* q_w   = nullptr;
    const __nv_bfloat16* q_b   = nullptr;
    const __nv_bfloat16* k_w   = nullptr;
    const __nv_bfloat16* k_b   = nullptr;
    const __nv_bfloat16* v_w   = nullptr;
    const __nv_bfloat16* v_b   = nullptr;
    const __nv_bfloat16* o_w   = nullptr;
    const __nv_bfloat16* o_b   = nullptr;
    const __nv_bfloat16* ln2_w = nullptr;
    const __nv_bfloat16* ln2_b = nullptr;
    const __nv_bfloat16* fc1_w = nullptr;
    const __nv_bfloat16* fc1_b = nullptr;
    const __nv_bfloat16* fc2_w = nullptr;
    const __nv_bfloat16* fc2_b = nullptr;
};

class VisionEncoder {
public:
    VisionEncoder() = default;
    ~VisionEncoder() { destroy(); }
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // Load Rank-0 vision.hy41 pack (~890 MiB BF16) into a single GPU slab.
    bool load(const std::string& vision_pack_path, std::string* err = nullptr);
    void destroy();

    bool   valid() const noexcept { return valid_; }
    size_t gpu_bytes() const noexcept { return gpu_bytes_; }

    // Encode all preprocessed images -> flat BF16 [sum(rows*cols), 3072] on GPU.
    bool encode_images(
        const std::vector<PreprocessedImage>& images,
        __nv_bfloat16* d_out_embeds,
        int max_out_toks,
        int& out_num_toks,
        cublasHandle_t cublas,
        cudaStream_t stream,
        std::string* err = nullptr) const;

private:
    bool    valid_     = false;
    void*   d_arena_   = nullptr;
    size_t  gpu_bytes_ = 0;

    const __nv_bfloat16* patch_w_ = nullptr; // [1152, 768]
    const __nv_bfloat16* patch_b_ = nullptr; // [1152]
    const __nv_bfloat16* pos_emb_ = nullptr; // [16385, 1152]
    VisionBlockWeights   blocks_[kVisLayers]{};
    const __nv_bfloat16* perc_norm_w_  = nullptr; // [1152]
    const __nv_bfloat16* perc_proj0_w_ = nullptr; // [4608, 4608]
    const __nv_bfloat16* perc_proj0_b_ = nullptr; // [4608]
    const __nv_bfloat16* perc_proj2_w_ = nullptr; // [3072, 4608]
    const __nv_bfloat16* perc_proj2_b_ = nullptr; // [3072]
    const __nv_bfloat16* image_newline_= nullptr; // [3072]
};

#endif

} // namespace hy41::vision
