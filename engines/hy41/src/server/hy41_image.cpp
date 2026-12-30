// ============================================================================
// hy41_image.cpp — Pure-CPU Zero-Dependency Image Decoding, Bicubic Resize,
//                  HYV4 Patchify, and 3D Interleaved M-RoPE Position Builder
// ============================================================================

#include "hy41_vision.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_SIMD
#define STBI_FAILURE_USERMSG
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#include "third_party/stb_image.h"
#pragma GCC diagnostic pop

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace hy41::vision {
namespace {

static inline uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Catmull-Rom / Keys bicubic kernel (a = -0.5, matches PIL Image.BICUBIC)
static inline float cubic_weight(float x) noexcept {
    x = std::fabs(x);
    if (x < 1.0f) {
        return (1.5f * x - 2.5f) * x * x + 1.0f;
    } else if (x < 2.0f) {
        return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    }
    return 0.0f;
}

static bool smart_resize_hy4(int height, int width, int& out_h, int& out_w, std::string* err) {
    constexpr int factor = kVisFactor; // 32
    constexpr double min_pix = static_cast<double>(kVisMinPixels);
    constexpr double max_pix = static_cast<double>(kVisMaxPixels);
    if (height <= 0 || width <= 0) {
        if (err) *err = "Image dimensions must be positive";
        return false;
    }
    if (std::max(height, width) > 200 * std::min(height, width)) {
        if (err) *err = "Image aspect ratio exceeds 200:1";
        return false;
    }
    int h = static_cast<int>(std::llround(static_cast<double>(height) / factor)) * factor;
    int w = static_cast<int>(std::llround(static_cast<double>(width) / factor)) * factor;
    if (static_cast<double>(h) * w > max_pix) {
        double scale = std::sqrt(static_cast<double>(height) * width / max_pix);
        h = std::max(factor, static_cast<int>(std::floor(height / scale / factor)) * factor);
        w = std::max(factor, static_cast<int>(std::floor(width / scale / factor)) * factor);
    } else if (static_cast<double>(h) * w < min_pix) {
        double scale = std::sqrt(min_pix / (static_cast<double>(height) * width));
        h = static_cast<int>(std::ceil(height * scale / factor)) * factor;
        w = static_cast<int>(std::ceil(width * scale / factor)) * factor;
    }
    h = std::max(h, factor);
    w = std::max(w, factor);
    if (static_cast<double>(h) * w > max_pix) {
        if (err) *err = "Image exceeds max_pixels after alignment";
        return false;
    }
    out_h = h;
    out_w = w;
    return true;
}

// Separable bicubic resize (RGB8 -> float [dst_h, dst_w, 3] in [0, 255]) with anti-aliasing when downscaling
static void resize_rgb_bicubic(
    const uint8_t* src, int src_w, int src_h,
    std::vector<float>& dst, int dst_w, int dst_h)
{
    dst.resize(static_cast<size_t>(dst_h) * dst_w * 3);
    if (src_w == dst_w && src_h == dst_h) {
        for (size_t i = 0; i < dst.size(); ++i) dst[i] = static_cast<float>(src[i]);
        return;
    }

    // Horizontal pass: [src_h, dst_w, 3]
    std::vector<float> tmp(static_cast<size_t>(src_h) * dst_w * 3, 0.0f);
    const float sx = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float filter_sx = std::max(1.0f, sx);
    const float support_x = 2.0f * filter_sx;
    for (int dx = 0; dx < dst_w; ++dx) {
        const float center = (static_cast<float>(dx) + 0.5f) * sx - 0.5f;
        const int x0 = std::max(0, static_cast<int>(std::floor(center - support_x)));
        const int x1 = std::min(src_w - 1, static_cast<int>(std::ceil(center + support_x)));
        float wsum = 0.0f;
        for (int x = x0; x <= x1; ++x) wsum += cubic_weight((static_cast<float>(x) - center) / filter_sx);
        const float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 1.0f;
        for (int y = 0; y < src_h; ++y) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
            const uint8_t* row = src + static_cast<size_t>(y) * src_w * 3;
            for (int x = x0; x <= x1; ++x) {
                const float wt = cubic_weight((static_cast<float>(x) - center) / filter_sx) * inv_w;
                c0 += wt * static_cast<float>(row[x * 3 + 0]);
                c1 += wt * static_cast<float>(row[x * 3 + 1]);
                c2 += wt * static_cast<float>(row[x * 3 + 2]);
            }
            float* out = tmp.data() + (static_cast<size_t>(y) * dst_w + dx) * 3;
            out[0] = c0; out[1] = c1; out[2] = c2;
        }
    }

    // Vertical pass: [dst_h, dst_w, 3]
    const float sy = static_cast<float>(src_h) / static_cast<float>(dst_h);
    const float filter_sy = std::max(1.0f, sy);
    const float support_y = 2.0f * filter_sy;
    for (int dy = 0; dy < dst_h; ++dy) {
        const float center = (static_cast<float>(dy) + 0.5f) * sy - 0.5f;
        const int y0 = std::max(0, static_cast<int>(std::floor(center - support_y)));
        const int y1 = std::min(src_h - 1, static_cast<int>(std::ceil(center + support_y)));
        float wsum = 0.0f;
        for (int y = y0; y <= y1; ++y) wsum += cubic_weight((static_cast<float>(y) - center) / filter_sy);
        const float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 1.0f;
        float* drow = dst.data() + static_cast<size_t>(dy) * dst_w * 3;
        std::memset(drow, 0, static_cast<size_t>(dst_w) * 3 * sizeof(float));
        for (int y = y0; y <= y1; ++y) {
            const float wt = cubic_weight((static_cast<float>(y) - center) / filter_sy) * inv_w;
            const float* srow = tmp.data() + static_cast<size_t>(y) * dst_w * 3;
            for (int i = 0; i < dst_w * 3; ++i) drow[i] += wt * srow[i];
        }
        for (int i = 0; i < dst_w * 3; ++i) drow[i] = std::clamp(drow[i], 0.0f, 255.0f);
    }
}

} // namespace

bool decode_image_bytes_to_rgb(
    const uint8_t* data, size_t len,
    int& out_w, int& out_h,
    std::vector<uint8_t>& out_rgb,
    std::string* err)
{
    if (!data || len == 0 || len > (128ULL << 20)) {
        if (err) *err = "Invalid or empty image payload";
        return false;
    }
    int w = 0, h = 0, comp = 0;
    unsigned char* pixels = stbi_load_from_memory(
        data, static_cast<int>(len), &w, &h, &comp, 3);
    if (!pixels || w <= 0 || h <= 0) {
        if (err) *err = std::string("Image decode failed: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        return false;
    }
    out_w = w;
    out_h = h;
    out_rgb.assign(pixels, pixels + static_cast<size_t>(w) * h * 3);
    stbi_image_free(pixels);
    return true;
}

bool decode_image_file_to_rgb(
    const std::string& path,
    int& out_w, int& out_h,
    std::vector<uint8_t>& out_rgb,
    std::string* err)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err) *err = "Cannot open image file: " + path;
        return false;
    }
    const std::streamsize sz = f.tellg();
    if (sz <= 0 || sz > (128LL << 20)) {
        if (err) *err = "Invalid image file size: " + path;
        return false;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) {
        if (err) *err = "Failed reading image file: " + path;
        return false;
    }
    return decode_image_bytes_to_rgb(raw.data(), raw.size(), out_w, out_h, out_rgb, err);
}

bool decode_base64_image_url(
    const std::string& url_or_b64,
    std::vector<uint8_t>& out_bytes,
    std::string* err)
{
    size_t start = 0;
    if (url_or_b64.rfind("data:", 0) == 0) {
        size_t comma = url_or_b64.find(',');
        if (comma == std::string::npos) {
            if (err) *err = "Malformed data: URI (missing comma)";
            return false;
        }
        start = comma + 1;
    } else if (url_or_b64.rfind("http://", 0) == 0 || url_or_b64.rfind("https://", 0) == 0) {
        if (err) *err = "Remote http(s) image URLs are not fetched by hy41_serve; pass a data:image/...;base64,... URI";
        return false;
    }

    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };

    out_bytes.clear();
    out_bytes.reserve(((url_or_b64.size() - start) * 3) / 4 + 4);
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = start; i < url_or_b64.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(url_or_b64[i]);
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch == '=') break;
        const int8_t v = kDec[ch];
        if (v < 0) {
            if (err) *err = "Invalid base64 character in image data";
            return false;
        }
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out_bytes.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    if (out_bytes.empty()) {
        if (err) *err = "Empty base64 image payload";
        return false;
    }
    return true;
}

bool preprocess_image_rgb(
    const uint8_t* rgb, int src_w, int src_h,
    PreprocessedImage& out,
    std::string* err)
{
    int dst_h = 0, dst_w = 0;
    if (!smart_resize_hy4(src_h, src_w, dst_h, dst_w, err)) return false;

    std::vector<float> img;
    resize_rgb_bicubic(rgb, src_w, src_h, img, dst_w, dst_h);

    const int gh = dst_h / kVisPatchSize;
    const int gw = dst_w / kVisPatchSize;
    out.grid_h = gh;
    out.grid_w = gw;
    out.rows   = gh / kVisMergeSize;
    out.cols   = gw / kVisMergeSize + 1; // +1 for learned image_newline column!
    out.patches_bf16.resize(static_cast<size_t>(gh) * gw * kVisPatchDim);

    // Normalize (p / 255.0 - 0.5) / 0.5 = p * (2/255) - 1.0 and patchify in (gh, gw, C, ph, pw) order!
    constexpr float kScale = 2.0f / 255.0f;
    for (int r = 0; r < gh; ++r) {
        for (int c = 0; c < gw; ++c) {
            uint16_t* pdst = out.patches_bf16.data() + (static_cast<size_t>(r) * gw + c) * kVisPatchDim;
            for (int ch = 0; ch < 3; ++ch) {
                for (int py = 0; py < kVisPatchSize; ++py) {
                    const int iy = r * kVisPatchSize + py;
                    for (int px = 0; px < kVisPatchSize; ++px) {
                        const int ix = c * kVisPatchSize + px;
                        const float pix = img[(static_cast<size_t>(iy) * dst_w + ix) * 3 + ch];
                        pdst[(ch * kVisPatchSize + py) * kVisPatchSize + px] = f32_to_bf16_rn(pix * kScale - 1.0f);
                    }
                }
            }
        }
    }
    return true;
}

bool build_mrope_positions(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<std::pair<int, int>>& image_grids_hw,
    std::vector<int32_t>& out_pos_3n,
    int32_t& out_mrope_delta,
    std::string* err)
{
    const int N = static_cast<int>(prompt_ids.size());
    out_pos_3n.resize(static_cast<size_t>(3) * N);
    if (N == 0 || image_grids_hw.empty()) {
        for (int i = 0; i < N; ++i) {
            out_pos_3n[0 * N + i] = i;
            out_pos_3n[1 * N + i] = i;
            out_pos_3n[2 * N + i] = i;
        }
        out_mrope_delta = 0;
        return true;
    }

    std::vector<int> starts, ends;
    for (int i = 0; i < N; ++i) {
        if (prompt_ids[i] == kImageStartTokId) starts.push_back(i);
        else if (prompt_ids[i] == kImageEndTokId) ends.push_back(i);
    }
    if (starts.size() != ends.size() || starts.size() != image_grids_hw.size()) {
        if (err) *err = "Image start/end markers do not match preprocessed image count";
        return false;
    }

    int start_pos   = 0;
    int start_index = 0;
    int max_pos     = 0;
    auto set_text = [&](int from, int to) {
        for (int p = from; p < to; ++p) {
            const int v = start_index + (p - from);
            out_pos_3n[0 * N + p] = v;
            out_pos_3n[1 * N + p] = v;
            out_pos_3n[2 * N + p] = v;
            if (v > max_pos) max_pos = v;
        }
        start_index += (to - from);
    };

    for (size_t im = 0; im < starts.size(); ++im) {
        const int rows  = image_grids_hw[im].first / kVisMergeSize;
        const int cols  = image_grids_hw[im].second / kVisMergeSize + 1;
        const int count = rows * cols;
        const int begin = starts[im] + 1;
        const int end   = begin + count;
        if (end != ends[im]) {
            if (err) *err = "Image pad token count mismatch between start and end markers";
            return false;
        }
        if (start_pos < begin) set_text(start_pos, begin);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const int p = begin + r * cols + c;
                if (prompt_ids[p] != kImageTokId) {
                    if (err) *err = "Expected kImageTokId inside image placeholder span";
                    return false;
                }
                const int vt = start_index;
                const int vh = start_index + r;
                const int vw = start_index + c;
                out_pos_3n[0 * N + p] = vt;
                out_pos_3n[1 * N + p] = vh;
                out_pos_3n[2 * N + p] = vw;
                max_pos = std::max({max_pos, vt, vh, vw});
            }
        }
        start_index += std::max(rows, cols);
        start_pos = end;
    }
    if (start_pos < N) set_text(start_pos, N);
    out_mrope_delta = max_pos + 1 - N;
    return true;
}

} // namespace hy41::vision
