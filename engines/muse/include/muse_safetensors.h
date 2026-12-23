#pragma once

#include "muse_config.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace muse {

struct SafeTensorInfo {
    std::string file_path;
    std::string dtype;            // "U32", "BF16", "F16", "F32", "I32", "U8"
    std::vector<int64_t> shape;
    uint64_t data_offset = 0;     // absolute byte offset inside file_path
    uint64_t data_bytes  = 0;
};

class SafeTensorDir {
public:
    bool open(const std::string& dir_path, std::string* err = nullptr);
    bool open_single_file(const std::string& file_path, std::string* err = nullptr);

    bool contains(const std::string& name) const;
    const SafeTensorInfo* get(const std::string& name) const;
    size_t tensor_count() const { return index_.size(); }
    const std::string& dir_path() const { return dir_path_; }

    // Read a byte range [rel_off, rel_off + nbytes) of tensor `name` using pread (thread-safe!)
    bool read_slice(const std::string& name, uint64_t rel_off, void* dst, uint64_t nbytes, std::string* err = nullptr) const;
    bool read_all(const std::string& name, std::vector<uint8_t>& out, std::string* err = nullptr) const;

private:
    bool parse_safetensors_header(const std::string& file_path, std::string* err);
    std::string dir_path_;
    std::unordered_map<std::string, SafeTensorInfo> index_;
};

// Parse config.json + jang_config.json + safetensors headers and load GPU-resident Muse-Glimmer
// weights directly for `rank / world_size` (TP=1 or TP=2), automatically handling ALL JANG profiles
// (JANG_6M, JANG_4M, JANGH2, JANG_2D-CRACK, JANG_4M-CRACK, JANG_6M-CRACK, BF16)!
bool load_muse_weights(
    const std::string& model_dir,
    int rank,
    int world_size,
    MuseWeights& out,
    std::string* err = nullptr);

// Auto-discover and load bundled `dflash2/` (or explicit `drafter_dir`) for `rank / world_size`!
bool load_dflash2_weights(
    const std::string& model_dir,
    const std::string& explicit_drafter_dir,
    const MuseModelConfig& target_cfg,
    int rank,
    int world_size,
    DFlash2Weights& out,
    std::string* err = nullptr);

} // namespace muse
