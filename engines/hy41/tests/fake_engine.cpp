// CPU stand-in for Hy41Engine, so the real server and tokenizer can be tested without a GPU.
// Replays the token ids in $FAKE_REPLY (one line per request, the last line repeats) and
// appends the prompt ids of each request to $FAKE_PROMPTS. $FAKE_DELAY_MS slows each token.
// $FAKE_FAIL_AFTER makes generate() fail after that many tokens. $FAKE_REUSED is the number of
// prompt tokens it says it took from an earlier turn.
#include "hy41_engine.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <thread>

namespace hy41 {
struct Hy41Engine::Workspace {};
namespace comm { DirectComm::~DirectComm() {} }
namespace engram { struct EngramProvider::Impl {}; EngramProvider::EngramProvider() {} EngramProvider::~EngramProvider() {} }
namespace vision {
void VisionEncoder::destroy() {}
bool VisionEncoder::load(const std::string&, std::string*) { return false; }
bool VisionEncoder::encode_images(const std::vector<PreprocessedImage>&, __nv_bfloat16*, int, int&, cublasHandle_t, cudaStream_t, std::string*) const { return false; }
}

ModelWeights::~ModelWeights() {}
Hy41Engine::Hy41Engine() {}
Hy41Engine::~Hy41Engine() {}
// $FAKE_SLOTS is the number of requests answered side by side. Without it they come one after the other.
bool Hy41Engine::init(const EngineConfig& cfg, std::string*) { cfg_ = cfg; cfg_.max_batch = 1;
    vision_loaded_ = std::getenv("FAKE_PICTURES") != nullptr;
    if (const char* slots = std::getenv("FAKE_SLOTS")) cfg_.max_batch = std::atoi(slots);
    return true;
}
static std::atomic<bool> busy{false};
void Hy41Engine::stop_workers() { if (busy) std::abort(); } // the real one would talk to the workers in the middle of a step

// Logs the prompt and returns the ids to replay.
static std::vector<int32_t> next_reply(const std::vector<int32_t>& prompt) {
    static int request = 0;
    std::ofstream log(std::getenv("FAKE_PROMPTS"), std::ios::app);
    for (int32_t id : prompt) log << id << ' ';
    log << std::endl;
    std::ifstream f(std::getenv("FAKE_REPLY"));
    std::string line, next;
    for (int i = 0; i <= request && std::getline(f, next); ++i) line = next;
    ++request;
    std::istringstream ids(line);
    return {std::istream_iterator<int32_t>(ids), {}};
}
static void wait_a_token() {
    if (const char* delay = std::getenv("FAKE_DELAY_MS")) std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(delay)));
}

// Side by side: each slot replays its own reply, at temperature 0 only.
static std::vector<int32_t> active;
static std::map<int, std::vector<int32_t>> slots;
bool Hy41Engine::prefill_prompt_into_active(const std::vector<int32_t>& prompt, bool need_logits, float*, int32_t* first,
                                            int*, double*, std::function<bool()> cancel) {
    if (need_logits || (cancel && cancel())) return false;
    active = next_reply(prompt);
    *first = active.at(0);
    active.erase(active.begin());
    return true;
}
bool Hy41Engine::batch_copy_from_active(int slot) { slots[slot] = active; return true; }
static void log_step(int width) {
    if (const char* path = std::getenv("FAKE_STEPS")) std::ofstream(path, std::ios::app) << width << '\n';
}
bool Hy41Engine::batch_copy_to_active(int slot) {
    log_step(0);  // switching to the full context
    active = std::move(slots.at(slot));
    return true;
}
bool Hy41Engine::forward_tokens(const int32_t*, int n, int, float*, bool, int32_t* out, bool, bool) {
    if (n != 1 || !out) return false;
    wait_a_token();
    *out = active.empty() ? kEosTokId : active.front();
    if (!active.empty()) active.erase(active.begin());
    return true;
}
bool Hy41Engine::forward_batch_step(const int32_t* ids, const int32_t*, int n, float*, int32_t* out) {
    wait_a_token();
    log_step(n);
    for (int i = 0; i < n; ++i) {
        auto& left = slots[ids[i]];
        out[i] = left.empty() ? kEosTokId : left.front();
        if (!left.empty()) left.erase(left.begin());
    }
    return true;
}
// Record what the vision encoder would see, including the order of equal-sized pictures.
bool Hy41Engine::generate_vl(const std::vector<int32_t>& prompt, const std::vector<vision::PreprocessedImage>& images,
                             const SamplingParams& sp, std::vector<int32_t>& out, StepTiming* tm,
                             std::function<bool(int32_t)> on_token) {
    if (!vision_loaded_) return false;
    std::ofstream log(std::getenv("FAKE_PICTURES"), std::ios::app);
    for (const auto& im : images) log << im.num_tokens() << ' ' << im.patches_bf16.front() << ' ';
    log << std::endl;
    return generate(prompt, sp, out, tm, on_token);
}

bool Hy41Engine::generate(const std::vector<int32_t>& prompt, const SamplingParams& sp,
                          std::vector<int32_t>& out, StepTiming* tm, std::function<bool(int32_t)> on_token) {
    busy = true;
    struct Done { ~Done() { busy = false; } } done;
    out.clear();
    // $FAKE_SAMPLING gets the seed and top_k of each request
    if (const char* f = std::getenv("FAKE_SAMPLING")) std::ofstream(f, std::ios::app) << sp.seed << ' ' << sp.top_k << std::endl;

    if (const char* path = std::getenv("FAKE_PENALTIES"))
        std::ofstream(path) << sp.repetition_penalty << ' ' << sp.presence_penalty << ' ' << sp.frequency_penalty;

    const auto reply = next_reply(prompt);
    std::vector<uint64_t> bitset;
    const char* fail = std::getenv("FAKE_FAIL_AFTER");
    for (size_t at = 0; at < reply.size(); ++at) {
        int32_t id = reply[at];
        if (fail && static_cast<int>(out.size()) >= std::atoi(fail)) return false;
        wait_a_token();
        if (sp.logit_mask_fn) {
            bitset.assign((kVocab + 63) / 64, 0ULL);
            sp.logit_mask_fn(out, bitset);
            auto is_allowed = [&](int32_t tid) {
                return tid >= 0 && tid < kVocab &&
                       ((bitset[static_cast<size_t>(tid) >> 6] >> (tid & 63)) & 1ULL) != 0ULL;
            };
            if (!is_allowed(id)) {
                for (int32_t v = 0; v < kVocab; ++v) {
                    if (is_allowed(v)) { id = v; break; }
                }
            }
        }
        out.push_back(id);
        if ((on_token && !on_token(id)) || id == kEosTokId || static_cast<int>(out.size()) >= sp.max_tokens) break;
        if (sp.should_yield && sp.should_yield()) { // go on in a slot, beside the others
            active.assign(reply.begin() + at + 1, reply.end());
            if (tm) tm->yielded = true;
            break;
        }
    }
    if (tm) {
        tm->prompt_tokens = static_cast<int>(prompt.size());
        if (const char* reused = std::getenv("FAKE_REUSED")) tm->cached_tokens = std::atoi(reused);
        tm->generated_tokens = static_cast<int>(out.size());
    }
    return true;
}
} // namespace hy41
