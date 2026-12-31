// Replay one line of token IDs per request, using the real engine's callback order.
// A negative ID pauses for that many milliseconds. $FAKE_REUSED is the number of prompt
// tokens it says it took from an earlier turn.
#include "ling33_engine.h"

#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <sstream>
#include <thread>

// Keep the wall clock fixed so two test servers can reply in the same second.
extern "C" std::time_t time(std::time_t* out) noexcept {
    constexpr std::time_t now = 1700000000;
    if (out) *out = now;
    return now;
}

namespace ling33 {
namespace comm { DirectComm::~DirectComm() = default; }
namespace kernels {
void Mxfp8Workspace::destroy() {}
void MoeScratch::destroy() {}
void KdaPrefillScratch::destroy() {}
void MlaScratch::destroy() {}
}
void ModelWeights::destroy() {}
struct Ling33Engine::Workspace {};
struct Ling33Engine::BatchScheduler {};
Ling33Engine::Ling33Engine() = default;
Ling33Engine::~Ling33Engine() = default;
bool Ling33Engine::init(const EngineConfig& cfg, std::string*) { cfg_ = cfg; return true; }
void Ling33Engine::stop_workers() {}

bool Ling33Engine::generate(const std::vector<int32_t>& prompt, const SamplingParams& sp,
                            std::vector<int32_t>& out, StepTiming* tm, std::function<bool(int32_t)> cb) {
    if (const char* reused = std::getenv("FAKE_REUSED"); reused && tm) tm->cached_tokens = std::atoi(reused);
    std::ofstream log(cfg_.pack_dir + "/prompts", std::ios::app);
    for (auto id : prompt) log << id << ' ';
    log << std::endl;
    std::ofstream(cfg_.pack_dir + "/seeds", std::ios::app) << sp.seed << std::endl;
    std::ofstream(cfg_.pack_dir + "/sampling", std::ios::app)
        << sp.temperature << ' ' << sp.top_p << ' ' << sp.top_k << ' ' << sp.max_tokens << std::endl;
    std::ofstream(cfg_.pack_dir + "/save_lens", std::ios::app) << sp.save_len << std::endl;
    std::ofstream first(cfg_.pack_dir + "/first_bytes", std::ios::app);
    if (sp.logit_mask_fn) {
        std::vector<uint64_t> bits;
        sp.logit_mask_fn({}, bits);
        for (int i = 0; i < 256; ++i)
            if ((bits.at(i / 64) >> (i % 64)) & 1) first << i << ' ';
    }
    first << std::endl;
    static std::ifstream replies(cfg_.pack_dir + "/replies");
    std::string line;
    if (!std::getline(replies, line)) std::abort();
    std::istringstream ids(line);
    int32_t id;
    out.clear();
    while (static_cast<int>(out.size()) < sp.max_tokens && ids >> id) {
        if (id < 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(-id));
            if (out.empty() && sp.cancel_prefill && sp.cancel_prefill()) break;
            continue;
        }
        out.push_back(id);
        if (is_stop_token(id) || (cb && !cb(id))) break;
    }
    std::ofstream(cfg_.pack_dir + "/generated", std::ios::app) << out.size() << std::endl;
    return true;
}
} // namespace ling33
