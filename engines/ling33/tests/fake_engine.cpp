// Replay one line of token IDs per request, using the real engine's callback order.
#include "ling33_engine.h"

#include <cstdlib>
#include <fstream>
#include <sstream>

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
Ling33Engine::Ling33Engine() = default;
Ling33Engine::~Ling33Engine() = default;
bool Ling33Engine::init(const EngineConfig& cfg, std::string*) { cfg_ = cfg; return true; }
void Ling33Engine::stop_workers() {}

bool Ling33Engine::generate(const std::vector<int32_t>& prompt, const SamplingParams& sp,
                            std::vector<int32_t>& out, StepTiming*, std::function<bool(int32_t)> cb) {
    std::ofstream log(cfg_.pack_dir + "/prompts", std::ios::app);
    for (auto id : prompt) log << id << ' ';
    log << std::endl;
    static std::ifstream replies(cfg_.pack_dir + "/replies");
    std::string line;
    if (!std::getline(replies, line)) std::abort();
    std::istringstream ids(line);
    int32_t id;
    out.clear();
    while (static_cast<int>(out.size()) < sp.max_tokens && ids >> id) {
        out.push_back(id);
        if (is_stop_token(id) || (cb && !cb(id))) break;
    }
    return true;
}
} // namespace ling33
