// CPU only. Build with C++17 and the engine's include directory.
#include "muse_json_fsm.h"
#include <cassert>
using namespace muse::json_fsm;

int main() {
    const std::string schema = R"({"type":"object","required":["n","ok"],"properties":{"n":{"type":"integer"},"ok":{"type":"boolean"},"note":{"type":"string"}})";
    std::vector<std::string> words = {R"({"n":1,"n)", R"(":2,)", R"(ote":"x","ok":true})",
                                      R"({"n":1,"x":2,"x":3,"ok":true})",
                                      R"({"note":"x","note":"y","n":1,"ok":true})",
                                      R"({"note":"x","n":1,"ok":true})"};
    CompiledVocab vocab;
    vocab.build(words);
    for (std::string extra : {"", R"(,"additionalProperties":{"type":"integer"})",
                              R"(,"additionalProperties":false)"}) {
        auto sc = std::make_shared<CompiledSchema>();
        assert(CompiledSchema::compile_from_string(schema + extra + "}", *sc));
        BitmaskLruCache cache;
        MuseConstrainedSession session(vocab, sc, &cache, {}, {});
        std::vector<uint64_t> bits;
        auto allowed = [&](int i) { return (bits.at(0) >> i) & 1; };
        session.next_mask({}, bits);
        assert(allowed(5) && !allowed(4));
        assert(allowed(3) == (extra.find("false") == std::string::npos));
        // The key prefix can still become note, but cannot repeat n.
        session.next_mask({0}, bits);
        assert(!allowed(1) && allowed(2));
        session.next_mask({0, 2}, bits);
        assert(session.fsm().is_accepting());
    }
}
