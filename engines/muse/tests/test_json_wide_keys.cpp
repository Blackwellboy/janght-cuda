// CPU only. Build with C++17 and the engine's include directory.
#include "muse_json_fsm.h"
#include <cassert>
#include <random>
#include <set>

using namespace muse::json_fsm;
using std::string;

static string key(int i) { return "\"note_" + std::to_string(i) + "\""; }

static string schema(int n, bool open, string required) {
    string props;
    for (int i = 1; i <= n; ++i) {
        if (i > 1) props += ",";
        props += key(i) + R"(:{"type":"string"})";
    }
    return R"({"type":"object","properties":{)" + props + R"(},"required":[)" + required +
           (open ? "]}" : R"(],"additionalProperties":false})");
}

static auto compile(const string& spec) {
    auto s = std::make_shared<CompiledSchema>();
    assert(CompiledSchema::compile_from_string(spec, *s));
    return s;
}

template<class Schema>
static bool accepts(const Schema& s, const string& text) {
    JsonSchemaFsm f(s);
    return f.feed_string(text) && f.is_accepting();
}

// Always prefer note_70, then the other optional keys, then closing early.
// The mask must force note_1 last and allow the stop token.
static void generate(bool open) {
    auto s = compile(schema(70, open, key(1)));
    std::vector<string> words{"", "{", "}", ","};
    for (int i = 1; i <= 70; ++i) words.push_back(key(i) + ":\"\"");
    CompiledVocab vocab;
    SpecialTokenIds ids;
    ids.eos = 0;
    std::vector<uint8_t> special(words.size());
    special[0] = 1;
    vocab.build(words, special, ids);
    BitmaskLruCache cache;
    MuseConstrainedSession session(vocab, s, &cache, {}, {0});
    std::vector<int32_t> out;
    std::vector<uint64_t> bits;
    auto allowed = [&](int t) { return (bits.at(t / 64) >> (t % 64)) & 1; };
    string answer;
    for (int step = 0; step < 160; ++step) {
        session.next_mask(out, bits);
        // Tokens 4 through 73 encode note_1 through note_70 with their values.
        int t = 73;
        while (t > 4 && !allowed(t)) --t;
        if (t == 4 && allowed(2)) t = 2;
        while (t && !allowed(t)) --t;
        assert(allowed(t));
        if (!t) {
            assert(out.size() == 141 && out.back() == 2 && out[139] == 4);
            assert(accepts(s, answer));
            return;
        }
        answer += words[t];
        out.push_back(t);
    }
    assert(false && "repeated a key to the token limit");
}

int main() {
    std::mt19937 rng(42);
    for (bool open : {true, false}) {
        generate(open);
        for (int n : {64, 65, 70, 128, 129, 300}) {
            auto spec = schema(n, open, key(n));
            auto s = compile(spec);
            string last = key(n) + ":\"\"";
            assert(!accepts(s, "{}") && accepts(s, "{" + last + "}"));
            assert(!accepts(s, "{" + last + "," + last + "}"));
            if (n > 70) assert(accepts(s, R"({"note_7":"","note_70":"",)" + last + "}"));
            for (int round = 0; round < 80; ++round) {
                std::set<string> seen;
                bool valid = true;
                string text = "{";
                int count = rng() % 24;
                for (int i = 0; i <= count; ++i) {
                    int id = i == count ? n : 1 + rng() % (n + (open ? 2 : 0));
                    if (id <= n && !seen.insert(key(id)).second) valid = false;
                    if (i) text += ",";
                    text += key(id) + ":\"\"";
                }
                assert(accepts(s, text + "}") == valid);
            }
        }
        string required, fields;
        for (int i = 1; i <= 129; ++i) {
            if (i > 1) required += ",";
            required += key(i);
            fields += "," + key(i) + ":\"\"";
        }
        auto s = compile(schema(129, open, required));
        assert(accepts(s, "{" + fields.substr(1) + "}"));
        assert(!accepts(s, "{" + fields.substr(1, fields.rfind(',') - 1) + "}"));
        string row = schema(70, open, key(70));
        string pair = R"({"note_7":"","note_70":""})";
        auto nested = compile(R"({"type":"object","properties":{"note_70":{"type":"array","items":)" + row + "}}}");
        assert(accepts(nested, R"({"note_70":[)" + pair + "," + pair + "]}"));
        for (string op : {"anyOf", "oneOf"}) {
            auto choice = compile("{\"" + op + "\":[" + row + R"(,{"type":"null"}]})");
            assert(accepts(choice, pair));
            assert(!accepts(choice, R"({"note_70":"","note_70":""})"));
        }
    }
    auto s = compile(schema(5, true, ""));
    assert(accepts(s, R"({"x":"","x":""})"));
    assert(!accepts(s, R"({"note_1":"","note_1":""})"));
    auto wide = compile(schema(70, true, key(1)));
    assert(accepts(wide, R"({"note_\u00370":"","note_1":""})"));
    assert(!accepts(wide, R"({"note_\u00370":"","note_70":"","note_1":""})"));
    assert(accepts(wide, R"({"note_1":"","note_700":"","note_700":""})"));
    // Later values have their own types too.
    assert(!accepts(wide, R"({"note_1":"","note_70":42})"));
    auto required_only = compile(schema(64, true, R"("last")"));
    assert(!accepts(required_only, "{}"));
    assert(accepts(required_only, R"({"last":1})"));
    // Both the array and a field in each item are past the first word.
    auto spec = schema(70, true, key(1));
    spec.replace(spec.rfind(R"({"type":"string"})"), string(R"({"type":"string"})").size(),
                 R"({"type":"array","items":{"oneOf":[)" + schema(70, true, key(70)) + R"(,{"type":"null"}]}})");
    auto late_rows = compile(spec);
    string start = R"({"note_1":"","note_70":[)";
    string row = R"({"note_70":""})";
    assert(accepts(late_rows, start + row + "," + row + "]}"));
    assert(accepts(late_rows, start + row + ",null]}"));
    assert(!accepts(late_rows, start + row + ",{}]}"));
    assert(!accepts(late_rows, start + R"({"note_70":"","note_70":""}]})"));
    assert(!accepts(late_rows, R"({"note_1":"","note_70":42})"));
    // An alternative without field names keeps taking every object or array.
    auto late = [](string value) {
        auto s = schema(70, true, "");
        const string text = R"({"type":"string"})";
        return compile(s.replace(s.rfind(text), text.size(), value));
    };
    string item = R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})";
    for (string free : {R"({"type":"object"})", R"({"type":"object","properties":{}})", "{}",
                        R"({"anyOf":[{"type":"object"},{"type":"null"}]})"}) {
        assert(accepts(late(R"({"anyOf":[)" + item + "," + free + "]}"), R"({"note_70":{}})"));
        assert(accepts(late(R"({"anyOf":[)" + free + "," + item + "]}"), R"({"note_70":{"b":1}})"));
    }
    string rows = R"({"type":"array","items":)" + item + "}";
    auto lists = late(R"({"anyOf":[)" + rows + R"(,{"type":"array","items":{"type":"integer"}}]})");
    assert(accepts(lists, R"({"note_70":[1]})"));
    auto mixed = late(R"({"anyOf":[)" + item + R"(,{"type":"array"}]})");
    assert(accepts(mixed, R"({"note_70":[1]})"));
    assert(!accepts(mixed, R"({"note_70":{"a":1,"a":1}})"));
    assert(!accepts(late(item), R"({"note_70":{}})"));
    // The type for extra fields does not apply to a declared one.
    auto extra = schema(70, true, "");
    extra.replace(extra.rfind('}'), 1, R"(,"additionalProperties":{"type":"integer"}})");
    auto typed = compile(extra);
    assert(accepts(typed, R"({"note_70":"","x":1})"));
    assert(!accepts(typed, R"({"note_70":"","x":""})"));
    // A required name after the 64th moves note_64 out of the first 64. It keeps its type.
    auto moved = compile(schema(65, true, key(65)));
    assert(accepts(moved, R"({"note_64":"","note_65":""})"));
    assert(!accepts(moved, R"({"note_64":1,"note_65":""})"));
}
