// CPU-only C++17 unit tests for Compiled JSON Schema FSM, 256-slot FNV-1a Bitmask LRU,
// tokenizer.json loader, and Muse channel-aware constrained decoding controller.
//
// Build & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -I engines/muse/include \
//       engines/muse/tests/test_json_fsm.cpp -o /tmp/test_json_fsm && /tmp/test_json_fsm

#include "muse_json_fsm.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace muse::json_fsm;

static int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond);         \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

static bool matches_schema(const std::string& schema_json, const std::string& instance) {
    CompiledSchema cs;
    std::string err;
    if (!CompiledSchema::compile_from_string(schema_json, cs, &err)) {
        std::fprintf(stderr, "Schema compile error: %s\n", err.c_str());
        return false;
    }
    auto ptr = std::make_shared<const CompiledSchema>(std::move(cs));
    JsonSchemaFsm fsm(ptr);
    if (!fsm.feed_string(instance)) return false;
    return fsm.is_accepting();
}

static bool bit_is_set(const std::vector<uint64_t>& bs, int32_t tid) {
    if (tid < 0) return false;
    const size_t w = static_cast<size_t>(tid) >> 6;
    if (w >= bs.size()) return false;
    return ((bs[w] >> (static_cast<unsigned>(tid) & 63u)) & 1ULL) != 0ULL;
}

static void test_primitives() {
    // integer
    CHECK(matches_schema(R"({"type":"integer"})", "0"));
    CHECK(matches_schema(R"({"type":"integer"})", "-0"));
    CHECK(matches_schema(R"({"type":"integer"})", "42"));
    CHECK(matches_schema(R"({"type":"integer"})", "-123456"));
    CHECK(matches_schema(R"({"type":"integer"})", "  99 \n"));
    CHECK(!matches_schema(R"({"type":"integer"})", "01"));
    CHECK(!matches_schema(R"({"type":"integer"})", "-01"));
    CHECK(!matches_schema(R"({"type":"integer"})", "1.5"));
    CHECK(!matches_schema(R"({"type":"integer"})", "1e2"));
    CHECK(!matches_schema(R"({"type":"integer"})", "-"));
    CHECK(!matches_schema(R"({"type":"integer"})", "+5"));
    CHECK(!matches_schema(R"({"type":"integer"})", "\"42\""));

    // number
    CHECK(matches_schema(R"({"type":"number"})", "0"));
    CHECK(matches_schema(R"({"type":"number"})", "3.14159"));
    CHECK(matches_schema(R"({"type":"number"})", "-0.5"));
    CHECK(matches_schema(R"({"type":"number"})", "1e10"));
    CHECK(matches_schema(R"({"type":"number"})", "-2.5E-3"));
    CHECK(matches_schema(R"({"type":"number"})", "6.022e+23"));
    CHECK(!matches_schema(R"({"type":"number"})", "01"));
    CHECK(!matches_schema(R"({"type":"number"})", "1."));
    CHECK(!matches_schema(R"({"type":"number"})", ".5"));
    CHECK(!matches_schema(R"({"type":"number"})", "1e"));
    CHECK(!matches_schema(R"({"type":"number"})", "1e+"));

    // boolean
    CHECK(matches_schema(R"({"type":"boolean"})", "true"));
    CHECK(matches_schema(R"({"type":"boolean"})", "false"));
    CHECK(!matches_schema(R"({"type":"boolean"})", "True"));
    CHECK(!matches_schema(R"({"type":"boolean"})", "1"));
    CHECK(!matches_schema(R"({"type":"boolean"})", "\"true\""));

    // null
    CHECK(matches_schema(R"({"type":"null"})", "null"));
    CHECK(!matches_schema(R"({"type":"null"})", "None"));
    CHECK(!matches_schema(R"({"type":"null"})", "0"));

    // string
    CHECK(matches_schema(R"({"type":"string"})", R"("")"));
    CHECK(matches_schema(R"({"type":"string"})", R"("hello world")"));
    CHECK(matches_schema(R"({"type":"string"})", R"("quote \" slash \\ nl \n tab \t uni \u00e9")"));
    CHECK(!matches_schema(R"({"type":"string"})", "\"unescaped\nnewline\""));
    CHECK(!matches_schema(R"({"type":"string"})", R"("bad \q escape")"));
    CHECK(!matches_schema(R"({"type":"string"})", R"("bad \u123g")"));
    CHECK(!matches_schema(R"({"type":"string"})", R"("unterminated)"));

    // type arrays
    CHECK(matches_schema(R"({"type":["string","null"]})", R"("ok")"));
    CHECK(matches_schema(R"({"type":["string","null"]})", "null"));
    CHECK(!matches_schema(R"({"type":["string","null"]})", "123"));
    CHECK(matches_schema(R"({"type":["integer","boolean"]})", "7"));
    CHECK(matches_schema(R"({"type":["integer","boolean"]})", "false"));
    CHECK(!matches_schema(R"({"type":["integer","boolean"]})", "7.5"));
}

static void test_object_required_and_additional() {
    const std::string strict_obj = R"({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age":  {"type": "integer"},
            "note": {"type": ["string", "null"]}
        },
        "required": ["name", "age"],
        "additionalProperties": false
    })";

    CHECK(matches_schema(strict_obj, R"({"name":"Ada","age":36})"));
    CHECK(matches_schema(strict_obj, R"({"age":36, "name":"Ada", "note":null})"));
    CHECK(matches_schema(strict_obj, R"({"note":"hi","age":1,"name":"x"})"));
    // Missing required property -> rejected
    CHECK(!matches_schema(strict_obj, R"({})"));
    CHECK(!matches_schema(strict_obj, R"({"name":"Ada"})"));
    CHECK(!matches_schema(strict_obj, R"({"age":36,"note":"x"})"));
    // Duplicate property -> rejected under additionalProperties: false
    CHECK(!matches_schema(strict_obj, R"({"name":"Ada","name":"Grace","age":36})"));
    // Unknown property -> rejected under additionalProperties: false
    CHECK(!matches_schema(strict_obj, R"({"name":"Ada","age":36,"extra":1})"));
    // Trailing comma -> rejected
    CHECK(!matches_schema(strict_obj, R"({"name":"Ada","age":36,})"));
    // Wrong value type -> rejected
    CHECK(!matches_schema(strict_obj, R"({"name":"Ada","age":36.5})"));

    // Check high bits of 64-bit required_mask / seen_mask (60 properties!)
    std::string big_schema = R"({"type":"object","properties":{)";
    std::string big_req = R"(],"required":[)";
    std::string valid_obj = "{";
    std::string missing_last = "{";
    for (int i = 0; i < 60; ++i) {
        if (i) { big_schema += ","; valid_obj += ","; }
        std::string k = "k" + std::to_string(i);
        big_schema += "\"" + k + "\":{\"type\":\"integer\"}";
        valid_obj += "\"" + k + "\":" + std::to_string(i);
        if (i < 59) {
            if (i) missing_last += ",";
            missing_last += "\"" + k + "\":" + std::to_string(i);
        }
    }
    big_schema += R"(},"required":["k0","k31","k59"],"additionalProperties":false})";
    valid_obj += "}";
    missing_last += "}";
    CHECK(matches_schema(big_schema, valid_obj));
    CHECK(!matches_schema(big_schema, missing_last)); // k59 (bit 59) missing!
    CHECK(matches_schema(big_schema, R"({"k59":1,"k31":2,"k0":3})"));
    CHECK(!matches_schema(big_schema, R"({"k31":2,"k0":3})"));

    // additionalProperties: true and subschema
    const std::string add_sub = R"({
        "type": "object",
        "properties": {"id": {"type": "string"}},
        "required": ["id"],
        "additionalProperties": {"type": "integer"}
    })";
    CHECK(matches_schema(add_sub, R"({"id":"abc","score":10,"rank":2})"));
    CHECK(!matches_schema(add_sub, R"({"id":"abc","score":"not_int"})"));
    CHECK(!matches_schema(add_sub, R"({"score":10})")); // required id missing
}

static void test_empty_property_name() {
    auto schema = std::make_shared<CompiledSchema>();
    CHECK(CompiledSchema::compile_from_string(R"({
        "type":"object","properties":{"":{"type":"integer"}},
        "required":[""],"additionalProperties":false
    })", *schema));

    CompiledVocab vocab;
    vocab.build({R"({"":7})", R"({"x":7})", R"(":)", R"(":7})", R"(":"7"})"});
    JsonSchemaFsm fsm(schema);
    std::vector<uint64_t> mask;
    vocab.compute_allowed_bitset(fsm, {}, nullptr, mask);
    CHECK(bit_is_set(mask, 0) && !bit_is_set(mask, 1));
    CHECK(fsm.feed_string(R"({")"));
    vocab.compute_allowed_bitset(fsm, {}, nullptr, mask);
    CHECK(bit_is_set(mask, 2) && bit_is_set(mask, 3) && !bit_is_set(mask, 4));
    CHECK(fsm.feed_string(R"(":7})") && fsm.is_accepting());

    const std::string open = R"({"type":"object","properties":{"":{"type":"integer"}},"required":[""]})";
    CHECK(matches_schema(open, R"({"label":"items","":7})"));
    CHECK(!matches_schema(open, R"({"label":"items"})"));
    CHECK(!matches_schema(open, R"({"":"7"})"));
}

static void test_enum_const_array_anyof_ref_json_object() {
    // enum + prefix overlap
    const std::string enum_s = R"({"enum":["red","green","blue","a","ab",1,10,true,null]})";
    CHECK(matches_schema(enum_s, R"("red")"));
    CHECK(matches_schema(enum_s, R"("a")"));
    CHECK(matches_schema(enum_s, R"("ab")"));
    CHECK(matches_schema(enum_s, "1"));
    CHECK(matches_schema(enum_s, "10"));
    CHECK(matches_schema(enum_s, "true"));
    CHECK(matches_schema(enum_s, "null"));
    CHECK(!matches_schema(enum_s, R"("yellow")"));
    CHECK(!matches_schema(enum_s, "100"));
    CHECK(!matches_schema(enum_s, "2"));
    CHECK(!matches_schema(enum_s, "false"));

    // enum inside object (verifies numeric prefix overlap [1, 10] with closing delimiter '}')
    const std::string enum_in_obj = R"({
        "type":"object",
        "properties":{"v":{"enum":[1,10]}},
        "required":["v"],
        "additionalProperties":false
    })";
    CHECK(matches_schema(enum_in_obj, R"({"v":1})"));
    CHECK(matches_schema(enum_in_obj, R"({"v":10})"));
    CHECK(!matches_schema(enum_in_obj, R"({"v":100})"));
    CHECK(!matches_schema(enum_in_obj, R"({"v":11})"));

    // const
    CHECK(matches_schema(R"({"const":"exact"})", R"("exact")"));
    CHECK(!matches_schema(R"({"const":"exact"})", R"("other")"));

    // array / items + minItems / maxItems
    const std::string arr_s = R"({
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
            "additionalProperties": false
        },
        "minItems": 1,
        "maxItems": 2
    })";
    CHECK(!matches_schema(arr_s, "[]"));
    CHECK(matches_schema(arr_s, R"([{"x":1}])"));
    CHECK(matches_schema(arr_s, R"([{"x":1},{"x":2}])"));
    CHECK(!matches_schema(arr_s, R"([{"x":1},{"x":2},{"x":3}])"));
    CHECK(!matches_schema(arr_s, R"([{"x":1},])"));

    // anyOf / oneOf with shared '{' prefix!
    const std::string anyof_s = R"({
        "anyOf": [
            {"type":"object","properties":{"kind":{"const":"ok"},"val":{"type":"integer"}},"required":["kind","val"],"additionalProperties":false},
            {"type":"object","properties":{"kind":{"const":"err"},"msg":{"type":"string"}},"required":["kind","msg"],"additionalProperties":false}
        ]
    })";
    CHECK(matches_schema(anyof_s, R"({"kind":"ok","val":42})"));
    CHECK(matches_schema(anyof_s, R"({"kind":"err","msg":"boom"})"));
    CHECK(!matches_schema(anyof_s, R"({"kind":"ok","msg":"wrong"})"));
    CHECK(!matches_schema(anyof_s, R"({"kind":"err","val":42})"));

    // oneOf
    const std::string oneof_s = R"({"oneOf":[{"type":"string"},{"type":"integer"}]})";
    CHECK(matches_schema(oneof_s, R"("hello")"));
    CHECK(matches_schema(oneof_s, "99"));
    CHECK(!matches_schema(oneof_s, "true"));

    // $defs / $ref (recursive tree!)
    const std::string ref_s = R"({
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "v": {"type": "integer"},
                    "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}
                },
                "required": ["v"],
                "additionalProperties": false
            }
        },
        "$ref": "#/$defs/Node"
    })";
    CHECK(matches_schema(ref_s, R"({"v":1,"next":{"v":2,"next":null}})"));
    CHECK(!matches_schema(ref_s, R"({"v":1,"next":{"v":"bad"}})"));

    // Plain json_object mode & response_format helpers
    CompiledSchema jo;
    bool active = false;
    std::string err;
    CHECK(CompiledSchema::compile_from_response_format(R"({"type":"text"})", jo, active, &err));
    CHECK(!active);
    CHECK(CompiledSchema::compile_from_response_format(R"({"type":"json_object"})", jo, active, &err));
    CHECK(active);
    {
        auto p = std::make_shared<const CompiledSchema>(std::move(jo));
        JsonSchemaFsm f1(p);
        CHECK(f1.feed_string(R"({"a":[1,true,null,{"b":"hi"}],"c":-3.5e2})"));
        CHECK(f1.is_accepting());
        JsonSchemaFsm f2(p);
        CHECK(!f2.feed_string("[1, 2, 3]")); // top-level array rejected by json_object!
    }
    // Responses API text.format (top-level schema) AND Chat Completions (json_schema.schema)
    CHECK(CompiledSchema::compile_from_response_format(
        R"({"type":"json_schema","name":"ans","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}})",
        jo, active, &err));
    CHECK(active);
    CHECK(CompiledSchema::compile_from_response_format(
        R"({"type":"json_schema","json_schema":{"name":"ans","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}})",
        jo, active, &err));
    CHECK(active);
    CHECK(!CompiledSchema::compile_from_response_format(R"({"type":"json_schema"})", jo, active, &err));
}

static CompiledVocab make_test_vocab(SpecialTokenIds& out_sids) {
    // 0..127: single ASCII bytes (printable + whitespace + control)
    // 128..143: multi-byte BPE-like pieces
    // 144..148: special Muse channel & stop tokens
    std::vector<std::string> toks;
    std::vector<uint8_t> sp;
    for (int b = 0; b < 128; ++b) {
        toks.push_back(std::string(1, static_cast<char>(b)));
        sp.push_back(0);
    }
    const std::vector<std::string> multi = {
        R"({"name":")",     // 128
        R"(","age":)",      // 129
        R"(42})",           // 130
        "hello",            // 131
        " world",           // 132
        R"("})",            // 133
        " to=self",         // 134
        " to=user",         // 135
        "assistant",        // 136
        "thinking...",      // 137
        R"(,{"x":)",        // 138
        R"(1})",            // 139
        "true}",            // 140
        R"("extra":1})",    // 141
        "bad\nstr",         // 142 (contains raw control byte 0x0A)
        R"(\"escaped\")",   // 143
    };
    for (const auto& m : multi) {
        toks.push_back(m);
        sp.push_back(0);
    }
    out_sids.start   = static_cast<int32_t>(toks.size()); toks.push_back(""); sp.push_back(1); // 144 <|start|>
    out_sids.message = static_cast<int32_t>(toks.size()); toks.push_back(""); sp.push_back(1); // 145 <|message|>
    out_sids.eom     = static_cast<int32_t>(toks.size()); toks.push_back(""); sp.push_back(1); // 146 <|eom|>
    out_sids.eot     = static_cast<int32_t>(toks.size()); toks.push_back(""); sp.push_back(1); // 147 <|eot|>
    out_sids.eos     = static_cast<int32_t>(toks.size()); toks.push_back(""); sp.push_back(1); // 148 <|end_of_text|>

    toks.push_back("\",\n  \"age\":"); sp.push_back(0);   // 149
    toks.push_back("end\"\r\n,\t"); sp.push_back(0);      // 150
    toks.push_back("\\\"\n"); sp.push_back(0);            // 151, escaped quote
    toks.push_back("\",\n  \"extra\":"); sp.push_back(0); // 152, unknown key

    CompiledVocab vocab;
    vocab.build(std::move(toks), std::move(sp), out_sids);
    return vocab;
}

static void test_quoted_property() {
    auto schema = std::make_shared<CompiledSchema>();
    CHECK(CompiledSchema::compile_from_string(R"({
        "type":"object","additionalProperties":false,
        "properties":{"size \"in\"":{"type":"integer"},"size":{"type":"string"}},
        "required":["size \"in\""]
    })", *schema));

    CompiledVocab vocab;
    vocab.build({R"({"size \)", R"("in\"":)", R"({"size \"in\"":)", R"(12})", R"("large"})"});
    JsonSchemaFsm fsm(schema);
    std::vector<uint64_t> mask;
    vocab.compute_allowed_bitset(fsm, {}, nullptr, mask);
    CHECK(bit_is_set(mask, 2)); // One token through the colon
    CHECK(fsm.feed_string(vocab.token_bytes(0)));
    vocab.compute_allowed_bitset(fsm, {}, nullptr, mask);
    CHECK(bit_is_set(mask, 1)); // Split just before the escaped quote
    CHECK(fsm.feed_string(vocab.token_bytes(1)));
    vocab.compute_allowed_bitset(fsm, {}, nullptr, mask);
    CHECK(bit_is_set(mask, 3) && !bit_is_set(mask, 4));
    CHECK(fsm.feed_string(vocab.token_bytes(3)) && fsm.is_accepting());
}

static void test_bitmask_parity_and_lru() {
    SpecialTokenIds sids;
    CompiledVocab vocab = make_test_vocab(sids);
    BitmaskLruCache cache;

    const std::string schema_str = R"({
        "type":"object",
        "properties":{"name":{"type":"string"},"age":{"type":"integer"}},
        "required":["name","age"],
        "additionalProperties":false
    })";
    CompiledSchema cs;
    CHECK(CompiledSchema::compile_from_string(schema_str, cs));
    auto sp = std::make_shared<const CompiledSchema>(std::move(cs));
    JsonSchemaFsm fsm(sp);

    const std::vector<int32_t> stops = {sids.eot, sids.eos};
    std::vector<uint64_t> mask;

    auto verify_mask_exact = [&]() {
        vocab.compute_allowed_bitset(fsm, stops, &cache, mask);
        const bool acc = fsm.is_accepting();
        for (int32_t tid = 0; tid < vocab.vocab_size(); ++tid) {
            bool expected = false;
            if (vocab.is_special(tid)) {
                expected = acc && (tid == sids.eot || tid == sids.eos);
            } else {
                const std::string& tb = vocab.token_bytes(tid);
                expected = !tb.empty() && fsm.can_accept_bytes(fsm.state(), tb.data(), tb.size());
            }
            CHECK(bit_is_set(mask, tid) == expected);
        }
    };

    // Step 0: initial state -> '{', whitespace, and token 128 (`{"name":"`) allowed; '}' and eot disallowed!
    verify_mask_exact();
    CHECK(bit_is_set(mask, '{'));
    CHECK(bit_is_set(mask, 128));
    CHECK(!bit_is_set(mask, '}'));
    CHECK(!bit_is_set(mask, sids.eot));
    CHECK(cache.misses() == 1 && cache.hits() == 0);

    // Feed token 128 (`{"name":"`) -> now in StrBody!
    CHECK(fsm.feed_string(vocab.token_bytes(128)));
    verify_mask_exact();
    CHECK(bit_is_set(mask, 131)); // "hello"
    CHECK(bit_is_set(mask, 132)); // " world"
    CHECK(bit_is_set(mask, 129)); // `","age":`
    CHECK(bit_is_set(mask, 143)); // `\"escaped\"`
    CHECK(!bit_is_set(mask, 142)); // "bad\nstr" contains raw 0x0A -> rejected!
    CHECK(!bit_is_set(mask, 133)); // `"}` rejected because required `age` not yet seen!

    // Feed "hello" (131) -> STILL in exact same StrBody state -> MUST be an LRU CACHE HIT!
    uint64_t hits_before = cache.hits();
    CHECK(fsm.feed_string(vocab.token_bytes(131)));
    verify_mask_exact();
    CHECK(cache.hits() == hits_before + 1);

    // Feed " world" (132) -> ANOTHER LRU CACHE HIT!
    CHECK(fsm.feed_string(vocab.token_bytes(132)));
    verify_mask_exact();
    CHECK(cache.hits() == hits_before + 2);

    // Feed `","age":` (129) -> expects integer!
    CHECK(fsm.feed_string(vocab.token_bytes(129)));
    verify_mask_exact();
    CHECK(bit_is_set(mask, 130)); // `42}`
    CHECK(!bit_is_set(mask, 140)); // `true}` rejected (age is integer!)
    CHECK(!bit_is_set(mask, sids.eot));

    // Feed `42}` (130) -> complete object! EOT & EOS now allowed; non-ws disallowed!
    CHECK(fsm.feed_string(vocab.token_bytes(130)));
    verify_mask_exact();
    CHECK(fsm.is_accepting());
    CHECK(bit_is_set(mask, sids.eot));
    CHECK(bit_is_set(mask, sids.eos));
    CHECK(bit_is_set(mask, '\n'));
    CHECK(!bit_is_set(mask, 'a'));

    // Verify 256-slot LRU bound & eviction behavior directly
    BitmaskLruCache lru;
    std::vector<uint64_t> dummy(4, 0x1234ULL);
    for (uint64_t i = 0; i < 300; ++i) {
        dummy[0] = i;
        lru.put(1ULL, i, dummy);
    }
    CHECK(lru.size() == BitmaskLruCache::kMaxSlots);
    CHECK(lru.size() == 256);
    std::vector<uint64_t> got;
    // Earliest 44 entries (0..43) must have been evicted; 44..299 must hit!
    CHECK(!lru.get(1ULL, 0ULL, got));
    CHECK(!lru.get(1ULL, 43ULL, got));
    CHECK(lru.get(1ULL, 44ULL, got));
    CHECK(got[0] == 44ULL);
    CHECK(lru.get(1ULL, 299ULL, got));
    CHECK(got[0] == 299ULL);
}

static void test_muse_channel_and_tokenizer_json() {
    SpecialTokenIds sids;
    CompiledVocab vocab = make_test_vocab(sids);
    BitmaskLruCache cache;

    CompiledSchema cs;
    CHECK(CompiledSchema::compile_from_string(
        R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false})",
        cs));
    auto sp = std::make_shared<const CompiledSchema>(std::move(cs));

    // 1. Prompt ends with `<|start|>assistant` -> channel header waits for `to=user<|message|>`!
    std::vector<int32_t> prompt = {'h', 'i', sids.start, 136};
    MuseConstrainedSession sess(vocab, sp, &cache, prompt, {sids.eot, sids.eos});
    CHECK(sess.phase() == MuseConstrainedSession::ChannelPhase::Header);

    std::vector<int32_t> gen;
    std::vector<uint64_t> mask;

    // Step 0: still in Header -> unconstrained (empty mask)
    sess.next_mask(gen, mask);
    CHECK(mask.empty());

    // Model emits ` to=self<|message|>thinking...<|eom|><|start|>assistant to=user<|message|>`
    gen.push_back(134); // " to=self"
    sess.next_mask(gen, mask);
    CHECK(mask.empty());

    gen.push_back(sids.message); // <|message|> -> enters SkipChannel (thinking)
    sess.next_mask(gen, mask);
    CHECK(sess.phase() == MuseConstrainedSession::ChannelPhase::SkipChannel);
    CHECK(mask.empty());

    gen.push_back(137); // "thinking..."
    sess.next_mask(gen, mask);
    CHECK(mask.empty());

    gen.push_back(sids.eom); // <|eom|> -> back to Header
    sess.next_mask(gen, mask);
    CHECK(sess.phase() == MuseConstrainedSession::ChannelPhase::Header);
    CHECK(mask.empty());

    gen.push_back(sids.start);
    gen.push_back(136); // "assistant"
    gen.push_back(135); // " to=user"
    sess.next_mask(gen, mask);
    CHECK(mask.empty());

    gen.push_back(sids.message); // <|message|> -> JsonActive!
    sess.next_mask(gen, mask);
    CHECK(sess.phase() == MuseConstrainedSession::ChannelPhase::JsonActive);
    CHECK(!mask.empty());
    CHECK(bit_is_set(mask, 128)); // `{"name":"` allowed
    CHECK(!bit_is_set(mask, 137)); // "thinking..." disallowed!
    CHECK(!bit_is_set(mask, sids.eot));

    // Emit valid JSON tokens
    gen.push_back(128); // `{"name":"`
    gen.push_back(131); // `hello`
    sess.next_mask(gen, mask);
    CHECK(bit_is_set(mask, 149));
    CHECK(bit_is_set(mask, 150));
    CHECK(!bit_is_set(mask, 151));
    CHECK(!bit_is_set(mask, 152));
    gen.push_back(149); // close the string and start the next field on a new line
    gen.push_back(130); // `42}`
    sess.next_mask(gen, mask);
    CHECK(sess.fsm().is_accepting());
    CHECK(bit_is_set(mask, sids.eot));
    CHECK(bit_is_set(mask, sids.eos));
    // EOM separates messages. If generation continues, a second message
    // would append unchecked text to the completed JSON value.
    CHECK(!bit_is_set(mask, sids.eom));

    MuseConstrainedSession stop_at_eom(vocab, sp, &cache, prompt, {sids.eot, sids.eos, sids.eom});
    stop_at_eom.next_mask(gen, mask);
    CHECK(bit_is_set(mask, sids.eom));
    sess.next_mask(gen, mask);
    CHECK(!bit_is_set(mask, sids.eom));

    // Offer a tool. Its own body is free, but a second visible message
    // cannot append prose or start another JSON value.
    MuseConstrainedSession tools(vocab, sp, &cache, prompt, {sids.eot, sids.eos}, true);
    tools.next_mask(gen, mask);
    CHECK(bit_is_set(mask, sids.eom));
    gen.insert(gen.end(), {sids.eom, sids.start, 136, ' ', 't', 'o', '=', 'f', sids.message});
    tools.next_mask(gen, mask);
    CHECK(tools.phase() == MuseConstrainedSession::ChannelPhase::SkipChannel);
    CHECK(mask.empty());
    gen.insert(gen.end(), {'{', '}', sids.eom, sids.start, 136, 135, sids.message});
    tools.next_mask(gen, mask);
    CHECK(bit_is_set(mask, sids.eot));
    CHECK(!bit_is_set(mask, 'x'));
    CHECK(!bit_is_set(mask, '{'));

    // 2. Direct prompt (no <|start|>) -> JsonActive immediately!
    MuseConstrainedSession direct_sess(vocab, sp, &cache, {'h', 'i'}, {sids.eot, sids.eos});
    CHECK(direct_sess.phase() == MuseConstrainedSession::ChannelPhase::JsonActive);
    direct_sess.next_mask({}, mask);
    CHECK(!mask.empty());
    CHECK(bit_is_set(mask, '{'));
    CHECK(!bit_is_set(mask, '['));

    // 3. Test tokenizer.json ByteLevel loader (Ġ -> ' ', Ċ -> '\n', added_tokens special IDs)
    const std::string tmp_tok = "/tmp/muse_test_tokenizer.json";
    {
        std::ofstream ofs(tmp_tok, std::ios::binary);
        ofs << R"({
            "decoder": {"type": "ByteLevel"},
            "added_tokens": [
                {"id": 5, "content": "<|start|>", "special": true},
                {"id": 6, "content": "<|message|>", "special": true},
                {"id": 7, "content": "<|eom|>", "special": true},
                {"id": 8, "content": "<|eot|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "{": 0,
                    "}": 1,
                    "\u0120hi": 2,
                    "\u010a": 3,
                    "\"ok\"": 4
                }
            }
        })";
    }
    CompiledVocab loaded;
    std::string verr;
    CHECK(loaded.load_tokenizer_json(tmp_tok, 9, &verr));
    CHECK(loaded.vocab_size() == 9);
    CHECK(loaded.token_bytes(0) == "{");
    CHECK(loaded.token_bytes(1) == "}");
    CHECK(loaded.token_bytes(2) == " hi");
    CHECK(loaded.token_bytes(3) == "\n");
    CHECK(loaded.token_bytes(4) == "\"ok\"");
    CHECK(loaded.is_special(5) && loaded.special_ids().start == 5);
    CHECK(loaded.is_special(6) && loaded.special_ids().message == 6);
    CHECK(loaded.is_special(7) && loaded.special_ids().eom == 7);
    CHECK(loaded.is_special(8) && loaded.special_ids().eot == 8);
    std::remove(tmp_tok.c_str());
}

int main() {
    test_primitives();
    test_object_required_and_additional();
    test_empty_property_name();
    test_enum_const_array_anyof_ref_json_object();
    test_quoted_property();
    test_bitmask_parity_and_lru();
    test_muse_channel_and_tokenizer_json();
    std::printf(g_fail ? "%d checks failed\n" : "ALL JSON FSM TESTS PASSED\n", g_fail);
    return g_fail != 0 ? 1 : 0;
}
