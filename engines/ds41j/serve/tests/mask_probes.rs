// Compare cold masks with probing every token through the byte parser.
use janght_serve::json_fsm::{BitmaskLruCache, CompiledSchema, JsonFsm};
use janght_serve::tokenizer::ModelTokenizer;
use serde_json::json;
use std::time::Instant;

#[test]
fn cold_masks_match_full_scan_without_replaying_every_word() {
    let mut vocab = json!({});
    for (id, word) in [
        "{", "}", "Ġ", "Ċ", "Ġ{}", "Ġtrue", "\\", "\\u1234", "ab\"", "\"x\":", "12,", "ab\\n",
        "ab\\z", "abĊ", "true", "Ġ\"x\"",
    ]
    .iter()
    .enumerate()
    {
        vocab[word] = json!(id);
    }
    for i in 0..4096 {
        let id = vocab.as_object().unwrap().len();
        vocab[format!("{}word{i}", if i % 2 == 0 { "Ġ" } else { "" })] = json!(id);
    }
    let tok = ModelTokenizer::from_json_bytes(
        json!({
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        })
        .to_string()
        .as_bytes(),
    )
    .unwrap();
    let n = tok.vocab_size();
    let mut ratios = Vec::new();
    for _ in 0..3 {
        let mut full = 0;
        let mut cold = 0;
        for prefix in [
            "",
            "{",
            "{\"",
            "{\"x\":",
            "{\"x\":\"",
            "{\"x\":\"\\",
            "{\"x\":\"\\u12",
            "{\"x\":12",
            "{\"x\":true",
            "{}",
        ] {
            let mut fsm = JsonFsm::new(CompiledSchema::json_object());
            assert!(fsm.advance_bytes(prefix.as_bytes()));
            let start = Instant::now();
            let mut expected = vec![0u64; n.div_ceil(64)];
            for id in 0..n {
                let (bytes, special) = tok.token_bytes(id as i32).unwrap();
                if (!special && fsm.can_advance_bytes(bytes))
                    || (fsm.is_accepting() && id as i32 == tok.eos_token_id())
                {
                    expected[id >> 6] |= 1 << (id & 63);
                }
            }
            full += start.elapsed().as_nanos();
            let cache = BitmaskLruCache::new();
            let start = Instant::now();
            let got = cache.get_or_compute(&fsm, &tok, n);
            cold += start.elapsed().as_nanos();
            assert_eq!(*got, expected, "{prefix}");
        }
        ratios.push(100 * cold / full);
    }
    ratios.sort();
    assert!(
        ratios[1] < 75,
        "cold mask cost as percent of a full scan: {ratios:?}"
    );
}
