use janght_serve::json_fsm::{BitmaskLruCache, CompiledSchema, ConstrainedMasker};
use janght_serve::tokenizer::ModelTokenizer;
use serde_json::json;
use std::sync::Arc;

fn tokenizer() -> Arc<ModelTokenizer> {
    // Single ASCII bytes plus several packed pieces. The BPE alphabet
    // maps control bytes and space to code points starting at U+0100.
    let mut vocab = json!({});
    let pad = " ".repeat(256);
    let mut words: Vec<_> = (2..128u8).map(|b| (b as char).to_string()).collect();
    for w in [
        "\"n\"",
        "1081",
        "\"ok\"",
        "true",
        "\n\n",
        " \n\n\n",
        "  {",
        "{\n\n\n",
        &pad,
        &(pad.clone() + " "),
        &format!("\"\\\"{pad}{pad}\""),
        " \n{ \n",
    ] {
        words.push(w.to_owned());
    }
    for (i, w) in words.iter().enumerate() {
        let key: String = w
            .bytes()
            .map(|b| {
                if b <= 32 || b == 127 {
                    char::from_u32(256 + if b == 127 { 33 } else { u32::from(b) }).unwrap()
                } else {
                    b as char
                }
            })
            .collect();
        vocab[key] = json!(i + 2);
    }
    let data = json!({"model":{"type":"BPE","vocab":vocab,"merges":[]},
                      "added_tokens":[{"id":0,"content":"<｜begin▁of▁sentence｜>"},
                                      {"id":1,"content":"<｜end▁of▁sentence｜>"}]});
    ModelTokenizer::from_json_bytes(data.to_string().as_bytes()).unwrap()
}

#[test]
fn whitespace_cannot_fill_the_reply() {
    let tok = tokenizer();
    let n = tok.vocab_size();
    let id = |s: &str| {
        (1..n as i32)
            .find(|&t| tok.token_bytes(t).unwrap().0 == s.as_bytes())
            .unwrap()
    };
    let mut failures = 0;
    for schema in [
        CompiledSchema::json_object(),
        CompiledSchema::compile(&json!({"type":"object","required":["n","ok"],
            "properties":{"n":{"type":"integer"},"ok":{"type":"boolean"}}}))
        .unwrap(),
    ] {
        let cache = Arc::new(BitmaskLruCache::new());
        let mut mask = ConstrainedMasker::new(schema, tok.clone(), cache.clone(), false);
        let allowed = |bits: &[u64], t: i32| (bits[t as usize / 64] >> (t % 64)) & 1 != 0;
        let mut bits = vec![0; n.div_ceil(64)];
        // 0: a line break, else a tab, else a space.
        for blank in [10, 32, 0] {
            // Prefer whitespace before each part and after the closing brace.
            let mut out = Vec::new();
            let mut answer = ["{", "\"n\"", ":", "1081", ",", "\"ok\"", ":", "true", "}"]
                .into_iter()
                .map(id)
                .chain([tok.eos_token_id()]);
            while out.len() < 4096 {
                assert!(mask.fill_allowed_bitset(&out, n, &mut bits));
                let blank = match blank {
                    0 if allowed(&bits, 10) => 10,
                    0 if allowed(&bits, 9) => 9,
                    0 => 32,
                    b => b,
                };
                let t = if allowed(&bits, blank) {
                    blank
                } else {
                    answer.next().unwrap()
                };
                assert!(allowed(&bits, t));
                if t == tok.eos_token_id() {
                    break;
                }
                out.push(t);
            }
            println!("blank {blank}, {} tokens", out.len());
            if out.len() == 4096 || (blank == 0 && out.len() > 110) {
                failures += 1;
            }
        }
        if failures > 0 {
            continue;
        }
        assert!(cache.stats().1 <= 12);
        let mut probe = |prefix: &[i32], yes: &[i32], no: &[i32]| {
            assert!(mask.fill_allowed_bitset(prefix, n, &mut bits));
            for &t in yes {
                assert!(allowed(&bits, t), "{t}");
            }
            for &t in no {
                assert!(!allowed(&bits, t), "{t}");
            }
        };
        // Replay divergent drafts, including a split CRLF.
        let pad = " ".repeat(256);
        let too_long = id(&(pad.clone() + " "));
        // Indentation may follow a blank line, a third line break may not.
        probe(&[10, 10], &[id("{")], &[10, 13, 9, 32, id("  {")]);
        let mut blank_line = vec![id("{"), 10, 10];
        probe(&blank_line, &[9, 32], &[10, 13]);
        blank_line.extend([32, 32, 9, 32, 32, 9, 32]);
        probe(&blank_line, &[32], &[10]);
        blank_line.push(32);
        probe(&blank_line, &[id("\"n\"")], &[9, 32, 10]);
        probe(
            &[],
            &[id("\n\n"), id("  {"), id(&pad)],
            &[id(" \n\n\n"), id("{\n\n\n"), too_long],
        );
        probe(&[10], &[id(" \n{ \n")], &[id("\n\n")]);
        probe(&[13, 10, 13], &[10], &[13]);
        probe(&[32; 255], &[32, id("{")], &[id("  {")]);
        probe(&[id("{"), id(&pad)], &[id("\"")], &[32]);
        let mut string: Vec<_> = "{\"s\":".bytes().map(i32::from).collect();
        probe(&string, &[id(&format!("\"\\\"{pad}{pad}\""))], &[]);
        string.extend("\"\\\"".bytes().map(i32::from));
        string.push(id(&pad));
        probe(&string, &[too_long], &[]);
        for indent in ["  ", "    ", "        ", "\t"] {
            let mut s = format!("{{\n{indent}\"n\": 1081,\n\n{indent}\"ok\": true,\n{indent}\"a\": ");
            for depth in 2..=12 {
                s += &format!("[\n{}", indent.repeat(depth));
            }
            s.push('0');
            for depth in (1..12).rev() {
                s += &format!("\n{}]", indent.repeat(depth));
            }
            s += "\n}\n";
            let mut out = Vec::new();
            for t in s.bytes().map(i32::from).chain([tok.eos_token_id()]) {
                probe(&out, &[t], &[]);
                out.push(t);
            }
        }
    }
    assert_eq!(failures, 0);
}
