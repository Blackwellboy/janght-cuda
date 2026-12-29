use janght_serve::json_fsm::{BitmaskLruCache, CompiledSchema, ConstrainedMasker, JsonFsm};
use janght_serve::tokenizer::ModelTokenizer;
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde_json::{json, Value};
use std::{collections::HashSet, sync::Arc};

fn row(n: usize, open: bool, required: Value) -> Value {
    let mut s = json!({"type":"object","properties":{},"required":required});
    for i in 1..=n {
        s["properties"][format!("note_{i}")] = json!({"type":"string"});
    }
    if !open {
        s["additionalProperties"] = json!(false);
    }
    s
}

#[test]
fn repeated_preference_finishes_with_the_required_field() {
    let mut vocab = json!({"{":2,"}":3,",":4});
    for i in 1..=70 {
        vocab[format!(r#""note_{i}":"""#)] = json!(i + 4);
    }
    let data = json!({"model":{"type":"BPE","vocab":vocab,"merges":[]},
        "added_tokens":[{"id":0,"content":"<｜begin▁of▁sentence｜>"},
                        {"id":1,"content":"<｜end▁of▁sentence｜>"}]});
    let tok = ModelTokenizer::from_json_bytes(data.to_string().as_bytes()).unwrap();
    let n = tok.vocab_size();
    for open in [true, false] {
        let schema = CompiledSchema::compile(&row(70, open, json!(["note_1"]))).unwrap();
        let mut mask = ConstrainedMasker::new(
            schema.clone(),
            tok.clone(),
            Arc::new(BitmaskLruCache::new()),
            false,
        );
        let mut out = Vec::new();
        let mut bits = vec![0; n.div_ceil(64)];
        let mut answer = Vec::new();
        for _ in 0..160 {
            assert!(mask.fill_allowed_bitset(&out, n, &mut bits));
            let allowed = |t: usize| (bits[t / 64] >> (t % 64)) & 1 != 0;
            // Prefer note_70, then every other optional key, then closing early.
            let t = (6..=74)
                .rev()
                .chain([3, 5, 4, 2, 1])
                .find(|&t| allowed(t))
                .unwrap();
            if t == 1 {
                break;
            }
            if t == 3 && !open {
                assert!(!allowed(4));
            }
            answer.extend_from_slice(tok.token_bytes(t as i32).unwrap().0);
            out.push(t as i32);
        }
        assert_eq!(out.len(), 141);
        assert_eq!(&out[139..], &[5, 3]);
        assert!(JsonFsm::new(schema).validates_full(std::str::from_utf8(&answer).unwrap()));
    }
}

#[test]
fn compare_with_a_set_of_names() {
    let mut rng = StdRng::seed_from_u64(42);
    for open in [true, false] {
        for n in [64, 65, 70, 128, 129, 300] {
            let s = row(n, open, json!([format!("note_{n}")]));
            let f = JsonFsm::new(CompiledSchema::compile(&s).unwrap());
            assert!(!f.validates_full("{}"));
            for _ in 0..80 {
                let mut seen = HashSet::new();
                let mut valid = true;
                let mut fields = Vec::new();
                let count = rng.random_range(0..24);
                for j in 0..=count {
                    let i = if j == count {
                        n
                    } else {
                        rng.random_range(1..=n + if open { 2 } else { 0 })
                    };
                    let name = format!("note_{i}");
                    fields.push(format!(r#""{name}":"""#));
                    valid &= i > n || seen.insert(name);
                }
                assert_eq!(
                    f.validates_full(&format!("{{{}}}", fields.join(","))),
                    valid
                );
            }
        }
        let names: Vec<_> = (1..=129).map(|i| format!("note_{i}")).collect();
        let s = row(129, open, json!(names));
        let f = JsonFsm::new(CompiledSchema::compile(&s).unwrap());
        let mut values = json!({});
        for name in &names[..128] {
            values[name] = json!("");
        }
        assert!(!f.validates_full(&values.to_string()));
        values["note_129"] = json!("");
        assert!(f.validates_full(&values.to_string()));

        let s = row(70, open, json!(["note_70"]));
        let pair = r#"{"note_7":"","note_70":""}"#;
        let nested = json!({"type":"object","properties":{"note_70":{"type":"array","items":s}}});
        let f = JsonFsm::new(CompiledSchema::compile(&nested).unwrap());
        assert!(f.validates_full(&format!(r#"{{"note_70":[{pair},{pair}]}}"#)));
        for op in ["anyOf", "oneOf"] {
            let choice = json!({(op):[s, {"type":"null"}]});
            let f = JsonFsm::new(CompiledSchema::compile(&choice).unwrap());
            assert!(f.validates_full(pair));
            assert!(!f.validates_full(r#"{"note_70":"","note_70":""}"#));
        }
    }
}

#[test]
fn escaped_and_long_names_share_a_bit() {
    let mut s = row(70, true, json!(["note_70"]));
    let long = "q".repeat(160);
    s["properties"][&long] = json!({"type":"string"});
    let f = JsonFsm::new(CompiledSchema::compile(&s).unwrap());
    assert!(f.validates_full(r#"{"note_\u00370":"","x":"","x":""}"#));
    assert!(!f.validates_full(r#"{"note_70":"","note_\u00370":""}"#));
    assert!(!f.validates_full(r#"{"note_70":42}"#)); // Later fields keep their type.
    assert!(!f.validates_full(&format!(r#"{{"note_70":"","{long}":"","{long}":""}}"#)));
}
