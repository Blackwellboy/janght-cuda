use janght_serve::{cli::parse_cli_args, tokenizer::ModelTokenizer};
use std::fs;

#[test]
fn pack_serving_never_silently_uses_byte_ids() {
    let dir = std::env::temp_dir().join(format!("pack tokenizer {}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let pack = dir.join("rank0.ds41j");
    let tok = dir.join("tokenizer.json");
    fs::write(&pack, []).unwrap();
    fs::write(
        &tok,
        r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#,
    )
    .unwrap();
    let args = [
        "janght-serve",
        "--world-size",
        "1",
        "--pack",
        pack.to_str().unwrap(),
    ];
    let parse = |extra: &[&str]| {
        let argv = args
            .iter()
            .chain(extra)
            .map(|v| v.to_string())
            .collect::<Vec<_>>();
        parse_cli_args(&argv, None)
    };
    let cli = parse(&[]).unwrap();
    let tokenizer = cli
        .tokenizer
        .map_or_else(ModelTokenizer::builtin_fallback, |p| {
            ModelTokenizer::from_file(p.as_ref()).unwrap()
        });
    fs::remove_file(&tok).unwrap();
    let missing = parse(&[]);
    fs::remove_file(&pack).unwrap();
    fs::remove_dir(&dir).unwrap();

    assert_eq!(tokenizer.encode_literal("x"), vec![0]);
    assert!(missing.err().unwrap().contains("--tokenizer"));
    assert_eq!(
        parse(&["--tokenizer", "other.json"])
            .unwrap()
            .tokenizer
            .as_deref(),
        Some("other.json")
    );
    assert!(parse(&["--worker"]).unwrap().tokenizer.is_none());
    assert!(parse(&["--allow-scaffold"]).unwrap().tokenizer.is_none());
}

#[test]
fn sentence_markers_match_the_engine() {
    use janght_serve::template::{EncodedPrompt, BOS_TOKEN, EOS_TOKEN};

    let load = |bos, eos| {
        let json = serde_json::json!({
            "added_tokens": [
                {"id": bos, "content": BOS_TOKEN, "special": true},
                {"id": eos, "content": EOS_TOKEN, "special": true}
            ],
            "model": {
                "type": "BPE", "vocab": {"a": 2, "b": 3, "ab": 4}, "merges": [["a", "b"]]
            }
        });
        ModelTokenizer::from_json_bytes(json.to_string().as_bytes())
    };

    let mut turn = EncodedPrompt::new();
    turn.push_special(BOS_TOKEN);
    turn.push_literal("ab");
    turn.push_special(EOS_TOKEN);
    assert_eq!(load(0, 1).unwrap().encode_prompt(&turn).unwrap(), [0, 4, 1]);
    for (bos, eos, marker) in [(5, 1, BOS_TOKEN), (0, 5, EOS_TOKEN)] {
        match load(bos, eos) {
            Ok(tok) => panic!("accepted wrong turn IDs {:?}", tok.encode_prompt(&turn)),
            Err(msg) => assert!(msg.contains(marker), "{msg}"),
        }
    }
}
