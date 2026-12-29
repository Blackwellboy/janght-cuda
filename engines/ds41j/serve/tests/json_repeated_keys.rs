use janght_serve::json_fsm::{CompiledSchema, JsonFsm};
use serde_json::json;

#[test]
fn declared_keys_are_unique_even_when_extra_fields_are_allowed() {
    for extra in [None, Some(json!({"type":"integer"})), Some(json!(false))] {
        let mut schema = json!({
            "type":"object", "required":["n","ok"],
            "properties":{"n":{"type":"integer"},"ok":{"type":"boolean"},"note":{"type":"string"}}
        });
        if let Some(value) = extra {
            schema["additionalProperties"] = value;
        }
        let mut fsm = JsonFsm::new(CompiledSchema::compile(&schema).unwrap());
        assert!(fsm.validates_full(r#"{"n":1,"note":"x","ok":true}"#));
        assert_eq!(
            fsm.validates_full(r#"{"n":1,"x":2,"x":3,"ok":true}"#),
            schema["additionalProperties"] != false
        );
        assert!(!fsm.validates_full(r#"{"note":"x","note":"y","n":1,"ok":true}"#));
        // A draft repeats n while ok is still missing. Its prefix also
        // starts the optional key note, which must remain available.
        assert!(fsm.advance_bytes(br#"{"n":1,"n"#));
        assert!(!fsm.can_advance_bytes(br#"":2,"#));
        assert!(fsm.advance_bytes(br#"ote":"x","ok":true}"#));
        assert!(fsm.is_accepting());
    }
}
