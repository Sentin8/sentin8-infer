// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for the infer service (infer DESIGN.md §9): wire
//! validation, tool-call parsing, template rendering, digest
//! verification, and the registry snapshot invariants. The
//! runtime-skip class (DB-gated) rides the platform test harness; these
//! run hermetically.

use sentin8_infer_server::pipeline;
use sentin8_infer_server::tools;
use sentin8_infer_server::wire::{
    ChatCompletionRequest, ChatMessage, EmbeddingsRequest, WireError,
};

fn chat_req(messages: Vec<ChatMessage>) -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: String::new(),
        messages,
        temperature: None,
        max_tokens: Some(16),
        seed: None,
        stream: false,
        stream_options: None,
        tools: vec![],
        tool_choice: None,
        stop: None,
    }
}

#[test]
fn chat_validation_rejects_empty_messages() {
    let mut r = chat_req(vec![]);
    assert!(matches!(r.validate(), Err(WireError::Bad(_))));
    r.messages = vec![ChatMessage::text("user", "hi")];
    assert!(r.validate().is_ok());
}

#[test]
fn chat_validation_rejects_unknown_role() {
    let r = chat_req(vec![ChatMessage {
        role: "wizard".into(),
        content: "hi".into(),
        tool_calls: None,
        tool_call_id: None,
    }]);
    assert!(matches!(r.validate(), Err(WireError::Bad(m)) if m.contains("wizard")));
}

#[test]
fn chat_validation_rejects_tool_message_without_call_id() {
    let r = chat_req(vec![ChatMessage {
        role: "tool".into(),
        content: "result".into(),
        tool_calls: None,
        tool_call_id: None,
    }]);
    assert!(r.validate().is_err());
}

#[test]
fn chat_validation_rejects_out_of_range_temperature() {
    let mut r = chat_req(vec![ChatMessage::text("user", "hi")]);
    r.temperature = Some(3.0);
    assert!(r.validate().is_err());
    r.temperature = Some(1.5);
    assert!(r.validate().is_ok());
}

#[test]
fn chat_validation_rejects_zero_max_tokens() {
    let mut r = chat_req(vec![ChatMessage::text("user", "hi")]);
    r.max_tokens = Some(0);
    assert!(r.validate().is_err());
}

#[test]
fn chat_validation_rejects_bad_tool_choice() {
    let mut r = chat_req(vec![ChatMessage::text("user", "hi")]);
    r.tool_choice = Some("sometimes".into());
    assert!(r.validate().is_err());
}

#[test]
fn embed_validation_caps_batch() {
    let mut r = EmbeddingsRequest {
        model: String::new(),
        input: vec!["a".into()],
    };
    assert!(r.validate().is_ok());
    r.input = (0..65).map(|i| i.to_string()).collect();
    assert!(r.validate().is_err());
}

#[test]
fn template_renders_roles_in_order() {
    let src = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}ASSISTANT:";
    let out = pipeline::render_chat(
        src,
        &chat_req(vec![
            ChatMessage::text("system", "brief"),
            ChatMessage::text("user", "hello"),
        ]),
    )
    .unwrap();
    assert!(out.contains("system: brief"));
    assert!(out.contains("user: hello"));
}

#[test]
fn tool_calls_parse_to_openai_wire_shape() {
    let body = r#"{"name": "get_balance", "arguments": {"account": "A1"}}"#;
    let text = format!(
        "intro\n{}{body}{}",
        tools::block_open(),
        tools::block_close()
    );
    let calls = tools::parse_tool_calls(&text).expect("parses");
    assert_eq!(calls[0].function.name, "get_balance");
    let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
    assert_eq!(args["account"], "A1");
    assert!(calls[0].id.starts_with("call_"));
}

#[test]
fn incomplete_tool_block_waits() {
    let text = format!("{}{{\"name\": \"get_ba", tools::block_open());
    assert!(tools::parse_tool_calls(&text).is_none());
}

#[test]
fn digest_verification_refuses_mismatch() {
    let e =
        sentin8_infer_server::loader::verify_artifact(b"some-weights".as_slice(), &"0".repeat(64));
    assert!(e.is_err());
}

#[test]
fn registry_snapshot_enforces_active_pair() {
    use sentin8_infer_server::loader::ModelRegistry;
    use sentin8_infer_server::wire::ModelSpec;
    let mk = |name: &str, status: &str| ModelSpec {
        id: uuid::Uuid::new_v4(),
        name: name.into(),
        family: "llama".into(),
        quantization: "q8_0".into(),
        context_length: 4096,
        embedding_dims: None,
        storage_ref: "infer/t.gguf".into(),
        tokenizer_ref: "infer/t.json".into(),
        config_ref: Some("infer/tc.json".into()),
        sha256: "a".repeat(64),
        status: status.into(),
    };
    let r = ModelRegistry::empty();
    r.replace(vec![
        mk("chat", "active_chat"),
        mk("emb", "active_embedding"),
    ]);
    assert_eq!(r.active_chat().unwrap().name, "chat");
    assert_eq!(r.active_embedding().unwrap().name, "emb");
    // The swap replaces the pair atomically.
    r.replace(vec![mk("chat2", "active_chat")]);
    assert_eq!(r.active_chat().unwrap().name, "chat2");
    assert!(r.active_embedding().is_none());
}

// ── Model enrollment validation (infer DESIGN.md §4) ─────────────────────

fn enroll_req(family: &str) -> sentin8_infer_server::wire::EnrollModelRequest {
    sentin8_infer_server::wire::EnrollModelRequest {
        name: "tiny-chat".into(),
        family: family.into(),
        quantization: "q8_0".into(),
        context_length: 2048,
        embedding_dims: None,
        storage_ref: "infer/tiny/model.gguf".into(),
        tokenizer_ref: "infer/tiny/tokenizer.json".into(),
        config_ref: Some("infer/tiny/tokenizer_config.json".into()),
        sha256: "a".repeat(64),
    }
}

#[test]
fn enroll_accepts_a_valid_chat_payload() {
    use sentin8_infer_server::wire::validate_enroll;
    assert!(validate_enroll(&enroll_req("llama")).is_ok());
    assert!(validate_enroll(&enroll_req("qwen2")).is_ok());
}

#[test]
fn enroll_rejects_an_unknown_family() {
    use sentin8_infer_server::wire::validate_enroll;
    let err = validate_enroll(&enroll_req("gpt2")).unwrap_err().to_string();
    assert!(err.contains("family"), "{err}");
}

#[test]
fn enroll_requires_the_chat_template_artifact_for_chat_families() {
    use sentin8_infer_server::wire::validate_enroll;
    let mut req = enroll_req("llama");
    req.config_ref = None;
    assert!(validate_enroll(&req).is_err());
    req.config_ref = Some("  ".into());
    assert!(validate_enroll(&req).is_err());
}

#[test]
fn enroll_requires_embedding_dims_for_bert() {
    use sentin8_infer_server::wire::validate_enroll;
    let mut req = enroll_req("bert");
    req.embedding_dims = None;
    assert!(validate_enroll(&req).is_err());
    req.embedding_dims = Some(384);
    assert!(validate_enroll(&req).is_ok());
}

#[test]
fn enroll_rejects_a_malformed_digest_and_empty_refs() {
    use sentin8_infer_server::wire::validate_enroll;
    let mut req = enroll_req("llama");
    req.sha256 = "not-hex".into();
    assert!(validate_enroll(&req).is_err());
    req.sha256 = "A".repeat(64);
    assert!(validate_enroll(&req).is_err());
    let mut req = enroll_req("llama");
    req.storage_ref = String::new();
    assert!(validate_enroll(&req).is_err());
    let mut req = enroll_req("llama");
    req.context_length = 0;
    assert!(validate_enroll(&req).is_err());
    let mut req = enroll_req("llama");
    req.quantization = "q3_k".into();
    assert!(validate_enroll(&req).is_err());
}
