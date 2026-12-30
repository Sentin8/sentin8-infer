// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! Wire DTOs and validation (infer DESIGN.md §2, §4).
//!
//! The wire contract is the OpenAI chat-completions/embeddings surface -
//! the shape the AI plane's adapter already speaks, so the native runtime
//! needs zero new client code in Sentin8:AI. Validation is defined once,
//! at the lowest layer that owns the semantics.

use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

/// One chat message on the wire.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ChatMessage {
    /// `system` | `user` | `assistant` | `tool`.
    pub role: String,
    /// Text content.
    #[serde(default)]
    pub content: String,
    /// Tool calls an assistant message requested (echoed back unchanged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    /// Links a `role: "tool"` message to the call it answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

/// A declared tool (JSON-Schema function object, passed through to the
/// template render).
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ToolDef {
    /// The function definition (`type: "function"`, `function: {...}`).
    #[serde(flatten)]
    pub function: serde_json::Value,
}

/// `POST /v1/chat/completions` request.
#[derive(Debug, Clone, Deserialize, ToSchema)]
pub struct ChatCompletionRequest {
    /// The served model name. Empty = the active chat model (the AI plane
    /// always names it; the default keeps direct callers honest).
    #[serde(default)]
    pub model: String,
    /// The conversation so far.
    pub messages: Vec<ChatMessage>,
    /// Sampling temperature (0.0 = deterministic argmax).
    #[serde(default)]
    pub temperature: Option<f64>,
    /// Output token cap.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Sampling seed - same seed + model + settings = same output
    /// (BUSINESS.md determinism rule; the evaluations plane relies on it).
    #[serde(default)]
    pub seed: Option<u64>,
    /// Stream deltas over SSE.
    #[serde(default)]
    pub stream: bool,
    /// Request a usage-bearing terminal frame.
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// Declared tools (JSON-Schema function objects).
    #[serde(default)]
    pub tools: Vec<ToolDef>,
    /// `auto` | `none` | `required`.
    #[serde(default)]
    pub tool_choice: Option<String>,
    /// Stop sequences (generation halts before emitting one).
    #[serde(default)]
    pub stop: Option<Vec<String>>,
}

/// `stream_options` member.
#[derive(Debug, Clone, Deserialize, ToSchema)]
pub struct StreamOptions {
    /// Ask for authoritative usage on the terminal frame.
    #[serde(default)]
    pub include_usage: bool,
}

/// A tool call the model emitted (the OpenAI wire shape).
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct WireToolCall {
    /// Provider-assigned call id.
    pub id: String,
    /// `function`.
    #[serde(rename = "type")]
    pub kind: &'static str,
    /// The function call.
    pub function: WireFunction,
}

/// The function member of a tool call.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct WireFunction {
    /// Tool name.
    pub name: String,
    /// JSON-encoded arguments.
    pub arguments: String,
}

/// One choice in a completion response.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct Choice {
    /// Always 0 (one generation per request).
    pub index: u32,
    /// The generated message.
    pub message: ChatMessage,
    /// `stop` | `tool_calls` | `length` | `content_filter`.
    pub finish_reason: String,
}

/// Authoritative token accounting - exact because the runtime tokenizes
/// (DESIGN.md invariant 4).
#[derive(Debug, Clone, Copy, Serialize, ToSchema)]
pub struct Usage {
    /// Prompt tokens.
    pub prompt_tokens: u64,
    /// Completion tokens.
    pub completion_tokens: u64,
}

/// `POST /v1/chat/completions` response (buffered mode).
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ChatCompletionResponse {
    /// Response id.
    pub id: String,
    /// `chat.completion`.
    pub object: &'static str,
    /// Echoed model name.
    pub model: String,
    /// The choices.
    pub choices: Vec<Choice>,
    /// Exact token accounting.
    pub usage: Usage,
}

/// One streamed delta frame (SSE `data:` payload).
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ChatStreamDelta {
    /// Response id (stable across the stream).
    pub id: String,
    /// `chat.completion.chunk`.
    pub object: &'static str,
    /// Echoed model name.
    pub model: String,
    /// The delta choices (empty on the usage-only terminal frame).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<StreamChoice>,
    /// Terminal frame accounting (`stream_options.include_usage`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// One streamed choice.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct StreamChoice {
    /// Always 0.
    pub index: u32,
    /// The incremental delta.
    pub delta: DeltaBody,
    /// Populated on the final choice-bearing frame.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

/// The delta body.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct DeltaBody {
    /// Incremental text (absent on a tool-call-only frame).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Tool calls (streamed once, complete - the AI plane buffers a turn).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<WireToolCall>>,
}

/// `POST /v1/embeddings` request.
#[derive(Debug, Clone, Deserialize, ToSchema)]
pub struct EmbeddingsRequest {
    /// The served model name (empty = the active embedding model).
    #[serde(default)]
    pub model: String,
    /// The inputs (each becomes one vector, answer in input order).
    pub input: Vec<String>,
}

/// One embedding datum.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct EmbeddingDatum {
    /// Input position (the order invariant).
    pub index: u32,
    /// The vector.
    pub embedding: Vec<f32>,
}

/// `POST /v1/embeddings` response.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct EmbeddingsResponse {
    /// `list`.
    pub object: &'static str,
    /// The vectors, in input order.
    pub data: Vec<EmbeddingDatum>,
    /// The model name.
    pub model: String,
    /// Exact token accounting.
    pub usage: Usage,
}

/// One `/v1/models` entry.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ModelRecord {
    /// The id (= served name).
    pub id: String,
    /// `model`.
    pub object: &'static str,
    /// The registry status.
    pub status: String,
}

/// The operator's model-enrollment payload (infer DESIGN.md §4).
///
/// The row is written with `status = 'available'`; a chat family requires
/// the chat-template config artifact (`config_ref`) and an embedding family
/// requires `embedding_dims`. Validation runs before any Storage or DB call.
#[derive(Debug, Clone, Deserialize, ToSchema)]
pub struct EnrollModelRequest {
    /// Served name (the `model` on the wire).
    pub name: String,
    /// Loader key (`llama` | `qwen2` | `bert`).
    pub family: String,
    /// Artifact quantization.
    #[serde(default = "default_quantization")]
    pub quantization: String,
    /// Declared context window.
    pub context_length: u32,
    /// Embedding dims (embedding models only).
    #[serde(default)]
    pub embedding_dims: Option<u32>,
    /// Sentin8:Storage object reference (weights artifact).
    pub storage_ref: String,
    /// Sentin8:Storage object reference (tokenizer.json).
    pub tokenizer_ref: String,
    /// Sentin8:Storage object reference (tokenizer_config.json; chat models).
    #[serde(default)]
    pub config_ref: Option<String>,
    /// Weights artifact digest (64 lowercase hex digits).
    pub sha256: String,
}

/// The operator's model-metadata update payload (infer DESIGN.md §4). Every
/// field is optional; a present field replaces the current value.
#[derive(Debug, Clone, Deserialize, ToSchema)]
pub struct UpdateModelRequest {
    /// Replacement quantization.
    #[serde(default)]
    pub quantization: Option<String>,
    /// Replacement context window.
    #[serde(default)]
    pub context_length: Option<u32>,
    /// Replacement embedding dims.
    #[serde(default)]
    pub embedding_dims: Option<u32>,
    /// Replacement weights object reference.
    #[serde(default)]
    pub storage_ref: Option<String>,
    /// Replacement tokenizer object reference.
    #[serde(default)]
    pub tokenizer_ref: Option<String>,
    /// Replacement chat-template config reference.
    #[serde(default)]
    pub config_ref: Option<String>,
    /// Replacement weights digest.
    #[serde(default)]
    pub sha256: Option<String>,
}

/// Default quantization when an enroll request omits it.
fn default_quantization() -> String {
    "q8_0".to_string()
}

/// The loader keys the registry admits.
pub const MODEL_FAMILIES: &[&str] = &["llama", "qwen2", "bert"];

/// The quantization set the schema admits.
pub const MODEL_QUANTIZATIONS: &[&str] = &[
    "q4_0", "q4_1", "q4_k", "q5_0", "q5_1", "q5_k", "q6_k", "q8_0", "f16", "f32",
];

/// True for a chat family (takes the `active_chat` seat; requires a template).
pub fn is_chat_family(family: &str) -> bool {
    matches!(family, "llama" | "qwen2")
}

/// Validate an enroll payload (infer DESIGN.md §4). Pure - no I/O.
///
/// # Errors
/// Returns [`WireError`] naming the offending field.
pub fn validate_enroll(req: &EnrollModelRequest) -> Result<(), WireError> {
    if req.name.trim().is_empty() {
        return Err(WireError::Bad("name is required".into()));
    }
    if !MODEL_FAMILIES.contains(&req.family.as_str()) {
        return Err(WireError::Bad(format!(
            "family '{}' is not a loader key (supported: {})",
            req.family,
            MODEL_FAMILIES.join(", ")
        )));
    }
    if !MODEL_QUANTIZATIONS.contains(&req.quantization.as_str()) {
        return Err(WireError::Bad(format!(
            "quantization '{}' is not supported (supported: {})",
            req.quantization,
            MODEL_QUANTIZATIONS.join(", ")
        )));
    }
    if req.context_length == 0 {
        return Err(WireError::Bad(
            "context_length must be greater than zero".into(),
        ));
    }
    if is_chat_family(&req.family) {
        let has_config = req
            .config_ref
            .as_deref()
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false);
        if !has_config {
            return Err(WireError::Bad(format!(
                "chat family '{}' requires config_ref (the chat-template artifact)",
                req.family
            )));
        }
    } else if req.family == "bert" && req.embedding_dims.unwrap_or(0) == 0 {
        return Err(WireError::Bad(
            "embedding family 'bert' requires embedding_dims".into(),
        ));
    }
    if !is_sha256_hex(&req.sha256) {
        return Err(WireError::Bad(
            "sha256 must be 64 lowercase hex digits (the weights artifact digest)".into(),
        ));
    }
    for (field, value) in [
        ("storage_ref", &req.storage_ref),
        ("tokenizer_ref", &req.tokenizer_ref),
    ] {
        if value.trim().is_empty() {
            return Err(WireError::Bad(format!("{field} is required")));
        }
    }
    Ok(())
}

/// True for a 64-character lowercase hexadecimal digest.
pub fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The registry row's full shape (the admin + loader contract).
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ModelSpec {
    /// Row id.
    pub id: uuid::Uuid,
    /// Served name (the `model` on the wire).
    pub name: String,
    /// Loader key (`llama` | `bert`).
    pub family: String,
    /// Artifact quantization.
    pub quantization: String,
    /// Declared context window.
    pub context_length: usize,
    /// Embedding dims (embedding models only).
    pub embedding_dims: Option<usize>,
    /// Weights artifact reference (Sentin8:Storage).
    pub storage_ref: String,
    /// Tokenizer artifact reference (Sentin8:Storage).
    pub tokenizer_ref: String,
    /// Chat-template config artifact reference (chat models).
    pub config_ref: Option<String>,
    /// Weights digest, verified before every load.
    pub sha256: String,
    /// `available` | `active_chat` | `active_embedding` | `retired`.
    pub status: String,
}

/// Validation errors - one taxonomy, HTTP-mapped once (DESIGN.md §4).
#[derive(Debug, thiserror::Error)]
pub enum WireError {
    /// HTTP 400: malformed or out-of-range input.
    #[error("{0}")]
    Bad(String),
    /// HTTP 422: well-formed but names something unusable.
    #[error("{0}")]
    Unprocessable(String),
}

impl WireError {
    /// The HTTP status for this class.
    pub fn status(&self) -> u16 {
        match self {
            WireError::Bad(_) => 400,
            WireError::Unprocessable(_) => 422,
        }
    }
}

impl ChatMessage {
    /// A plain text message - the common case.
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
        }
    }
}

impl ChatCompletionRequest {
    /// Validate the request shape (DESIGN.md §2 request lifecycle step 4).
    pub fn validate(&self) -> Result<(), WireError> {
        if self.messages.is_empty() {
            return Err(WireError::Bad("messages must not be empty".into()));
        }
        if self.messages.len() > 256 {
            return Err(WireError::Bad("messages exceeds the 256-turn cap".into()));
        }
        for m in &self.messages {
            match m.role.as_str() {
                "system" | "user" | "assistant" | "tool" => {}
                other => {
                    return Err(WireError::Bad(format!(
                        "role '{other}' is not one of system|user|assistant|tool"
                    )))
                }
            }
            if m.role == "tool" && m.tool_call_id.is_none() {
                return Err(WireError::Bad(
                    "a tool message must carry tool_call_id".into(),
                ));
            }
        }
        if let Some(t) = self.temperature {
            if !(0.0..=2.0).contains(&t) {
                return Err(WireError::Bad(
                    "temperature must be within [0.0, 2.0]".into(),
                ));
            }
        }
        if let Some(mt) = self.max_tokens {
            if mt == 0 || mt > 8192 {
                return Err(WireError::Bad("max_tokens must be within [1, 8192]".into()));
            }
        }
        if let Some(tc) = self.tool_choice.as_deref() {
            if !matches!(tc, "auto" | "none" | "required") {
                return Err(WireError::Bad(
                    "tool_choice must be auto|none|required".into(),
                ));
            }
        }
        if let Some(stops) = &self.stop {
            if stops.len() > 4 {
                return Err(WireError::Bad("at most 4 stop sequences".into()));
            }
        }
        Ok(())
    }
}

impl EmbeddingsRequest {
    /// Validate the embeddings request shape.
    pub fn validate(&self) -> Result<(), WireError> {
        if self.input.is_empty() {
            return Err(WireError::Bad("input must not be empty".into()));
        }
        if self.input.len() > 64 {
            return Err(WireError::Bad("input exceeds the 64-item batch cap".into()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base(messages: Vec<ChatMessage>) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: String::new(),
            messages,
            temperature: None,
            max_tokens: None,
            seed: None,
            stream: false,
            stream_options: None,
            tools: vec![],
            tool_choice: None,
            stop: None,
        }
    }

    fn user() -> ChatMessage {
        ChatMessage::text("user", "hi")
    }

    // ── ChatCompletionRequest::validate - every branch ──────────────────

    #[test]
    fn chat_valid_minimal_passes() {
        assert!(base(vec![user()]).validate().is_ok());
    }

    #[test]
    fn chat_empty_messages_rejected() {
        let e = base(vec![]).validate().unwrap_err();
        assert_eq!(e.status(), 400);
        assert!(e.to_string().contains("empty"));
    }

    #[test]
    fn chat_message_cap_256() {
        // 256 messages is the boundary: allowed.
        let ok = base(vec![user(); 256]);
        assert!(ok.validate().is_ok());
        // 257 rejected.
        let too_many = base(vec![user(); 257]);
        assert!(too_many.validate().is_err());
    }

    #[test]
    fn chat_all_valid_roles_accepted() {
        for role in ["system", "user", "assistant"] {
            let r = base(vec![ChatMessage::text(role, "x")]);
            assert!(r.validate().is_ok(), "role {role} must be valid");
        }
        // A tool message with a call id is valid.
        let tool = base(vec![ChatMessage {
            role: "tool".into(),
            content: "r".into(),
            tool_calls: None,
            tool_call_id: Some("call_1".into()),
        }]);
        assert!(tool.validate().is_ok());
    }

    #[test]
    fn chat_unknown_role_rejected_with_name() {
        let r = base(vec![ChatMessage::text("wizard", "x")]);
        let e = r.validate().unwrap_err();
        assert!(e.to_string().contains("wizard"));
    }

    #[test]
    fn chat_tool_without_call_id_rejected() {
        let r = base(vec![ChatMessage {
            role: "tool".into(),
            content: "r".into(),
            tool_calls: None,
            tool_call_id: None,
        }]);
        assert!(r.validate().is_err());
    }

    #[test]
    fn chat_temperature_bounds() {
        for (t, ok) in [
            (0.0, true),
            (2.0, true),
            (1.0, true),
            (-0.1, false),
            (2.1, false),
        ] {
            let mut r = base(vec![user()]);
            r.temperature = Some(t);
            assert_eq!(r.validate().is_ok(), ok, "temperature {t}");
        }
    }

    #[test]
    fn chat_max_tokens_bounds() {
        for (m, ok) in [(1u32, true), (8192, true), (0, false), (8193, false)] {
            let mut r = base(vec![user()]);
            r.max_tokens = Some(m);
            assert_eq!(r.validate().is_ok(), ok, "max_tokens {m}");
        }
    }

    #[test]
    fn chat_tool_choice_enum() {
        for (tc, ok) in [
            ("auto", true),
            ("none", true),
            ("required", true),
            ("always", false),
            ("", false),
        ] {
            let mut r = base(vec![user()]);
            r.tool_choice = Some(tc.into());
            assert_eq!(r.validate().is_ok(), ok, "tool_choice {tc:?}");
        }
    }

    #[test]
    fn chat_stop_sequence_cap_four() {
        let mut ok = base(vec![user()]);
        ok.stop = Some(vec!["a".into(), "b".into(), "c".into(), "d".into()]);
        assert!(ok.validate().is_ok());
        let mut too_many = base(vec![user()]);
        too_many.stop = Some(vec![
            "a".into(),
            "b".into(),
            "c".into(),
            "d".into(),
            "e".into(),
        ]);
        assert!(too_many.validate().is_err());
    }

    #[test]
    fn chat_seed_is_optional_and_passes() {
        let mut r = base(vec![user()]);
        r.seed = Some(42);
        assert!(r.validate().is_ok());
    }

    // ── EmbeddingsRequest::validate ─────────────────────────────────────

    #[test]
    fn embed_valid_single() {
        let r = EmbeddingsRequest {
            model: String::new(),
            input: vec!["hello".into()],
        };
        assert!(r.validate().is_ok());
    }

    #[test]
    fn embed_empty_rejected() {
        let r = EmbeddingsRequest {
            model: String::new(),
            input: vec![],
        };
        assert!(r.validate().is_err());
    }

    #[test]
    fn embed_batch_cap_64() {
        let ok = EmbeddingsRequest {
            model: String::new(),
            input: (0..64).map(|i| i.to_string()).collect(),
        };
        assert!(ok.validate().is_ok());
        let too_many = EmbeddingsRequest {
            model: String::new(),
            input: (0..65).map(|i| i.to_string()).collect(),
        };
        assert!(too_many.validate().is_err());
    }

    // ── Wire serialization shapes (the AI plane depends on them) ────────

    #[test]
    fn wire_tool_call_serializes_openai_shape() {
        let call = WireToolCall {
            id: "call_1".into(),
            kind: "function",
            function: WireFunction {
                name: "get_x".into(),
                arguments: "{\"a\":1}".into(),
            },
        };
        let v = serde_json::to_value(&call).unwrap();
        assert_eq!(v["id"], "call_1");
        assert_eq!(v["type"], "function"); // `kind` serializes as `type`
        assert_eq!(v["function"]["name"], "get_x");
        assert_eq!(v["function"]["arguments"], "{\"a\":1}");
    }

    #[test]
    fn usage_is_exact_copy_type() {
        let u = Usage {
            prompt_tokens: 7,
            completion_tokens: 3,
        };
        let v = serde_json::to_value(u).unwrap();
        assert_eq!(v["prompt_tokens"], 7);
        assert_eq!(v["completion_tokens"], 3);
    }

    #[test]
    fn stream_delta_omits_empty_choices_and_null_usage() {
        let d = ChatStreamDelta {
            id: "id".into(),
            object: "chat.completion.chunk",
            model: "m".into(),
            choices: vec![],
            usage: None,
        };
        let v = serde_json::to_value(&d).unwrap();
        assert!(v.get("choices").is_none(), "empty choices omitted");
        assert!(v.get("usage").is_none(), "null usage omitted");
    }

    #[test]
    fn completion_response_round_trips_through_json() {
        let resp = ChatCompletionResponse {
            id: "chatcmpl-1".into(),
            object: "chat.completion",
            model: "qwen".into(),
            choices: vec![Choice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".into(),
                    content: "hi".into(),
                    tool_calls: None,
                    tool_call_id: None,
                },
                finish_reason: "stop".into(),
            }],
            usage: Usage {
                prompt_tokens: 2,
                completion_tokens: 1,
            },
        };
        let j = serde_json::to_string(&resp).unwrap();
        let back: serde_json::Value = serde_json::from_str(&j).unwrap();
        assert_eq!(back["choices"][0]["message"]["content"], "hi");
        assert_eq!(back["usage"]["prompt_tokens"], 2);
        assert_eq!(back["object"], "chat.completion");
    }

    #[test]
    fn request_deserializes_from_openai_wire() {
        // A caller's request body in the exact OpenAI shape.
        let body = r#"{
            "model": "qwen",
            "messages": [{"role":"user","content":"hi"}],
            "temperature": 0.2,
            "max_tokens": 32,
            "stream": true,
            "tools": [{"type":"function","function":{"name":"f","parameters":{}}}]
        }"#;
        let r: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert_eq!(r.model, "qwen");
        assert_eq!(r.messages.len(), 1);
        assert_eq!(r.temperature, Some(0.2));
        assert!(r.stream);
        assert_eq!(r.tools.len(), 1);
        assert!(r.validate().is_ok());
    }

    #[test]
    fn wire_error_status_mapping() {
        assert_eq!(WireError::Bad("x".into()).status(), 400);
        assert_eq!(WireError::Unprocessable("x".into()).status(), 422);
    }
}
