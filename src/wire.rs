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

/// The registry row's full shape (the admin + loader contract).
#[derive(Debug, Clone, Serialize, Deserialize)]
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
                return Err(WireError::Bad("temperature must be within [0.0, 2.0]".into()));
            }
        }
        if let Some(mt) = self.max_tokens {
            if mt == 0 || mt > 8192 {
                return Err(WireError::Bad(
                    "max_tokens must be within [1, 8192]".into(),
                ));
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
