// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! Responses API and conversation wire DTOs (infer DESIGN.md §4).
//!
//! The Responses surface is ITEM-shaped, not message-shaped: `input`
//! accepts either a plain string or a list of items, and the reply is an
//! ordered `output` array whose entries are `message` and `function_call`
//! items rather than `choices`. Items are the storage unit as well
//! (`infer.conversation_items.item`), so a stored item replays verbatim
//! on the next turn with no lossy conversion.
//!
//! This module owns the pure translation layer: request validation, item
//! normalization, and the chat-message projection the engine consumes.
//! Everything here runs without I/O and is unit tested directly.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

use crate::wire::{ChatCompletionRequest, ChatMessage, ToolDef};

/// Upper bound on replayed context depth (the `previous_response_id`
/// chain walk, DESIGN.md §3 invariant 9).
pub const MAX_CHAIN_DEPTH: usize = 32;

/// Upper bound on `input` items in one request.
pub const MAX_INPUT_ITEMS: usize = 256;

/// Upper bound on `instructions` characters.
pub const MAX_INSTRUCTIONS_CHARS: usize = 32_768;

/// Lower bound on `max_output_tokens` (mirrors the vendor floor; a
/// smaller budget cannot produce a usable answer).
pub const MIN_OUTPUT_TOKENS: u32 = 16;

/// Upper bound on conversation items added in one call.
pub const MAX_CONVERSATION_ITEMS: usize = 20;

/// Prefix of a response id.
pub const RESPONSE_ID_PREFIX: &str = "resp_";
/// Prefix of a conversation id.
pub const CONVERSATION_ID_PREFIX: &str = "conv_";
/// Prefix of an output message item id.
pub const MESSAGE_ID_PREFIX: &str = "msg_";
/// Prefix of a function-call item id.
pub const FUNCTION_CALL_ID_PREFIX: &str = "fc_";
/// Prefix of a function-call correlation id.
pub const CALL_ID_PREFIX: &str = "call_";

/// Build a public id from a prefix and a UUID (the DB primary key is the
/// UUID; the prefix is a wire convention and never reaches the database).
pub fn public_id(prefix: &str, id: uuid::Uuid) -> String {
    format!("{prefix}{}", id.simple())
}

/// Parse a public id back to its UUID. `None` means the caller sent
/// something that cannot be one of ours.
pub fn parse_public_id(prefix: &str, value: &str) -> Option<uuid::Uuid> {
    let rest = value.strip_prefix(prefix)?;
    uuid::Uuid::parse_str(rest).ok()
}

/// A reference to a conversation: either the bare id or the `{id}`
/// object form.
#[derive(Debug, Clone, Deserialize, ToSchema)]
#[serde(untagged)]
pub enum ConversationRef {
    /// `"conv_..."`.
    Id(String),
    /// `{"id": "conv_..."}`.
    Object {
        /// The conversation id.
        id: String,
    },
}

impl ConversationRef {
    /// The referenced id.
    pub fn id(&self) -> &str {
        match self {
            ConversationRef::Id(s) => s,
            ConversationRef::Object { id } => id,
        }
    }
}

/// The request `input`: a plain string (one user message) or a list of
/// items.
#[derive(Debug, Clone, Deserialize, ToSchema)]
#[serde(untagged)]
pub enum ResponsesInput {
    /// `"hello"`.
    Text(String),
    /// A list of input items.
    Items(Vec<serde_json::Value>),
}

/// A declared tool on the Responses surface (flat `function` shape).
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ResponsesTool {
    /// `function` - the only kind this runtime executes.
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    /// The function name.
    #[serde(default)]
    pub name: Option<String>,
    /// The function description (shown to the model).
    #[serde(default)]
    pub description: Option<String>,
    /// The JSON-Schema parameters object.
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
    /// Strict schema adherence flag (accepted; the runtime renders it
    /// into the tool description but cannot constrain decoding).
    #[serde(default)]
    pub strict: Option<bool>,
}

/// The `text` configuration (output format).
#[derive(Debug, Clone, Default, Deserialize, ToSchema)]
pub struct TextConfig {
    /// The format block.
    #[serde(default)]
    pub format: Option<TextFormat>,
}

/// The output format.
#[derive(Debug, Clone, Deserialize, ToSchema)]
pub struct TextFormat {
    /// `text` or `json_object`.
    #[serde(rename = "type")]
    pub kind: String,
}

/// `POST /v1/responses` request.
#[derive(Debug, Clone, Deserialize, ToSchema)]
pub struct ResponsesRequest {
    /// The served model (empty = the active chat model).
    #[serde(default)]
    pub model: Option<String>,
    /// The input.
    #[serde(default)]
    pub input: Option<ResponsesInput>,
    /// A system/developer instruction inserted ahead of the input. When
    /// `previous_response_id` is set the earlier instructions are NOT
    /// carried over - this is the swap point.
    #[serde(default)]
    pub instructions: Option<String>,
    /// Output token cap.
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f64>,
    /// Nucleus sampling mass.
    #[serde(default)]
    pub top_p: Option<f64>,
    /// Stream lifecycle events over SSE.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Persist the response for later retrieval (default true).
    #[serde(default)]
    pub store: Option<bool>,
    /// Continue from an earlier response (its context is replayed).
    /// Mutually exclusive with `conversation`.
    #[serde(default)]
    pub previous_response_id: Option<String>,
    /// Attach to a conversation (its items are prepended; this turn is
    /// appended afterwards). Mutually exclusive with
    /// `previous_response_id`.
    #[serde(default)]
    pub conversation: Option<ConversationRef>,
    /// The declared tools.
    #[serde(default)]
    pub tools: Option<Vec<ResponsesTool>>,
    /// `auto` | `none` | `required` | `{"type":"function","name":"x"}`.
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    /// Free-form key/value metadata (16 pairs, 64/512 char bounds).
    #[serde(default)]
    pub metadata: Option<BTreeMap<String, String>>,
    /// The output format configuration.
    #[serde(default)]
    pub text: Option<TextConfig>,
    /// `auto` | `disabled`.
    #[serde(default)]
    pub truncation: Option<String>,
    /// Accepted for wire compatibility; the runtime serializes tool
    /// calls one turn at a time.
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    /// Deterministic sampling seed.
    #[serde(default)]
    pub seed: Option<u64>,
}

impl ResponsesRequest {
    /// The input items (never empty when at least a string was given).
    pub fn input_items(&self) -> Vec<serde_json::Value> {
        match &self.input {
            None => vec![],
            Some(ResponsesInput::Text(t)) => {
                vec![serde_json::json!({ "type": "message", "role": "user", "content": t })]
            }
            Some(ResponsesInput::Items(items)) => items.clone(),
        }
    }

    /// Whether the response is persisted (default true).
    pub fn store(&self) -> bool {
        self.store.unwrap_or(true)
    }

    /// Whether lifecycle events are streamed.
    pub fn stream(&self) -> bool {
        self.stream.unwrap_or(false)
    }

    /// Validate the request shape (DESIGN.md §4 request lifecycle).
    pub fn validate(&self) -> Result<(), WireError> {
        if self.previous_response_id.is_some() && self.conversation.is_some() {
            return Err(WireError::Bad(
                "previous_response_id and conversation are mutually exclusive".into(),
            ));
        }
        if let Some(i) = &self.instructions {
            if i.len() > MAX_INSTRUCTIONS_CHARS {
                return Err(WireError::Bad(format!(
                    "instructions exceeds the {MAX_INSTRUCTIONS_CHARS}-character cap"
                )));
            }
        }
        let items = self.input_items();
        if items.len() > MAX_INPUT_ITEMS {
            return Err(WireError::Bad(format!(
                "input exceeds the {MAX_INPUT_ITEMS}-item cap"
            )));
        }
        if items.is_empty()
            && self.instructions.is_none()
            && self.previous_response_id.is_none()
            && self.conversation.is_none()
        {
            return Err(WireError::Bad(
                "input is required (or instructions with prior context)".into(),
            ));
        }
        if let Some(m) = self.max_output_tokens {
            if m < MIN_OUTPUT_TOKENS {
                return Err(WireError::Bad(format!(
                    "max_output_tokens must be at least {MIN_OUTPUT_TOKENS}"
                )));
            }
        }
        if let Some(t) = self.temperature {
            if !(0.0..=2.0).contains(&t) {
                return Err(WireError::Bad(
                    "temperature must be within [0.0, 2.0]".into(),
                ));
            }
        }
        if let Some(p) = self.top_p {
            if !(0.0..=1.0).contains(&p) || p == 0.0 {
                return Err(WireError::Bad("top_p must be within (0.0, 1.0]".into()));
            }
        }
        match self.truncation.as_deref() {
            None | Some("auto") | Some("disabled") => {}
            Some(other) => {
                return Err(WireError::Bad(format!(
                    "truncation '{other}' is not auto|disabled"
                )))
            }
        }
        if let Some(md) = &self.metadata {
            if md.len() > 16 {
                return Err(WireError::Bad("metadata exceeds 16 pairs".into()));
            }
            for (k, v) in md {
                if k.len() > 64 {
                    return Err(WireError::Bad(format!(
                        "metadata key '{k}' exceeds 64 characters"
                    )));
                }
                if v.len() > 512 {
                    return Err(WireError::Bad(format!(
                        "metadata value for '{k}' exceeds 512 characters"
                    )));
                }
            }
        }
        if let Some(format) = self.text.as_ref().and_then(|t| t.format.as_ref()) {
            match format.kind.as_str() {
                "text" | "json_object" => {}
                "json_schema" => {
                    return Err(WireError::Unprocessable(
                        "text.format json_schema requires constrained decoding, which this runtime \
                         does not implement - use json_object with the schema in the instructions"
                            .into(),
                    ))
                }
                other => {
                    return Err(WireError::Bad(format!(
                        "text.format '{other}' is not text|json_object"
                    )))
                }
            }
        }
        if let Some(tools) = &self.tools {
            for tool in tools {
                match tool.kind.as_deref() {
                    Some("function") | None => {}
                    Some(other) => {
                        return Err(WireError::Unprocessable(format!(
                            "tool '{other}' is not supported - this runtime executes function \
                             tools only"
                        )))
                    }
                }
                if tool.name.as_deref().unwrap_or_default().is_empty() {
                    return Err(WireError::Bad("a function tool must carry a name".into()));
                }
            }
        }
        self.chat_tool_choice()?;
        // A forced single function must be one of the declared tools -
        // checked here so the rejection happens before slot admission.
        if let ChatToolChoice::Function(name) = self.chat_tool_choice()? {
            let declared = self
                .tools
                .as_ref()
                .map(|tools| {
                    tools
                        .iter()
                        .any(|t| t.name.as_deref() == Some(name.as_str()))
                })
                .unwrap_or(false);
            if !declared {
                return Err(WireError::Unprocessable(format!(
                    "tool_choice names function '{name}' which is not declared in tools"
                )));
            }
        }
        // Validate every input item shape up front - a malformed item is
        // a 400 before any generation slot is taken.
        for item in items {
            item_to_chat(&item)?;
        }
        Ok(())
    }

    /// Project `tool_choice` onto the chat surface, honouring the forced
    /// single-function form by narrowing the declared tool set.
    fn chat_tool_choice(&self) -> Result<ChatToolChoice, WireError> {
        match &self.tool_choice {
            None => Ok(ChatToolChoice::Auto),
            Some(serde_json::Value::String(s)) => match s.as_str() {
                "auto" => Ok(ChatToolChoice::Auto),
                "none" => Ok(ChatToolChoice::None),
                "required" => Ok(ChatToolChoice::Required),
                other => Err(WireError::Bad(format!(
                    "tool_choice '{other}' is not auto|none|required"
                ))),
            },
            Some(serde_json::Value::Object(map)) => {
                let kind = map.get("type").and_then(|v| v.as_str()).unwrap_or_default();
                if kind != "function" {
                    return Err(WireError::Unprocessable(format!(
                        "tool_choice '{kind}' is not supported - function tools only"
                    )));
                }
                let name = map
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|n| !n.is_empty())
                    .ok_or_else(|| {
                        WireError::Bad("a forced function tool_choice needs a name".into())
                    })?;
                Ok(ChatToolChoice::Function(name.to_string()))
            }
            Some(_) => Err(WireError::Bad(
                "tool_choice must be a string or a function object".into(),
            )),
        }
    }

    /// Build the chat-completions request the engine consumes: the
    /// replayed context, the instructions, and this turn's input.
    pub fn to_chat_request(
        &self,
        context: &[serde_json::Value],
        model: &str,
    ) -> Result<ChatCompletionRequest, WireError> {
        let mut messages: Vec<ChatMessage> = Vec::new();
        if let Some(instructions) = &self.instructions {
            messages.push(ChatMessage::text("system", instructions.clone()));
        }
        for item in context.iter().chain(self.input_items().iter()) {
            messages.extend(item_to_chat(item)?);
        }
        if messages.is_empty() {
            return Err(WireError::Bad("no input messages to send".into()));
        }
        if let Some(format) = self.text.as_ref().and_then(|t| t.format.as_ref()) {
            if format.kind == "json_object" {
                // The model must be told to emit JSON: the runtime has no
                // decoder-level constraint, so the instruction is the
                // contract (DESIGN.md §4 - documented, not silent).
                messages.insert(
                    0,
                    ChatMessage::text(
                        "system",
                        "Reply with a single valid JSON object and nothing else.",
                    ),
                );
            }
        }

        let choice = self.chat_tool_choice()?;
        let declared = self.tools.clone().unwrap_or_default();
        let (tools, tool_choice) = match &choice {
            ChatToolChoice::Function(name) => {
                let narrowed: Vec<ToolDef> = declared
                    .iter()
                    .filter(|t| t.name.as_deref() == Some(name.as_str()))
                    .map(chat_tool_def)
                    .collect();
                if narrowed.is_empty() {
                    return Err(WireError::Unprocessable(format!(
                        "tool_choice names function '{name}' which is not declared in tools"
                    )));
                }
                (narrowed, Some("required".to_string()))
            }
            ChatToolChoice::Auto => (declared.iter().map(chat_tool_def).collect(), None),
            ChatToolChoice::None => (declared.iter().map(chat_tool_def).collect(), Some("none".into())),
            ChatToolChoice::Required => (
                declared.iter().map(chat_tool_def).collect(),
                Some("required".into()),
            ),
        };

        Ok(ChatCompletionRequest {
            model: model.to_string(),
            messages,
            temperature: self.temperature,
            max_tokens: self.max_output_tokens,
            seed: self.seed,
            stream: false,
            stream_options: None,
            tools,
            tool_choice,
            stop: None,
        })
    }
}

/// The normalized tool-choice decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatToolChoice {
    /// The model decides.
    Auto,
    /// No tools this turn.
    None,
    /// At least one tool call required.
    Required,
    /// Exactly this function (the tool set is narrowed to it).
    Function(String),
}

/// Project a Responses tool onto the chat surface's nested `function`
/// shape (the shape every chat template already understands).
fn chat_tool_def(tool: &ResponsesTool) -> ToolDef {
    ToolDef {
        function: serde_json::json!({
            "type": "function",
            "function": {
                "name": tool.name.clone().unwrap_or_default(),
                "description": tool.description.clone().unwrap_or_default(),
                "parameters": tool.parameters.clone().unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}})),
            }
        }),
    }
}

/// Project ONE Responses item onto chat messages. A `function_call` item
/// becomes an assistant tool-call message; a `function_call_output` item
/// becomes a `tool` message; a `message` item becomes one message of its
/// role. Text-only: image and file parts are refused honestly.
pub fn item_to_chat(item: &serde_json::Value) -> Result<Vec<ChatMessage>, WireError> {
    let kind = item
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("message");
    match kind {
        "message" => {
            let role = item
                .get("role")
                .and_then(|v| v.as_str())
                .ok_or_else(|| WireError::Bad("a message item needs a role".into()))?;
            let role = match role {
                "developer" => "system",
                "user" | "system" | "assistant" => role,
                other => {
                    return Err(WireError::Bad(format!(
                        "item role '{other}' is not user|assistant|system|developer"
                    )))
                }
            };
            let content = item.get("content").ok_or_else(|| {
                WireError::Bad("a message item needs content".into())
            })?;
            let text = content_text(content)?;
            Ok(vec![ChatMessage::text(role, text)])
        }
        "function_call" => {
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| WireError::Bad("a function_call item needs a name".into()))?;
            let arguments = match item.get("arguments") {
                Some(serde_json::Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "{}".to_string(),
            };
            let call_id = item
                .get("call_id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| public_id(CALL_ID_PREFIX, uuid::Uuid::new_v4()));
            Ok(vec![ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: Some(serde_json::json!([{
                    "id": call_id,
                    "type": "function",
                    "function": { "name": name, "arguments": arguments },
                }])),
                tool_call_id: None,
            }])
        }
        "function_call_output" => {
            let call_id = item
                .get("call_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    WireError::Bad("a function_call_output item needs a call_id".into())
                })?;
            let output = match item.get("output") {
                Some(serde_json::Value::String(s)) => s.clone(),
                Some(other) => content_text(other)?,
                None => String::new(),
            };
            Ok(vec![ChatMessage {
                role: "tool".into(),
                content: output,
                tool_calls: None,
                tool_call_id: Some(call_id.to_string()),
            }])
        }
        "item_reference" => Err(WireError::Unprocessable(
            "item_reference needs the server to resolve it - send the items inline".into(),
        )),
        other => Err(WireError::Unprocessable(format!(
            "item type '{other}' is not supported - this runtime accepts text messages, \
             function_call, and function_call_output items"
        ))),
    }
}

/// Flatten a content value (string or part list) to text.
fn content_text(content: &serde_json::Value) -> Result<String, WireError> {
    match content {
        serde_json::Value::String(s) => Ok(s.clone()),
        serde_json::Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                match part.get("type").and_then(|v| v.as_str()).unwrap_or_default() {
                    "input_text" | "output_text" | "text" => {
                        out.push_str(
                            part.get("text")
                                .and_then(|v| v.as_str())
                                .unwrap_or_default(),
                        );
                    }
                    "input_image" => {
                        return Err(WireError::Unprocessable(
                            "image input is not supported - the runtime serves text models".into(),
                        ))
                    }
                    "input_file" => {
                        return Err(WireError::Unprocessable(
                            "file input is not supported - the runtime serves text models".into(),
                        ))
                    }
                    other => {
                        return Err(WireError::Unprocessable(format!(
                            "content part '{other}' is not supported"
                        )))
                    }
                }
            }
            Ok(out)
        }
        serde_json::Value::Null => Ok(String::new()),
        other => Err(WireError::Bad(format!(
            "content must be a string or a part list, got '{other}'"
        ))),
    }
}

/// Build an output `message` item carrying `text`.
pub fn output_message_item(text: &str) -> serde_json::Value {
    serde_json::json!({
        "id": public_id(MESSAGE_ID_PREFIX, uuid::Uuid::new_v4()),
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [{ "type": "output_text", "text": text, "annotations": [] }],
    })
}

/// Build an output `function_call` item.
pub fn output_function_call_item(name: &str, arguments: &str, call_id: &str) -> serde_json::Value {
    serde_json::json!({
        "id": public_id(FUNCTION_CALL_ID_PREFIX, uuid::Uuid::new_v4()),
        "type": "function_call",
        "status": "completed",
        "name": name,
        "arguments": arguments,
        "call_id": call_id,
    })
}

/// The aggregated `output_text` convenience field (the SDKs read it).
pub fn aggregate_output_text(output: &[serde_json::Value]) -> String {
    let mut text = String::new();
    for item in output {
        if item.get("type").and_then(|v| v.as_str()) != Some("message") {
            continue;
        }
        if let Some(parts) = item.get("content").and_then(|v| v.as_array()) {
            for part in parts {
                if part.get("type").and_then(|v| v.as_str()) == Some("output_text") {
                    text.push_str(part.get("text").and_then(|v| v.as_str()).unwrap_or_default());
                }
            }
        }
    }
    text
}

/// Token accounting on the Responses surface.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, ToSchema)]
pub struct ResponsesUsage {
    /// Prompt tokens.
    pub input_tokens: u64,
    /// Input token breakdown.
    pub input_tokens_details: InputTokensDetails,
    /// Completion tokens.
    pub output_tokens: u64,
    /// Output token breakdown.
    pub output_tokens_details: OutputTokensDetails,
    /// Sum of the two.
    pub total_tokens: u64,
}

/// The input breakdown (the runtime does no prompt caching, so both
/// counters are honestly zero).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, ToSchema)]
pub struct InputTokensDetails {
    /// Tokens served from a prompt cache.
    pub cached_tokens: u64,
    /// Tokens written to a prompt cache.
    pub cache_write_tokens: u64,
}

/// The output breakdown (no reasoning tokens are tracked).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, ToSchema)]
pub struct OutputTokensDetails {
    /// Reasoning tokens.
    pub reasoning_tokens: u64,
}

impl ResponsesUsage {
    /// Map the engine's exact counts onto the Responses shape.
    pub fn from_usage(usage: crate::wire::Usage) -> Self {
        Self {
            input_tokens: usage.prompt_tokens,
            input_tokens_details: InputTokensDetails {
                cached_tokens: 0,
                cache_write_tokens: 0,
            },
            output_tokens: usage.completion_tokens,
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: 0,
            },
            total_tokens: usage.prompt_tokens + usage.completion_tokens,
        }
    }
}

/// The response object returned by create/get.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ResponseObject {
    /// `resp_...`.
    pub id: String,
    /// Always `response`.
    pub object: &'static str,
    /// Creation time (Unix seconds).
    pub created_at: i64,
    /// `completed` | `incomplete` | `failed` | `in_progress`.
    pub status: String,
    /// Why the response is incomplete.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub incomplete_details: Option<serde_json::Value>,
    /// The model that generated it.
    pub model: String,
    /// The ordered output items.
    pub output: Vec<serde_json::Value>,
    /// The aggregated assistant text.
    pub output_text: String,
    /// Token accounting.
    pub usage: Option<ResponsesUsage>,
    /// The instructions echoed back.
    pub instructions: Option<String>,
    /// The output cap echoed back.
    pub max_output_tokens: Option<u32>,
    /// The temperature echoed back.
    pub temperature: Option<f64>,
    /// The nucleus mass echoed back.
    pub top_p: Option<f64>,
    /// The resolved tool choice.
    pub tool_choice: serde_json::Value,
    /// The declared tools as accepted.
    pub tools: Vec<serde_json::Value>,
    /// Whether parallel tool calls were requested.
    pub parallel_tool_calls: bool,
    /// The continued-from response.
    pub previous_response_id: Option<String>,
    /// The conversation this turn belongs to.
    pub conversation: Option<serde_json::Value>,
    /// Whether the response was persisted.
    pub store: bool,
    /// The caller's metadata.
    pub metadata: BTreeMap<String, String>,
    /// Completion time (Unix seconds).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<i64>,
    /// The error, when the generation failed.
    pub error: Option<serde_json::Value>,
}

/// A conversation object.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ConversationObject {
    /// `conv_...`.
    pub id: String,
    /// Always `conversation`.
    pub object: &'static str,
    /// Creation time (Unix seconds).
    pub created_at: i64,
    /// Caller metadata.
    pub metadata: BTreeMap<String, String>,
}

/// `POST /v1/conversations` request.
#[derive(Debug, Clone, Default, Deserialize, ToSchema)]
pub struct CreateConversationRequest {
    /// Initial items (at most 20).
    #[serde(default)]
    pub items: Option<Vec<serde_json::Value>>,
    /// Caller metadata.
    #[serde(default)]
    pub metadata: Option<BTreeMap<String, String>>,
}

/// `POST /v1/conversations/{id}` request (metadata replacement).
#[derive(Debug, Clone, Default, Deserialize, ToSchema)]
pub struct UpdateConversationRequest {
    /// The replacement metadata map.
    #[serde(default)]
    pub metadata: Option<BTreeMap<String, String>>,
}

/// `POST /v1/conversations/{id}/items` request.
#[derive(Debug, Clone, Deserialize, ToSchema)]
pub struct CreateItemsRequest {
    /// The items to append (at most 20).
    pub items: Vec<serde_json::Value>,
}

/// A page of items.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ItemListResponse {
    /// Always `list`.
    pub object: &'static str,
    /// The items in conversation order.
    pub data: Vec<serde_json::Value>,
    /// The first id on the page.
    pub first_id: Option<String>,
    /// The last id on the page.
    pub last_id: Option<String>,
    /// Whether more items follow.
    pub has_more: bool,
}

/// Re-export the shared wire error so this module's public surface is
/// self-contained.
pub use crate::wire::WireError;

/// Validate a metadata map (shared by requests and conversation bodies).
pub fn validate_metadata(md: &BTreeMap<String, String>) -> Result<(), WireError> {
    if md.len() > 16 {
        return Err(WireError::Bad("metadata exceeds 16 pairs".into()));
    }
    for (k, v) in md {
        if k.len() > 64 {
            return Err(WireError::Bad(format!(
                "metadata key '{k}' exceeds 64 characters"
            )));
        }
        if v.len() > 512 {
            return Err(WireError::Bad(format!(
                "metadata value for '{k}' exceeds 512 characters"
            )));
        }
    }
    Ok(())
}

/// Validate an items list (shape + count) before it is stored.
pub fn validate_items(items: &[serde_json::Value]) -> Result<(), WireError> {
    if items.len() > MAX_CONVERSATION_ITEMS {
        return Err(WireError::Bad(format!(
            "at most {MAX_CONVERSATION_ITEMS} items per call"
        )));
    }
    for item in items {
        item_to_chat(item)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(json: serde_json::Value) -> ResponsesRequest {
        serde_json::from_value(json).unwrap()
    }

    // ── id helpers ──────────────────────────────────────────────────────

    #[test]
    fn public_id_round_trips() {
        let id = uuid::Uuid::new_v4();
        let wire = public_id(RESPONSE_ID_PREFIX, id);
        assert!(wire.starts_with("resp_"));
        assert_eq!(parse_public_id(RESPONSE_ID_PREFIX, &wire), Some(id));
    }

    #[test]
    fn public_id_rejects_foreign_shapes() {
        assert_eq!(parse_public_id(RESPONSE_ID_PREFIX, "conv_123"), None);
        assert_eq!(parse_public_id(RESPONSE_ID_PREFIX, "resp_notauuid"), None);
    }

    // ── input normalization ─────────────────────────────────────────────

    #[test]
    fn text_input_becomes_one_user_message() {
        let r = req(serde_json::json!({ "input": "hi" }));
        let items = r.input_items();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["role"], "user");
        assert_eq!(items[0]["content"], "hi");
    }

    #[test]
    fn developer_role_projects_to_system() {
        let msgs = item_to_chat(&serde_json::json!({
            "type": "message", "role": "developer", "content": "be brief"
        }))
        .unwrap();
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content, "be brief");
    }

    #[test]
    fn content_parts_are_concatenated() {
        let msgs = item_to_chat(&serde_json::json!({
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "a"},
                {"type": "input_text", "text": "b"}
            ]
        }))
        .unwrap();
        assert_eq!(msgs[0].content, "ab");
    }

    #[test]
    fn image_part_is_refused_honestly() {
        let e = item_to_chat(&serde_json::json!({
            "type": "message",
            "role": "user",
            "content": [{"type": "input_image", "image_url": "https://x/y.png"}]
        }))
        .unwrap_err();
        assert_eq!(e.status(), 422);
        assert!(e.to_string().contains("text models"));
    }

    #[test]
    fn function_call_item_becomes_assistant_tool_call() {
        let msgs = item_to_chat(&serde_json::json!({
            "type": "function_call",
            "call_id": "call_1",
            "name": "get_weather",
            "arguments": "{\"city\":\"Oslo\"}"
        }))
        .unwrap();
        assert_eq!(msgs[0].role, "assistant");
        let calls = msgs[0].tool_calls.as_ref().unwrap();
        assert_eq!(calls[0]["id"], "call_1");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
    }

    #[test]
    fn function_call_output_becomes_tool_message() {
        let msgs = item_to_chat(&serde_json::json!({
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "sunny"
        }))
        .unwrap();
        assert_eq!(msgs[0].role, "tool");
        assert_eq!(msgs[0].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(msgs[0].content, "sunny");
    }

    #[test]
    fn unknown_item_type_is_unprocessable() {
        let e = item_to_chat(&serde_json::json!({ "type": "web_search_call" })).unwrap_err();
        assert_eq!(e.status(), 422);
    }

    // ── request validation ──────────────────────────────────────────────

    #[test]
    fn minimal_request_validates() {
        assert!(req(serde_json::json!({ "input": "hi" })).validate().is_ok());
    }

    #[test]
    fn empty_input_without_context_is_rejected() {
        let e = req(serde_json::json!({})).validate().unwrap_err();
        assert!(e.to_string().contains("input is required"));
    }

    #[test]
    fn previous_response_id_and_conversation_are_exclusive() {
        let e = req(serde_json::json!({
            "input": "hi",
            "previous_response_id": "resp_x",
            "conversation": "conv_y"
        }))
        .validate()
        .unwrap_err();
        assert!(e.to_string().contains("mutually exclusive"));
    }

    #[test]
    fn max_output_tokens_floor_is_enforced() {
        let e = req(serde_json::json!({ "input": "hi", "max_output_tokens": 4 }))
            .validate()
            .unwrap_err();
        assert!(e.to_string().contains("at least 16"));
        assert!(req(serde_json::json!({ "input": "hi", "max_output_tokens": 16 }))
            .validate()
            .is_ok());
    }

    #[test]
    fn temperature_and_top_p_bounds() {
        assert!(req(serde_json::json!({ "input": "hi", "temperature": 2.0 }))
            .validate()
            .is_ok());
        assert!(req(serde_json::json!({ "input": "hi", "temperature": 2.5 }))
            .validate()
            .is_err());
        assert!(req(serde_json::json!({ "input": "hi", "top_p": 1.0 }))
            .validate()
            .is_ok());
        assert!(req(serde_json::json!({ "input": "hi", "top_p": 0.0 }))
            .validate()
            .is_err());
    }

    #[test]
    fn json_schema_format_is_refused_with_the_reason() {
        let e = req(serde_json::json!({
            "input": "hi",
            "text": { "format": { "type": "json_schema", "name": "x", "schema": {} } }
        }))
        .validate()
        .unwrap_err();
        assert_eq!(e.status(), 422);
        assert!(e.to_string().contains("constrained decoding"));
    }

    #[test]
    fn json_object_format_is_accepted_and_injects_the_instruction() {
        let r = req(serde_json::json!({
            "input": "hi",
            "text": { "format": { "type": "json_object" } }
        }));
        assert!(r.validate().is_ok());
        let chat = r.to_chat_request(&[], "m").unwrap();
        assert_eq!(chat.messages[0].role, "system");
        assert!(chat.messages[0].content.contains("JSON"));
    }

    #[test]
    fn builtin_tools_are_refused() {
        let e = req(serde_json::json!({
            "input": "hi",
            "tools": [{ "type": "web_search" }]
        }))
        .validate()
        .unwrap_err();
        assert_eq!(e.status(), 422);
    }

    #[test]
    fn function_tool_requires_a_name() {
        let e = req(serde_json::json!({
            "input": "hi",
            "tools": [{ "type": "function" }]
        }))
        .validate()
        .unwrap_err();
        assert!(e.to_string().contains("name"));
    }

    #[test]
    fn forced_function_narrows_the_tool_set_and_requires_a_call() {
        let r = req(serde_json::json!({
            "input": "hi",
            "tools": [
                { "type": "function", "name": "a", "parameters": {} },
                { "type": "function", "name": "b", "parameters": {} }
            ],
            "tool_choice": { "type": "function", "name": "b" }
        }));
        assert!(r.validate().is_ok());
        let chat = r.to_chat_request(&[], "m").unwrap();
        assert_eq!(chat.tools.len(), 1);
        assert_eq!(chat.tool_choice.as_deref(), Some("required"));
        let v = serde_json::to_value(&chat.tools[0]).unwrap();
        assert_eq!(v["function"]["name"], "b");
    }

    #[test]
    fn forced_function_must_be_declared() {
        let r = req(serde_json::json!({
            "input": "hi",
            "tools": [{ "type": "function", "name": "a", "parameters": {} }],
            "tool_choice": { "type": "function", "name": "zzz" }
        }));
        let e = r.validate().unwrap_err();
        assert_eq!(e.status(), 422);
    }

    #[test]
    fn tool_choice_none_and_required_pass_through() {
        let none = req(serde_json::json!({ "input": "hi", "tool_choice": "none" }))
            .to_chat_request(&[], "m")
            .unwrap();
        assert_eq!(none.tool_choice.as_deref(), Some("none"));
        let required = req(serde_json::json!({ "input": "hi", "tool_choice": "required" }))
            .to_chat_request(&[], "m")
            .unwrap();
        assert_eq!(required.tool_choice.as_deref(), Some("required"));
    }

    // ── context projection ──────────────────────────────────────────────

    #[test]
    fn instructions_precede_the_replayed_context_and_input() {
        let r = req(serde_json::json!({
            "input": "and now?",
            "instructions": "be terse"
        }));
        let ctx = vec![
            serde_json::json!({"type":"message","role":"user","content":"first"}),
            serde_json::json!({"type":"message","role":"assistant","content":"answer"}),
        ];
        let chat = r.to_chat_request(&ctx, "m").unwrap();
        let roles: Vec<&str> = chat.messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, vec!["system", "user", "assistant", "user"]);
        assert_eq!(chat.messages[3].content, "and now?");
    }

    #[test]
    fn output_text_aggregation_skips_non_message_items() {
        let output = vec![
            serde_json::json!({"type":"function_call","name":"f"}),
            output_message_item("hello "),
            output_message_item("world"),
        ];
        assert_eq!(aggregate_output_text(&output), "hello world");
    }

    #[test]
    fn usage_maps_and_sums() {
        let u = ResponsesUsage::from_usage(crate::wire::Usage {
            prompt_tokens: 10,
            completion_tokens: 5,
        });
        assert_eq!(u.input_tokens, 10);
        assert_eq!(u.output_tokens, 5);
        assert_eq!(u.total_tokens, 15);
    }

    #[test]
    fn metadata_bounds_are_enforced() {
        let mut md = BTreeMap::new();
        md.insert("k".repeat(65), "v".to_string());
        assert!(validate_metadata(&md).is_err());
        let mut ok = BTreeMap::new();
        ok.insert("k".to_string(), "v".to_string());
        assert!(validate_metadata(&ok).is_ok());
    }

    #[test]
    fn item_count_cap_is_enforced() {
        let mut items = vec![];
        for i in 0..(MAX_CONVERSATION_ITEMS + 1) {
            items.push(serde_json::json!({"type":"message","role":"user","content":i.to_string()}));
        }
        assert!(validate_items(&items).is_err());
    }
}
