// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! Responses API and conversation handlers (infer DESIGN.md §4).
//!
//! The Responses surface is the item-shaped chat contract: a create call
//! either answers one `response` object or streams its lifecycle events,
//! stateful turns replay through `previous_response_id` or a
//! conversation, and every stored item replays verbatim on the next turn.
//!
//! Authorization follows the platform pipeline exactly like the chat
//! surface (cert-first verify -> Shield over live roles), with the
//! Responses scopes. Every persistence call stamps the caller's env on
//! its own connection - the tables are tenant-scoped (DESIGN.md §3).

use std::collections::BTreeMap;

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::stream::StreamExt;
use serde::Deserialize;
use tokio_stream::wrappers::ReceiverStream;
use utoipa::ToSchema;
use uuid::Uuid;

use crate::auth;
use crate::engine::GenEvent;
use crate::handlers::{
    admit_chat_generation, drain_chat_generation, overload_response, AppState,
};
use crate::policy;
use crate::responses_store as store;
use crate::responses_wire::{
    aggregate_output_text, output_function_call_item, output_message_item, parse_public_id,
    public_id, validate_items, validate_metadata, ConversationObject, ConversationRef,
    CreateConversationRequest, CreateItemsRequest, ItemListResponse, ResponseObject,
    ResponsesUsage, UpdateConversationRequest, CONVERSATION_ID_PREFIX, MAX_INPUT_ITEMS,
    RESPONSE_ID_PREFIX,
};
use crate::wire::WireError;

/// Map a wire error onto the HTTP error tuple.
fn err(e: WireError) -> (StatusCode, String) {
    (StatusCode::from_u16(e.status()).unwrap(), e.to_string())
}

/// Map an internal failure (a store error is never a client error).
fn internal<E: std::fmt::Display>(e: E) -> (StatusCode, String) {
    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}

/// `previous_response_id` resolves only inside the caller's environment.
const NOT_FOUND_RESPONSE: &str = "response not found in this environment";
/// A conversation id resolves only inside the caller's environment.
const NOT_FOUND_CONVERSATION: &str = "conversation not found in this environment";

/// Query for the response get/list surfaces.
#[derive(Debug, Deserialize, ToSchema)]
pub struct ResponseGetQuery {
    /// The environment the response belongs to (the RLS context). Absent
    /// means the caller's own environment.
    #[serde(default)]
    pub target_env_id: Option<String>,
}

/// Query for the item list surface.
#[derive(Debug, Deserialize, ToSchema)]
pub struct ItemListQuery {
    /// The environment the conversation belongs to.
    #[serde(default)]
    pub target_env_id: Option<String>,
    /// Page size (default 20, max 100).
    #[serde(default)]
    pub limit: Option<usize>,
    /// `asc` (default) or `desc`.
    #[serde(default)]
    pub order: Option<String>,
}

/// Verify the caller and authorize one Responses action.
async fn authorize(
    state: &AppState,
    headers: &HeaderMap,
    action: &str,
) -> Result<sentin8::auth::client::AuthContext, (StatusCode, String)> {
    let a = auth::verify_cert_or_token(&state.workload_registry, &state.config, headers).await?;
    policy::require_policy(
        &state.policy,
        &a,
        headers,
        sentin8::shield::EvalTarget::new(action),
    )
    .await?;
    Ok(a)
}

/// Resolve the target environment: an explicit `target_env_id` must be
/// the caller's own environment or one they administer.
fn resolve_env(
    a: &sentin8::auth::client::AuthContext,
    target: Option<&str>,
) -> Result<Uuid, (StatusCode, String)> {
    let own = a.env_id();
    let Some(target) = target.filter(|t| !t.is_empty()) else {
        return Ok(own);
    };
    let parsed = Uuid::parse_str(target)
        .map_err(|_| (StatusCode::BAD_REQUEST, "target_env_id is not a UUID".to_string()))?;
    if parsed == own || a.has_scope("sys:admin") || a.has_scope("sentin8:sys:admin") {
        return Ok(parsed);
    }
    Err((
        StatusCode::FORBIDDEN,
        "target_env_id is outside the caller's environment".to_string(),
    ))
}

/// A stored row projected onto the wire object.
fn response_object(row: &store::ResponseRow) -> ResponseObject {
    let output = match &row.output {
        serde_json::Value::Array(items) => items.clone(),
        _ => vec![],
    };
    let usage = row
        .usage
        .as_ref()
        .and_then(|u| serde_json::from_value::<ResponsesUsage>(u.clone()).ok());
    let metadata: BTreeMap<String, String> = serde_json::from_value(row.metadata.clone())
        .unwrap_or_default();
    ResponseObject {
        id: public_id(RESPONSE_ID_PREFIX, row.id),
        object: "response",
        created_at: row.created_at,
        status: row.status.clone(),
        incomplete_details: if row.status == "incomplete" {
            Some(serde_json::json!({ "reason": "max_output_tokens" }))
        } else {
            None
        },
        model: row.model.clone(),
        output_text: aggregate_output_text(&output),
        output,
        usage,
        instructions: row.instructions.clone(),
        max_output_tokens: None,
        temperature: None,
        top_p: None,
        tool_choice: serde_json::json!("auto"),
        tools: vec![],
        parallel_tool_calls: true,
        previous_response_id: row
            .previous_response_id
            .map(|id| public_id(RESPONSE_ID_PREFIX, id)),
        conversation: row
            .conversation_id
            .map(|id| serde_json::json!({ "id": public_id(CONVERSATION_ID_PREFIX, id) })),
        store: row.store,
        metadata,
        completed_at: row.completed_at,
        error: None,
    }
}

/// Build the output items from a drained generation.
fn output_items(outcome: &crate::handlers::GenerationOutcome) -> Vec<serde_json::Value> {
    if outcome.tool_calls.is_empty() {
        return vec![output_message_item(&outcome.content)];
    }
    outcome
        .tool_calls
        .iter()
        .map(|call| {
            output_function_call_item(
                &call.function.name,
                &call.function.arguments,
                &call.id,
            )
        })
        .collect()
}

/// Replay the context this turn inherits (conversation items or the
/// `previous_response_id` chain), newest-bounded by the input cap.
async fn replay_context(
    state: &AppState,
    env_id: Uuid,
    req: &crate::responses_wire::ResponsesRequest,
) -> Result<Vec<serde_json::Value>, (StatusCode, String)> {
    if let Some(prev) = &req.previous_response_id {
        let id = parse_public_id(RESPONSE_ID_PREFIX, prev)
            .ok_or_else(|| (StatusCode::BAD_REQUEST, "previous_response_id is malformed".to_string()))?;
        // A chain that does not resolve in this env is the caller's 404.
        match store::get_response(&state.pool, env_id, id).await {
            Ok(Some(_)) => {}
            Ok(None) => return Err((StatusCode::NOT_FOUND, NOT_FOUND_RESPONSE.to_string())),
            Err(e) => return Err(internal(e)),
        }
        return store::chain_context(&state.pool, env_id, id)
            .await
            .map_err(|_| (StatusCode::NOT_FOUND, NOT_FOUND_RESPONSE.to_string()));
    }
    if let Some(conv) = &req.conversation {
        let id = parse_public_id(CONVERSATION_ID_PREFIX, conv.id()).ok_or_else(|| {
            (StatusCode::BAD_REQUEST, "conversation id is malformed".to_string())
        })?;
        match store::get_conversation(&state.pool, env_id, id).await {
            Ok(Some(_)) => {}
            Ok(None) => {
                return Err((StatusCode::NOT_FOUND, NOT_FOUND_CONVERSATION.to_string()))
            }
            Err(e) => return Err(internal(e)),
        }
        return store::conversation_context(&state.pool, env_id, id, MAX_INPUT_ITEMS)
            .await
            .map_err(internal);
    }
    Ok(vec![])
}

/// The resolved conversation id (parsed from the request, if any).
fn requested_conversation(
    req: &crate::responses_wire::ResponsesRequest,
) -> Result<Option<Uuid>, (StatusCode, String)> {
    match &req.conversation {
        None => Ok(None),
        Some(ConversationRef::Id(s)) => parse_public_id(CONVERSATION_ID_PREFIX, s)
            .map(Some)
            .ok_or_else(|| {
                (StatusCode::BAD_REQUEST, "conversation id is malformed".to_string())
            }),
        Some(ConversationRef::Object { id }) => parse_public_id(CONVERSATION_ID_PREFIX, id)
            .map(Some)
            .ok_or_else(|| {
                (StatusCode::BAD_REQUEST, "conversation id is malformed".to_string())
            }),
    }
}

// ── Create ────────────────────────────────────────────────────────────────

/// `POST /v1/responses` - create a model response (buffered or SSE).
#[utoipa::path(
    post,
    operation_id = "infer.create_response",
    path = "/v1/responses",
    request_body = crate::responses_wire::ResponsesRequest,
    responses(
        (status = 200, description = "The response object, or the SSE lifecycle stream"),
        (status = 400, description = "Malformed request"),
        (status = 401, description = "Unverified caller"),
        (status = 403, description = "Denied by policy"),
        (status = 404, description = "previous_response_id / conversation not in this env"),
        (status = 422, description = "No active chat model, or an unsupported item"),
        (status = 429, description = "All generation slots busy"),
    ),
    tag = "infer",
)]
pub async fn create_response(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<crate::responses_wire::ResponsesRequest>,
) -> Result<Response, (StatusCode, String)> {
    let a = authorize(&state, &headers, "sentin8:infer:responses:write").await?;
    req.validate().map_err(err)?;
    let env_id = a.env_id();

    // Replay context, then project the whole turn onto the chat surface.
    let context = replay_context(&state, env_id, &req).await?;
    let input_items = req.input_items();
    let conversation_id = requested_conversation(&req)?;
    let chat = req
        .to_chat_request(&context, req.model.as_deref().unwrap_or_default())
        .map_err(err)?;
    let previous_id = match &req.previous_response_id {
        Some(prev) => Some(parse_public_id(RESPONSE_ID_PREFIX, prev).ok_or_else(|| {
            (StatusCode::BAD_REQUEST, "previous_response_id is malformed".to_string())
        })?),
        None => None,
    };
    let metadata = serde_json::to_value(req.metadata.clone().unwrap_or_default()).unwrap_or_default();

    let admitted = match admit_chat_generation(&state, &chat).await {
        Ok(a) => a,
        Err((status, msg)) if status == StatusCode::TOO_MANY_REQUESTS => {
            return Ok(overload_response(msg))
        }
        Err(e) => return Err(e),
    };
    let crate::handlers::AdmittedGeneration {
        handle,
        model_name,
    } = admitted;
    let id = Uuid::new_v4();
    let public_id_str = public_id(RESPONSE_ID_PREFIX, id);
    let created_at = chrono::Utc::now().timestamp();
    let tools_echo: Vec<serde_json::Value> = req
        .tools
        .clone()
        .unwrap_or_default()
        .into_iter()
        .map(|t| serde_json::to_value(t).unwrap_or_default())
        .collect();

    if req.stream() {
        let abort_arc = handle.abort_arc();
        let (tx, rx) = tokio::sync::mpsc::channel::<Event>(64);
        let stream_state = state.clone();
        let stored_input = input_items.clone();
        let stored_metadata = metadata.clone();
        let store_flag = req.store();
        let instructions = req.instructions.clone();
        let max_out = req.max_output_tokens;
        let temperature = req.temperature;
        let top_p = req.top_p;
        let tools_for_echo = tools_echo.clone();
        let echo_previous = req.previous_response_id.clone();
        let echo_conversation = conversation_id;
        tokio::spawn(async move {
            run_stream(
                stream_state,
                handle,
                tx,
                StreamSeed {
                    public_id: public_id_str,
                    model: model_name,
                    created_at,
                    env_id,
                    conversation_id: echo_conversation,
                    previous_response_id: previous_id,
                    previous_echo: echo_previous,
                    input_items: stored_input,
                    metadata: stored_metadata,
                    store: store_flag,
                    instructions,
                    max_output_tokens: max_out,
                    temperature,
                    top_p,
                    tools: tools_for_echo,
                },
            )
            .await;
        });
        let stream = ReceiverStream::new(rx).map(|ev| Ok::<_, std::convert::Infallible>(ev));
        let guarded = crate::handlers::stream::AbortOnDrop::new(stream, abort_arc);
        let sse = Sse::new(guarded).keep_alive(axum::response::sse::KeepAlive::default());
        return Ok(sse.into_response());
    }

    let outcome = drain_chat_generation(handle).await?;
    let output = output_items(&outcome);
    let usage = ResponsesUsage::from_usage(outcome.usage);
    let status = if outcome.finish_reason == "length" {
        "incomplete"
    } else {
        "completed"
    };

    // Persist (by default) and append to the conversation when one was
    // named; a storage failure is a 500, never a silently dropped turn.
    let object = if req.store() {
        let row = store::insert_response(
            &state.pool,
            store::NewResponse {
                env_id,
                conversation_id,
                previous_response_id: previous_id,
                model: &model_name,
                status,
                instructions: req.instructions.as_deref(),
                input_items: &input_items,
                output: &output,
                usage: Some(serde_json::to_value(usage).unwrap_or_default()),
                metadata: &metadata,
                store: true,
            },
        )
        .await
        .map_err(internal)?;
        if let Some(conv) = conversation_id {
            store::append_turn_to_conversation(
                &state.pool,
                env_id,
                conv,
                &input_items,
                &output,
            )
            .await
            .map_err(internal)?;
        }
        response_object(&row)
    } else {
        ResponseObject {
            id: public_id_str,
            object: "response",
            created_at,
            status: status.to_string(),
            incomplete_details: if status == "incomplete" {
                Some(serde_json::json!({ "reason": "max_output_tokens" }))
            } else {
                None
            },
            model: model_name,
            output_text: aggregate_output_text(&output),
            output,
            usage: Some(usage),
            instructions: req.instructions.clone(),
            max_output_tokens: req.max_output_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            tool_choice: req.tool_choice.clone().unwrap_or(serde_json::json!("auto")),
            tools: tools_echo,
            parallel_tool_calls: req.parallel_tool_calls.unwrap_or(true),
            previous_response_id: req.previous_response_id.clone(),
            conversation: conversation_id
                .map(|id| serde_json::json!({ "id": public_id(CONVERSATION_ID_PREFIX, id) })),
            store: false,
            metadata: req.metadata.clone().unwrap_or_default(),
            completed_at: Some(chrono::Utc::now().timestamp()),
            error: None,
        }
    };
    Ok(Json(object).into_response())
}

/// Everything the stream task needs (the seed is captured before the
/// handle moves).
struct StreamSeed {
    public_id: String,
    model: String,
    created_at: i64,
    env_id: Uuid,
    conversation_id: Option<Uuid>,
    previous_response_id: Option<Uuid>,
    previous_echo: Option<String>,
    input_items: Vec<serde_json::Value>,
    metadata: serde_json::Value,
    store: bool,
    instructions: Option<String>,
    max_output_tokens: Option<u32>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    tools: Vec<serde_json::Value>,
}

/// Project the seed onto the in-progress response object.
fn seed_object(seed: &StreamSeed, status: &str, output: Vec<serde_json::Value>) -> ResponseObject {
    ResponseObject {
        id: seed.public_id.clone(),
        object: "response",
        created_at: seed.created_at,
        status: status.to_string(),
        incomplete_details: if status == "incomplete" {
            Some(serde_json::json!({ "reason": "max_output_tokens" }))
        } else {
            None
        },
        model: seed.model.clone(),
        output_text: aggregate_output_text(&output),
        output,
        usage: None,
        instructions: seed.instructions.clone(),
        max_output_tokens: seed.max_output_tokens,
        temperature: seed.temperature,
        top_p: seed.top_p,
        tool_choice: serde_json::json!("auto"),
        tools: seed.tools.clone(),
        parallel_tool_calls: true,
        previous_response_id: seed.previous_echo.clone(),
        conversation: seed
            .conversation_id
            .map(|id| serde_json::json!({ "id": public_id(CONVERSATION_ID_PREFIX, id) })),
        store: seed.store,
        metadata: serde_json::from_value(seed.metadata.clone()).unwrap_or_default(),
        completed_at: None,
        error: None,
    }
}

/// Emit one lifecycle event (`event:` name + JSON data).
async fn emit(tx: &tokio::sync::mpsc::Sender<Event>, name: &str, payload: serde_json::Value) {
    let _ = tx
        .send(
            Event::default()
                .event(name)
                .data(serde_json::to_string(&payload).unwrap_or_default()),
        )
        .await;
}

/// Drive the SSE lifecycle: created -> output_item.added ->
/// content_part.added -> output_text.delta* -> output_text.done ->
/// content_part.done -> output_item.done -> completed.
async fn run_stream(
    state: AppState,
    mut handle: crate::engine::GenHandle,
    tx: tokio::sync::mpsc::Sender<Event>,
    seed: StreamSeed,
) {
    let mut seq = 0u64;
    let mut next_seq = || {
        let n = seq;
        seq += 1;
        n
    };
    emit(
        &tx,
        "response.created",
        serde_json::json!({
            "type": "response.created",
            "response": seed_object(&seed, "in_progress", vec![]),
            "sequence_number": next_seq(),
        }),
    )
    .await;
    emit(
        &tx,
        "response.in_progress",
        serde_json::json!({
            "type": "response.in_progress",
            "response": seed_object(&seed, "in_progress", vec![]),
            "sequence_number": next_seq(),
        }),
    )
    .await;

    // The output item exists from the first delta: announce it before
    // any text so a client can attach.
    let message_item = output_message_item("");
    let item_id = message_item
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();

    let mut announced = false;
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut usage = crate::wire::Usage {
        prompt_tokens: 0,
        completion_tokens: 0,
    };
    let mut finish_reason = "stop".to_string();
    let mut failure: Option<String> = None;

    while let Some(ev) = handle.events.recv().await {
        match ev {
            GenEvent::Delta(text) => {
                if !announced {
                    announce_message(&tx, &item_id, &mut next_seq).await;
                    announced = true;
                }
                content.push_str(&text);
                emit(
                    &tx,
                    "response.output_text.delta",
                    serde_json::json!({
                        "type": "response.output_text.delta",
                        "item_id": item_id,
                        "output_index": 0,
                        "content_index": 0,
                        "delta": text,
                        "sequence_number": next_seq(),
                    }),
                )
                .await;
            }
            GenEvent::ToolCalls(calls) => {
                tool_calls = calls;
                finish_reason = "tool_calls".into();
            }
            GenEvent::Finish {
                prompt_tokens,
                completion_tokens,
                finish_reason: fr,
            } => {
                usage = crate::wire::Usage {
                    prompt_tokens,
                    completion_tokens,
                };
                if tool_calls.is_empty() {
                    finish_reason = fr;
                }
            }
            GenEvent::Failed(msg) => {
                failure = Some(msg);
                break;
            }
        }
    }

    let outcome = crate::handlers::GenerationOutcome {
        content,
        tool_calls,
        usage,
        finish_reason,
    };

    if let Some(msg) = failure {
        emit(
            &tx,
            "response.failed",
            serde_json::json!({
                "type": "response.failed",
                "response": {
                    "id": seed.public_id,
                    "object": "response",
                    "status": "failed",
                    "error": { "code": "server_error", "message": msg },
                },
                "sequence_number": next_seq(),
            }),
        )
        .await;
        return;
    }

    let output = output_items(&outcome);

    // Close out the text item when one was opened.
    if announced {
        emit(
            &tx,
            "response.output_text.done",
            serde_json::json!({
                "type": "response.output_text.done",
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "text": outcome.content,
                "sequence_number": next_seq(),
            }),
        )
        .await;
        let part = serde_json::json!({
            "type": "output_text", "text": outcome.content, "annotations": []
        });
        emit(
            &tx,
            "response.content_part.done",
            serde_json::json!({
                "type": "response.content_part.done",
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "part": part,
                "sequence_number": next_seq(),
            }),
        )
        .await;
        if let Some(item) = output.first() {
            emit(
                &tx,
                "response.output_item.done",
                serde_json::json!({
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": item,
                    "sequence_number": next_seq(),
                }),
            )
            .await;
        }
    } else {
        // Tool-call turns (or an empty answer) publish their items whole.
        for (index, item) in output.iter().enumerate() {
            emit(
                &tx,
                "response.output_item.added",
                serde_json::json!({
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": item,
                    "sequence_number": next_seq(),
                }),
            )
            .await;
            emit(
                &tx,
                "response.output_item.done",
                serde_json::json!({
                    "type": "response.output_item.done",
                    "output_index": index,
                    "item": item,
                    "sequence_number": next_seq(),
                }),
            )
            .await;
        }
    }

    let status = if outcome.finish_reason == "length" {
        "incomplete"
    } else {
        "completed"
    };
    let usage_wire = ResponsesUsage::from_usage(outcome.usage);
    let mut object = seed_object(&seed, status, output.clone());
    object.usage = Some(usage_wire);
    object.completed_at = Some(chrono::Utc::now().timestamp());

    // Persist after the stream completes: the caller has already seen
    // the answer, so a storage failure is logged rather than surfaced.
    if seed.store {
        let persisted = store::insert_response(
            &state.pool,
            store::NewResponse {
                env_id: seed.env_id,
                conversation_id: seed.conversation_id,
                previous_response_id: seed.previous_response_id,
                model: &seed.model,
                status,
                instructions: seed.instructions.as_deref(),
                input_items: &seed.input_items,
                output: &output,
                usage: Some(serde_json::to_value(usage_wire).unwrap_or_default()),
                metadata: &seed.metadata,
                store: true,
            },
        )
        .await;
        match persisted {
            Ok(row) => {
                object.id = public_id(RESPONSE_ID_PREFIX, row.id);
                if let Some(conv) = seed.conversation_id {
                    if let Err(e) = store::append_turn_to_conversation(
                        &state.pool,
                        seed.env_id,
                        conv,
                        &seed.input_items,
                        &output,
                    )
                    .await
                    {
                        tracing::warn!(error = %e, "infer: conversation append after stream failed");
                    }
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, "infer: response persist after stream failed");
            }
        }
    }

    emit(
        &tx,
        "response.completed",
        serde_json::json!({
            "type": "response.completed",
            "response": object,
            "sequence_number": next_seq(),
        }),
    )
    .await;
}

/// Announce the assistant message item before the first delta.
async fn announce_message<F: FnMut() -> u64>(
    tx: &tokio::sync::mpsc::Sender<Event>,
    item_id: &str,
    next_seq: &mut F,
) {
    emit(
        tx,
        "response.output_item.added",
        serde_json::json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "id": item_id,
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
            "sequence_number": next_seq(),
        }),
    )
    .await;
    emit(
        tx,
        "response.content_part.added",
        serde_json::json!({
            "type": "response.content_part.added",
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
            "part": { "type": "output_text", "text": "", "annotations": [] },
            "sequence_number": next_seq(),
        }),
    )
    .await;
}

// ── Retrieve / delete ─────────────────────────────────────────────────────

/// `GET /v1/responses/{id}` - retrieve a stored response.
#[utoipa::path(
    get,
    operation_id = "infer.get_response",
    path = "/v1/responses/{id}",
    params(
        ("id" = String, Path, description = "The resp_... id"),
        ("target_env_id" = String, Query, description = "Target env (RLS context)"),
    ),
    responses(
        (status = 200, description = "The response object"),
        (status = 400, description = "Malformed id"),
        (status = 404, description = "Not found in this environment"),
    ),
    tag = "infer",
)]
pub async fn get_response(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(q): Query<ResponseGetQuery>,
) -> Result<Json<ResponseObject>, (StatusCode, String)> {
    let a = authorize(&state, &headers, "sentin8:infer:responses:read").await?;
    let env_id = resolve_env(&a, q.target_env_id.as_deref())?;
    let uuid = parse_public_id(RESPONSE_ID_PREFIX, &id)
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "response id is malformed".to_string()))?;
    let row = store::get_response(&state.pool, env_id, uuid)
        .await
        .map_err(internal)?
        .ok_or_else(|| (StatusCode::NOT_FOUND, NOT_FOUND_RESPONSE.to_string()))?;
    Ok(Json(response_object(&row)))
}

/// `DELETE /v1/responses/{id}` - delete a stored response.
#[utoipa::path(
    delete,
    operation_id = "infer.delete_response",
    path = "/v1/responses/{id}",
    params(
        ("id" = String, Path, description = "The resp_... id"),
        ("target_env_id" = String, Query, description = "Target env (RLS context)"),
    ),
    responses(
        (status = 200, description = "Deletion confirmation"),
        (status = 404, description = "Not found in this environment"),
    ),
    tag = "infer",
)]
pub async fn delete_response(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(q): Query<ResponseGetQuery>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let a = authorize(&state, &headers, "sentin8:infer:responses:write").await?;
    let env_id = resolve_env(&a, q.target_env_id.as_deref())?;
    let uuid = parse_public_id(RESPONSE_ID_PREFIX, &id)
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "response id is malformed".to_string()))?;
    let deleted = store::delete_response(&state.pool, env_id, uuid)
        .await
        .map_err(internal)?;
    if !deleted {
        return Err((StatusCode::NOT_FOUND, NOT_FOUND_RESPONSE.to_string()));
    }
    Ok(Json(serde_json::json!({
        "id": id,
        "object": "response.deleted",
        "deleted": true,
    })))
}

// ── Conversations ─────────────────────────────────────────────────────────

/// `POST /v1/conversations` - create a conversation.
#[utoipa::path(
    post,
    operation_id = "infer.create_conversation",
    path = "/v1/conversations",
    request_body = CreateConversationRequest,
    responses(
        (status = 200, description = "The conversation object"),
        (status = 400, description = "Malformed request"),
        (status = 422, description = "Unsupported item"),
    ),
    tag = "infer",
)]
pub async fn create_conversation(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<CreateConversationRequest>,
) -> Result<Json<ConversationObject>, (StatusCode, String)> {
    let a = authorize(&state, &headers, "sentin8:infer:conversation:write").await?;
    let env_id = a.env_id();
    let metadata = req.metadata.clone().unwrap_or_default();
    validate_metadata(&metadata).map_err(err)?;
    let items = req.items.clone().unwrap_or_default();
    validate_items(&items).map_err(err)?;
    let md = serde_json::to_value(&metadata).unwrap_or_default();
    let row = store::create_conversation(&state.pool, env_id, &md, &items)
        .await
        .map_err(internal)?;
    Ok(Json(ConversationObject {
        id: public_id(CONVERSATION_ID_PREFIX, row.id),
        object: "conversation",
        created_at: row.created_at,
        metadata,
    }))
}

/// `GET /v1/conversations/{id}` - retrieve a conversation.
#[utoipa::path(
    get,
    operation_id = "infer.get_conversation",
    path = "/v1/conversations/{id}",
    params(("id" = String, Path, description = "The conv_... id")),
    responses(
        (status = 200, description = "The conversation object"),
        (status = 404, description = "Not found in this environment"),
    ),
    tag = "infer",
)]
pub async fn get_conversation(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<ConversationObject>, (StatusCode, String)> {
    let a = authorize(&state, &headers, "sentin8:infer:conversation:read").await?;
    let uuid = parse_public_id(CONVERSATION_ID_PREFIX, &id)
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "conversation id is malformed".to_string()))?;
    let row = store::get_conversation(&state.pool, a.env_id(), uuid)
        .await
        .map_err(internal)?
        .ok_or_else(|| (StatusCode::NOT_FOUND, NOT_FOUND_CONVERSATION.to_string()))?;
    Ok(Json(ConversationObject {
        id: public_id(CONVERSATION_ID_PREFIX, row.id),
        object: "conversation",
        created_at: row.created_at,
        metadata: serde_json::from_value(row.metadata).unwrap_or_default(),
    }))
}

/// `POST /v1/conversations/{id}` - replace the metadata.
#[utoipa::path(
    post,
    operation_id = "infer.update_conversation",
    path = "/v1/conversations/{id}",
    params(("id" = String, Path, description = "The conv_... id")),
    request_body = UpdateConversationRequest,
    responses(
        (status = 200, description = "The updated conversation object"),
        (status = 404, description = "Not found in this environment"),
    ),
    tag = "infer",
)]
pub async fn update_conversation(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<UpdateConversationRequest>,
) -> Result<Json<ConversationObject>, (StatusCode, String)> {
    let a = authorize(&state, &headers, "sentin8:infer:conversation:write").await?;
    let uuid = parse_public_id(CONVERSATION_ID_PREFIX, &id)
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "conversation id is malformed".to_string()))?;
    let metadata = req.metadata.clone().unwrap_or_default();
    validate_metadata(&metadata).map_err(err)?;
    let md = serde_json::to_value(&metadata).unwrap_or_default();
    let row = store::update_conversation(&state.pool, a.env_id(), uuid, &md)
        .await
        .map_err(internal)?
        .ok_or_else(|| (StatusCode::NOT_FOUND, NOT_FOUND_CONVERSATION.to_string()))?;
    Ok(Json(ConversationObject {
        id: public_id(CONVERSATION_ID_PREFIX, row.id),
        object: "conversation",
        created_at: row.created_at,
        metadata,
    }))
}

/// `DELETE /v1/conversations/{id}` - delete a conversation and its items.
#[utoipa::path(
    delete,
    operation_id = "infer.delete_conversation",
    path = "/v1/conversations/{id}",
    params(("id" = String, Path, description = "The conv_... id")),
    responses(
        (status = 200, description = "Deletion confirmation"),
        (status = 404, description = "Not found in this environment"),
    ),
    tag = "infer",
)]
pub async fn delete_conversation(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let a = authorize(&state, &headers, "sentin8:infer:conversation:write").await?;
    let uuid = parse_public_id(CONVERSATION_ID_PREFIX, &id)
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "conversation id is malformed".to_string()))?;
    let deleted = store::delete_conversation(&state.pool, a.env_id(), uuid)
        .await
        .map_err(internal)?;
    if !deleted {
        return Err((StatusCode::NOT_FOUND, NOT_FOUND_CONVERSATION.to_string()));
    }
    Ok(Json(serde_json::json!({
        "id": id,
        "object": "conversation.deleted",
        "deleted": true,
    })))
}

/// `GET /v1/conversations/{id}/items` - list the conversation's items.
#[utoipa::path(
    get,
    operation_id = "infer.list_conversation_items",
    path = "/v1/conversations/{id}/items",
    params(
        ("id" = String, Path, description = "The conv_... id"),
        ("limit" = Option<usize>, Query, description = "Page size (max 100)"),
        ("order" = Option<String>, Query, description = "asc|desc"),
    ),
    responses(
        (status = 200, description = "The item page"),
        (status = 404, description = "Not found in this environment"),
    ),
    tag = "infer",
)]
pub async fn list_conversation_items(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(q): Query<ItemListQuery>,
) -> Result<Json<ItemListResponse>, (StatusCode, String)> {
    let a = authorize(&state, &headers, "sentin8:infer:conversation:read").await?;
    let env_id = resolve_env(&a, q.target_env_id.as_deref())?;
    let uuid = parse_public_id(CONVERSATION_ID_PREFIX, &id)
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "conversation id is malformed".to_string()))?;
    if store::get_conversation(&state.pool, env_id, uuid)
        .await
        .map_err(internal)?
        .is_none()
    {
        return Err((StatusCode::NOT_FOUND, NOT_FOUND_CONVERSATION.to_string()));
    }
    let limit = q.limit.unwrap_or(20).clamp(1, 100);
    let ascending = q.order.as_deref() != Some("desc");
    let mut data = store::list_items(&state.pool, env_id, uuid, limit + 1, ascending)
        .await
        .map_err(internal)?;
    let has_more = data.len() > limit;
    data.truncate(limit);
    let first_id = data
        .first()
        .and_then(|i| i.get("id"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let last_id = data
        .last()
        .and_then(|i| i.get("id"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    Ok(Json(ItemListResponse {
        object: "list",
        data,
        first_id,
        last_id,
        has_more,
    }))
}

/// `POST /v1/conversations/{id}/items` - append items.
#[utoipa::path(
    post,
    operation_id = "infer.create_conversation_items",
    path = "/v1/conversations/{id}/items",
    params(("id" = String, Path, description = "The conv_... id")),
    request_body = CreateItemsRequest,
    responses(
        (status = 200, description = "The appended items"),
        (status = 404, description = "Not found in this environment"),
        (status = 422, description = "Unsupported item"),
    ),
    tag = "infer",
)]
pub async fn create_conversation_items(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<CreateItemsRequest>,
) -> Result<Json<ItemListResponse>, (StatusCode, String)> {
    let a = authorize(&state, &headers, "sentin8:infer:conversation:write").await?;
    let env_id = a.env_id();
    let uuid = parse_public_id(CONVERSATION_ID_PREFIX, &id)
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "conversation id is malformed".to_string()))?;
    validate_items(&req.items).map_err(err)?;
    if store::get_conversation(&state.pool, env_id, uuid)
        .await
        .map_err(internal)?
        .is_none()
    {
        return Err((StatusCode::NOT_FOUND, NOT_FOUND_CONVERSATION.to_string()));
    }
    let rows = store::append_items(&state.pool, env_id, uuid, &req.items)
        .await
        .map_err(internal)?;
    let data: Vec<serde_json::Value> = rows.into_iter().map(|r| r.item).collect();
    let first_id = data
        .first()
        .and_then(|i| i.get("id"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let last_id = data
        .last()
        .and_then(|i| i.get("id"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    Ok(Json(ItemListResponse {
        object: "list",
        data,
        first_id,
        last_id,
        has_more: false,
    }))
}

/// `GET /v1/conversations/{id}/items/{item_id}` - retrieve one item.
#[utoipa::path(
    get,
    operation_id = "infer.get_conversation_item",
    path = "/v1/conversations/{id}/items/{item_id}",
    params(
        ("id" = String, Path, description = "The conv_... id"),
        ("item_id" = String, Path, description = "The item id"),
    ),
    responses(
        (status = 200, description = "The item"),
        (status = 404, description = "Not found in this environment"),
    ),
    tag = "infer",
)]
pub async fn get_conversation_item(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((id, item_id)): Path<(String, String)>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let a = authorize(&state, &headers, "sentin8:infer:conversation:read").await?;
    let uuid = parse_public_id(CONVERSATION_ID_PREFIX, &id)
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "conversation id is malformed".to_string()))?;
    let item = store::get_item(&state.pool, a.env_id(), uuid, &item_id)
        .await
        .map_err(internal)?
        .ok_or_else(|| (StatusCode::NOT_FOUND, "item not found".to_string()))?;
    Ok(Json(item))
}

/// `DELETE /v1/conversations/{id}/items/{item_id}` - delete one item.
#[utoipa::path(
    delete,
    operation_id = "infer.delete_conversation_item",
    path = "/v1/conversations/{id}/items/{item_id}",
    params(
        ("id" = String, Path, description = "The conv_... id"),
        ("item_id" = String, Path, description = "The item id"),
    ),
    responses(
        (status = 200, description = "Deletion confirmation"),
        (status = 404, description = "Not found in this environment"),
    ),
    tag = "infer",
)]
pub async fn delete_conversation_item(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((id, item_id)): Path<(String, String)>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let a = authorize(&state, &headers, "sentin8:infer:conversation:write").await?;
    let uuid = parse_public_id(CONVERSATION_ID_PREFIX, &id)
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "conversation id is malformed".to_string()))?;
    let deleted = store::delete_item(&state.pool, a.env_id(), uuid, &item_id)
        .await
        .map_err(internal)?;
    if !deleted {
        return Err((StatusCode::NOT_FOUND, "item not found".to_string()));
    }
    Ok(Json(serde_json::json!({
        "id": item_id,
        "object": "conversation.item.deleted",
        "deleted": true,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_ids_round_trip_through_the_handlers() {
        let id = Uuid::new_v4();
        assert_eq!(
            parse_public_id(CONVERSATION_ID_PREFIX, &public_id(CONVERSATION_ID_PREFIX, id)),
            Some(id)
        );
    }

    #[test]
    fn chain_depth_cap_is_bounded() {
        // The constant is what bounds a corrupted chain; guard against a
        // careless increase.
        assert!(crate::responses_wire::MAX_CHAIN_DEPTH <= 32);
    }
}
