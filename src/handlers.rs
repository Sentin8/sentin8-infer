// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! HTTP handlers - inference endpoints and the model registry admin
//! (infer DESIGN.md §2, §4). The 8-step authorization pipeline runs on
//! every call: extract bearer/cert -> verify -> resolve tenant -> Shield
//! -> execute. Generation requests carry the caller's env for metrics
//! attribution only - the runtime holds no tenant data.

use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, Sse};

/// Serialize one SSE event (json_data's Result collapses to the event or
/// a fallback comment; a serialize failure never kills the stream).
pub(crate) fn sse_json<T: serde::Serialize>(payload: T) -> Event {
    Event::default()
        .json_data(payload)
        .unwrap_or_else(|_| Event::default().comment("serialization failed"))
}
use axum::response::IntoResponse;
use axum::Json;
use futures_util::stream::StreamExt;
use serde::Deserialize;
use tokio_stream::wrappers::ReceiverStream;
use utoipa::ToSchema;
use uuid::Uuid;

use crate::auth;
use crate::engine::{ChatEngine, EmbedEngine, GenEvent, GenRequest};
use crate::loader::ModelRegistry;
use crate::policy;
use crate::wire::{
    ChatCompletionRequest, ChatCompletionResponse, ChatStreamDelta, Choice, DeltaBody,
    EmbeddingDatum, EmbeddingsRequest, EmbeddingsResponse, ModelRecord, StreamChoice, Usage,
    WireError,
};

/// The shared state.
#[derive(Clone)]
pub struct AppState {
    inner: std::sync::Arc<AppStateInner>,
}

/// The owned state fields.
pub struct AppStateInner {
    /// The config.
    pub config: Arc<crate::config::InferConfig>,
    /// The pool.
    pub pool: sqlx::PgPool,
    /// The boot-loaded workload registry map.
    pub workload_registry: sentin8::auth::workload_registry::WorkloadMap,
    /// Shield engine.
    pub policy: Arc<policy::Engine>,
    /// The model registry snapshot (no DB on the hot path).
    pub registry: Arc<ModelRegistry>,
    /// The chat engine - swappable behind a read lock (an activation
    /// swap replaces the pointer after drain, DESIGN.md §3 invariant 6).
    pub chat: tokio::sync::RwLock<Option<ChatEngine>>,
    /// The embedding engine - swappable the same way.
    pub embed: tokio::sync::RwLock<Option<EmbedEngine>>,
    /// The booted device posture (health reporting).
    pub device: crate::device::DevicePosture,
    /// The candle device (loader use at swap time).
    pub candle_device: candle_core::Device,
    /// The cert-presenting Storage client (artifact fetches).
    pub storage: sentin8_storage_sdk::client::StorageClient,
    /// Shared Shield admin surface.
    pub admin: sentin8::shield::admin::SharedAdminState,
}

impl std::ops::Deref for AppState {
    type Target = AppStateInner;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl AppState {
    /// Construct the shared state.
    pub fn new(inner: AppStateInner) -> Self {
        Self {
            inner: std::sync::Arc::new(inner),
        }
    }
}

impl AppState {
    /// The candle device (loader use).
    pub fn device_device(&self) -> &candle_core::Device {
        &self.candle_device
    }

    /// Apply an activation swap (registry_admin::swap step 3): the DB
    /// already transitioned; this drains (write-lock acquisition waits
    /// for in-flight generations to release their read) and swaps the
    /// engine pointer. Invariant 6: a swap never aborts an in-flight
    /// generation - the write lock waits, the reads finish.
    pub async fn apply_swap(&self, seat: &str, payload: crate::loader::SwapPayload) {
        // The replaced model's tensors drop on this task's thread; bind the
        // context so the drop cannot poison the device (DESIGN.md §8
        // invariant 11).
        crate::device::bind_thread(&self.candle_device);
        match seat {
            "active_chat" => {
                let mut guard = self.chat.write().await;
                *guard = Some(crate::engine::ChatEngine::new(
                    payload.into_chat(),
                    self.candle_device.clone(),
                    self.config.max_chat_slots,
                ));
            }
            "active_embedding" => {
                let mut guard = self.embed.write().await;
                *guard = Some(crate::engine::EmbedEngine::new(
                    payload.into_embed(),
                    self.config.max_embed_slots,
                ));
            }
            _ => {}
        }
        // Refresh the snapshot so the served-name resolution agrees with
        // the DB transition.
        if let Ok(specs) = crate::registry_admin::load_all(&self.pool).await {
            self.registry.replace(specs);
        }
    }
}

/// 400-mapped wire error.
fn err_wire(e: WireError) -> (StatusCode, String) {
    (StatusCode::from_u16(e.status()).unwrap(), e.to_string())
}

/// The typed overload answer: 429 with `Retry-After` (the error channel
/// carries no headers, so admission refusal builds a real response).
pub(crate) fn overload_response(message: String) -> axum::response::Response {
    let mut resp = (StatusCode::TOO_MANY_REQUESTS, message).into_response();
    resp.headers_mut()
        .insert("retry-after", axum::http::HeaderValue::from_static("1"));
    resp
}

/// An admitted generation handed back to a caller-shaped response
/// builder. The chat and Responses surfaces differ only in how they
/// render the result, so admission, budgeting, rendering, and
/// tokenization live here once (DESIGN.md §2 request lifecycle).
pub(crate) struct AdmittedGeneration {
    /// The worker's event stream.
    pub handle: crate::engine::GenHandle,
    /// The served model name (echoed on the wire).
    pub model_name: String,
}

/// Resolve the active chat model, enforce the token budgets, render the
/// artifact's chat template, tokenize, and take a generation slot. A 429
/// here is the honest overload answer (`Retry-After: 1`).
pub(crate) async fn admit_chat_generation(
    state: &AppState,
    req: &ChatCompletionRequest,
) -> Result<AdmittedGeneration, (StatusCode, String)> {
    let spec = state.registry.active_chat().ok_or_else(|| {
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            "no active chat model - an operator must activate one".to_string(),
        )
    })?;
    if !req.model.is_empty() && req.model != spec.name {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            format!(
                "model '{}' is not served (active chat model: '{}')",
                req.model, spec.name
            ),
        ));
    }
    let engine_guard = state.chat.read().await;
    let Some(engine) = engine_guard.as_ref() else {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            "chat engine not loaded (no active chat model)".to_string(),
        ));
    };

    // Token budget checks: hard caps are refused, not clamped.
    let max_tokens = req.max_tokens.unwrap_or(state.config.default_max_tokens);
    if max_tokens > state.config.hard_max_tokens {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "max_tokens {max_tokens} exceeds the hard cap {}",
                state.config.hard_max_tokens
            ),
        ));
    }

    let prompt = crate::pipeline::render_chat(&engine.front().template_source, req)
        .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?;
    let front = engine.front();
    let encoded = front
        .tokenizer
        .encode(prompt.as_str(), false)
        .map_err(|e| {
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("tokenize failed: {e}"),
            )
        })?;
    let input_ids = encoded.get_ids().to_vec();
    if input_ids.len() > state.config.max_input_tokens {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "prompt {} tokens exceeds the input cap {}",
                input_ids.len(),
                state.config.max_input_tokens
            ),
        ));
    }
    if input_ids.len() + max_tokens as usize > spec.context_length {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "prompt + max_tokens exceeds the model context window ({})",
                spec.context_length
            ),
        ));
    }

    let handle = engine
        .generate(GenRequest {
            input_ids,
            eos: front.eos,
            temperature: req.temperature,
            seed: req.seed,
            max_tokens,
            stops: req.stop.clone().unwrap_or_default(),
            tool_parse: !req.tools.is_empty() && req.tool_choice.as_deref() != Some("none"),
        })
        .await
        .map_err(|e| {
            if e.to_string().contains("admission refused") {
                (
                    StatusCode::TOO_MANY_REQUESTS,
                    "all generation slots busy".to_string(),
                )
            } else {
                (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
            }
        })?;
    Ok(AdmittedGeneration {
        handle,
        model_name: spec.name.clone(),
    })
}

/// A drained generation.
pub(crate) struct GenerationOutcome {
    /// The assistant text.
    pub content: String,
    /// The tool calls the model requested (empty when none).
    pub tool_calls: Vec<crate::wire::WireToolCall>,
    /// Exact token accounting.
    pub usage: Usage,
    /// `stop` | `tool_calls` | `length` | `aborted`.
    pub finish_reason: String,
}

/// Drain a generation to completion (the buffered path).
pub(crate) async fn drain_chat_generation(
    mut handle: crate::engine::GenHandle,
) -> Result<GenerationOutcome, (StatusCode, String)> {
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut finish_reason = "stop".to_string();
    let mut usage = Usage {
        prompt_tokens: 0,
        completion_tokens: 0,
    };
    while let Some(ev) = handle.events.recv().await {
        match ev {
            GenEvent::Delta(t) => content.push_str(&t),
            GenEvent::ToolCalls(c) => {
                tool_calls = c;
                finish_reason = "tool_calls".into();
            }
            GenEvent::Finish {
                prompt_tokens,
                completion_tokens,
                finish_reason: fr,
            } => {
                usage = Usage {
                    prompt_tokens,
                    completion_tokens,
                };
                if tool_calls.is_empty() {
                    finish_reason = fr;
                }
            }
            GenEvent::Failed(msg) => {
                return Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("generation failed: {msg}"),
                ))
            }
        }
    }
    Ok(GenerationOutcome {
        content,
        tool_calls,
        usage,
        finish_reason,
    })
}

// ── Health ─────────────────────────────────────────────────────────────────

/// `GET /v1/health` - the honest posture report: device, loaded models,
/// slot state (DESIGN.md §2).
#[utoipa::path(
    get,
    operation_id = "infer.health",
    path = "/v1/health",
    responses((status = 200, description = "Service healthy")),
    tag = "infer",
)]
pub async fn health(State(state): State<AppState>) -> Json<serde_json::Value> {
    let mut payload = serde_json::json!({
        "service": "sentin8:infer",
        "status": "ok",
        "version": sentin8::build_info::id(),
        "build": sentin8::build_info::build_hash(),
        "device": state.device.device,
        "accelerated": state.device.accelerated,
        "build_supports_accel": state.device.build_supports_accel,
        "active_chat": state.registry.active_chat().map(|m| m.name.clone()),
        "active_embedding": state.registry.active_embedding().map(|m| m.name.clone()),
        "chat_slots": state.chat.try_read().ok().and_then(|g| g.as_ref().map(|e| e.slots())),
        "chat_busy": state.chat.try_read().ok().and_then(|g| g.as_ref().map(|e| e.busy())),
        "chat_ready": state.chat.try_read().map(|g| g.is_some()).unwrap_or(false),
        "embed_ready": state.embed.try_read().map(|g| g.is_some()).unwrap_or(false),
    });
    if let Some(n) = sentin8::middleware::traffic_counter::process_active_connections() {
        payload["active_connections"] = serde_json::json!(n);
    }
    Json(payload)
}

// ── Chat completions ──────────────────────────────────────────────────────

/// `POST /v1/chat/completions` - buffered or streamed generation.
///
/// The scope gate is `sentin8:infer:chat:write`; the AI workload's
/// certificate carries it. Admission beyond the bounded slots answers
/// 429 + Retry-After (the honest overload posture).
#[utoipa::path(
    post,
    operation_id = "infer.chat_completions",
    path = "/v1/chat/completions",
    request_body = ChatCompletionRequest,
    responses(
        (status = 200, description = "The completion (buffered) or SSE stream"),
        (status = 400, description = "Malformed request"),
        (status = 401, description = "Unverified caller"),
        (status = 403, description = "Denied by policy"),
        (status = 422, description = "No active chat model"),
        (status = 429, description = "All generation slots busy"),
    ),
    tag = "infer",
)]
pub async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<axum::response::Response, (StatusCode, String)> {
    // Steps 1-2: extract + verify (cert-first).
    let a = auth::verify_cert_or_token(&state.workload_registry, &state.config, &headers).await?;
    req.validate().map_err(err_wire)?;
    // Step 5: Shield over the live-resolved roles.
    policy::require_policy(
        &state.policy,
        &a,
        &headers,
        sentin8::shield::EvalTarget::new("sentin8:infer:chat:write"),
    )
    .await?;

    // Resolve the model (the active chat model; a named model must match
    // the active one - the fleet serves exactly the active pair), enforce
    // the budgets, render the template, tokenize, and take a slot.
    let admitted = match admit_chat_generation(&state, &req).await {
        Ok(a) => a,
        // The honest overload answer (DESIGN.md §5): 429 + Retry-After.
        Err((status, msg)) if status == StatusCode::TOO_MANY_REQUESTS => {
            return Ok(overload_response(msg));
        }
        Err(e) => return Err(e),
    };
    let AdmittedGeneration { handle, model_name } = admitted;
    let abort_arc = handle.abort_arc();

    let id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let include_usage = req
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false);

    if req.stream {
        // SSE: token deltas -> terminal frame with exact usage.
        let (tx, rx) = tokio::sync::mpsc::channel::<Event>(64);
        tokio::spawn(async move {
            let mut handle = handle;
            #[allow(unused_assignments)]
            let mut finish_reason = String::new();
            let mut usage = Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
            };
            while let Some(ev) = handle.events.recv().await {
                match ev {
                    GenEvent::Delta(text) => {
                        let delta = ChatStreamDelta {
                            id: id.clone(),
                            object: "chat.completion.chunk",
                            model: model_name.clone(),
                            choices: vec![StreamChoice {
                                index: 0,
                                delta: DeltaBody {
                                    content: Some(text),
                                    tool_calls: None,
                                },
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        let _ = tx.send(sse_json(delta)).await;
                    }
                    GenEvent::ToolCalls(calls) => {
                        finish_reason = "tool_calls".into();
                        let delta = ChatStreamDelta {
                            id: id.clone(),
                            object: "chat.completion.chunk",
                            model: model_name.clone(),
                            choices: vec![StreamChoice {
                                index: 0,
                                delta: DeltaBody {
                                    content: Some(String::new()),
                                    tool_calls: Some(calls),
                                },
                                finish_reason: Some(finish_reason.clone()),
                            }],
                            usage: None,
                        };
                        let _ = tx.send(sse_json(delta)).await;
                        // Nothing further but the usage frame matters.
                        while let Some(ev) = handle.events.recv().await {
                            if let GenEvent::Finish {
                                prompt_tokens,
                                completion_tokens,
                                ..
                            } = ev
                            {
                                usage = Usage {
                                    prompt_tokens,
                                    completion_tokens,
                                };
                            }
                        }
                        break;
                    }
                    GenEvent::Finish {
                        prompt_tokens,
                        completion_tokens,
                        finish_reason: fr,
                    } => {
                        finish_reason = fr;
                        usage = Usage {
                            prompt_tokens,
                            completion_tokens,
                        };
                        // The final choice-bearing frame.
                        let delta = ChatStreamDelta {
                            id: id.clone(),
                            object: "chat.completion.chunk",
                            model: model_name.clone(),
                            choices: vec![StreamChoice {
                                index: 0,
                                delta: DeltaBody {
                                    content: None,
                                    tool_calls: None,
                                },
                                finish_reason: Some(finish_reason.clone()),
                            }],
                            usage: None,
                        };
                        let _ = tx.send(sse_json(delta)).await;
                        break;
                    }
                    GenEvent::Failed(msg) => {
                        // SSE has no error frame: emit an error event then
                        // DONE; the AI plane reads the abort.
                        let _ = tx
                            .send(
                                Event::default()
                                    .event("error")
                                    .data(serde_json::json!({ "message": msg }).to_string()),
                            )
                            .await;
                        break;
                    }
                }
            }
            if include_usage {
                let terminal = ChatStreamDelta {
                    id: id.clone(),
                    object: "chat.completion.chunk",
                    model: model_name.clone(),
                    choices: vec![],
                    usage: Some(usage),
                };
                let _ = tx.send(sse_json(terminal)).await;
            }
            let _ = tx.send(Event::default().data("[DONE]")).await;
        });
        // Abort the generation when the client disconnects.
        // The abort guard: dropping the stream aborts the worker (the
        // client disconnect abort path, DESIGN.md §6). Sse wants a
        // Result-item stream: every Event is Ok (an in-stream failure is
        // an `error` event, not a transport error).
        let stream = ReceiverStream::new(rx).map(|ev| Ok::<_, std::convert::Infallible>(ev));
        let guarded = stream::AbortOnDrop::new(stream, abort_arc);
        let sse = Sse::new(guarded).keep_alive(axum::response::sse::KeepAlive::default());
        return Ok(sse.into_response());
    }

    // Buffered: drain the events into one response.
    let outcome = drain_chat_generation(handle).await?;
    let content = outcome.content;
    let tool_calls = outcome.tool_calls;
    let finish_reason = outcome.finish_reason;
    let usage = outcome.usage;
    Ok(Json(ChatCompletionResponse {
        id,
        object: "chat.completion",
        model: model_name,
        choices: vec![Choice {
            index: 0,
            message: crate::wire::ChatMessage {
                role: "assistant".into(),
                content,
                tool_calls: if tool_calls.is_empty() {
                    None
                } else {
                    Some(serde_json::to_value(&tool_calls).unwrap_or_default())
                },
                tool_call_id: None,
            },
            finish_reason,
        }],
        usage,
    })
    .into_response())
}

/// A stream wrapper aborting the worker when the client goes away.
pub(crate) mod stream {
    use futures_util::Stream;

    /// Aborts a generation handle when the inner stream ends (client
    /// disconnect).
    pub struct AbortOnDrop<S> {
        inner: S,
        abort: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl<S> AbortOnDrop<S> {
        /// Wrap.
        pub fn new(inner: S, abort: std::sync::Arc<std::sync::atomic::AtomicBool>) -> Self {
            Self { inner, abort }
        }
    }

    impl<S: Stream + Unpin> Stream for AbortOnDrop<S> {
        type Item = S::Item;
        fn poll_next(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Self::Item>> {
            std::pin::Pin::new(&mut self.inner).poll_next(cx)
        }
    }

    impl<S> Drop for AbortOnDrop<S> {
        fn drop(&mut self) {
            self.abort.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

// ── Embeddings ────────────────────────────────────────────────────────────

/// `POST /v1/embeddings` - batch vectors, order-preserving.
#[utoipa::path(
    post,
    operation_id = "infer.embeddings",
    path = "/v1/embeddings",
    request_body = EmbeddingsRequest,
    responses(
        (status = 200, description = "The vectors in input order"),
        (status = 401, description = "Unverified caller"),
        (status = 403, description = "Denied by policy"),
        (status = 422, description = "No active embedding model"),
    ),
    tag = "infer",
)]
pub async fn embeddings(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<EmbeddingsRequest>,
) -> Result<Json<EmbeddingsResponse>, (StatusCode, String)> {
    let a = auth::verify_cert_or_token(&state.workload_registry, &state.config, &headers).await?;
    req.validate().map_err(err_wire)?;
    policy::require_policy(
        &state.policy,
        &a,
        &headers,
        sentin8::shield::EvalTarget::new("sentin8:infer:embeddings:write"),
    )
    .await?;
    let spec = state.registry.active_embedding().ok_or_else(|| {
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            "no active embedding model - an operator must activate one".to_string(),
        )
    })?;
    if !req.model.is_empty() && req.model != spec.name {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            format!(
                "model '{}' is not served (active embedding model: '{}')",
                req.model, spec.name
            ),
        ));
    }
    let engine_guard = state.embed.read().await;
    let Some(engine) = engine_guard.as_ref() else {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            "embedding engine not loaded (no active embedding model)".to_string(),
        ));
    };
    // Tokenize each input (order preserved).
    let tok = engine.tokenizer();
    let mut inputs = Vec::with_capacity(req.input.len());
    for text in &req.input {
        let e = tok.encode(text.as_str(), true).map_err(|e| {
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("tokenize failed: {e}"),
            )
        })?;
        let ids = e.get_ids().to_vec();
        if ids.len() > engine.max_positions() {
            return Err((
                StatusCode::from_u16(400).unwrap(),
                format!(
                    "one input exceeds the model max positions ({})",
                    engine.max_positions()
                ),
            ));
        }
        inputs.push(ids);
    }
    let (vectors, usage) = engine.embed(inputs).await.map_err(|e| {
        if e.to_string().contains("admission refused") {
            (
                StatusCode::TOO_MANY_REQUESTS,
                "all embedding slots busy - retry shortly".to_string(),
            )
        } else {
            (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
        }
    })?;
    Ok(Json(EmbeddingsResponse {
        object: "list",
        data: vectors
            .into_iter()
            .enumerate()
            .map(|(i, embedding)| EmbeddingDatum {
                index: i as u32,
                embedding,
            })
            .collect(),
        model: spec.name.clone(),
        usage,
    }))
}

// ── Models ────────────────────────────────────────────────────────────────

/// `GET /v1/models` - the served list.
#[utoipa::path(
    get,
    operation_id = "infer.list_models",
    path = "/v1/models",
    responses((status = 200, description = "The served model list")),
    tag = "infer",
)]
pub async fn list_models(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Vec<ModelRecord>>, (StatusCode, String)> {
    let a = auth::verify_cert_or_token(&state.workload_registry, &state.config, &headers).await?;
    policy::require_policy(
        &state.policy,
        &a,
        &headers,
        sentin8::shield::EvalTarget::new("sentin8:infer:model:read"),
    )
    .await?;
    Ok(Json(
        state
            .registry
            .list()
            .iter()
            .map(|s| ModelRecord {
                id: s.name.clone(),
                object: "model".into(),
                status: s.status.clone(),
            })
            .collect(),
    ))
}

/// Query params for admin endpoints.
#[derive(Debug, Deserialize, ToSchema)]
pub struct TargetEnvQuery {
    /// Optional target env (the admin cross-env authorization runs in
    /// the handler, mirroring the platform convention).
    pub target_env_id: Option<String>,
}

/// Authorize an operator model-registry mutation (infer DESIGN.md §4):
/// certificate-or-token verification, the Shield `sentin8:infer:model:write`
/// gate, and the platform-admin marker check (`sentin8:sys:admin`) - the
/// registry is platform-scoped, so a tenant operator is denied.
async fn authorize_model_admin(
    state: &AppState,
    headers: &HeaderMap,
) -> Result<auth::AuthContext, (StatusCode, String)> {
    let a = auth::verify_cert_or_token(&state.workload_registry, &state.config, headers).await?;
    policy::require_policy(
        &state.policy,
        &a,
        headers,
        sentin8::shield::EvalTarget::new("sentin8:infer:model:write"),
    )
    .await?;
    if !a.is_platform_admin() {
        return Err((
            StatusCode::FORBIDDEN,
            "model registry administration is platform-admin only".to_string(),
        ));
    }
    Ok(a)
}

/// `POST /v1/admin/models` - enroll a model into the registry (DESIGN.md
/// §4). Platform-admin only; verifies the referenced artifacts exist before
/// the row is written.
#[utoipa::path(
    post,
    operation_id = "infer.enroll_model",
    path = "/v1/admin/models",
    request_body = crate::wire::EnrollModelRequest,
    responses(
        (status = 200, description = "Model enrolled (status=available)"),
        (status = 400, description = "Invalid enrollment payload"),
        (status = 403, description = "Platform-admin required"),
        (status = 409, description = "Model name already enrolled"),
        (status = 422, description = "Referenced artifact missing in Storage"),
    ),
    tag = "infer",
)]
pub async fn enroll_model(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<crate::wire::EnrollModelRequest>,
) -> Result<Json<crate::wire::ModelSpec>, (StatusCode, String)> {
    let a = authorize_model_admin(&state, &headers).await?;
    let spec = crate::registry_admin::enroll(&state, &a, &headers, req).await?;
    Ok(Json(spec))
}

/// `PUT /v1/admin/models/{name}` - update a model's metadata (DESIGN.md
/// §4). Platform-admin only.
#[utoipa::path(
    put,
    operation_id = "infer.update_model",
    path = "/v1/admin/models/{name}",
    request_body = crate::wire::UpdateModelRequest,
    responses(
        (status = 200, description = "Model metadata updated"),
        (status = 400, description = "Invalid update payload"),
        (status = 403, description = "Platform-admin required"),
        (status = 404, description = "Unknown model"),
        (status = 422, description = "Referenced artifact missing in Storage"),
    ),
    tag = "infer",
)]
pub async fn update_model(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(name): Path<String>,
    Json(req): Json<crate::wire::UpdateModelRequest>,
) -> Result<Json<crate::wire::ModelSpec>, (StatusCode, String)> {
    let a = authorize_model_admin(&state, &headers).await?;
    let spec = crate::registry_admin::update(&state, &a, &headers, &name, req).await?;
    Ok(Json(spec))
}

/// `DELETE /v1/admin/models/{name}` - retire a model (DESIGN.md §4). An
/// active seat is refused; platform-admin only.
#[utoipa::path(
    delete,
    operation_id = "infer.delete_model",
    path = "/v1/admin/models/{name}",
    responses(
        (status = 204, description = "Model retired"),
        (status = 403, description = "Platform-admin required"),
        (status = 404, description = "Unknown model"),
        (status = 409, description = "Model holds the active seat"),
    ),
    tag = "infer",
)]
pub async fn delete_model(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(name): Path<String>,
) -> Result<StatusCode, (StatusCode, String)> {
    let a = authorize_model_admin(&state, &headers).await?;
    crate::registry_admin::delete(&state, &a, &headers, &name).await?;
    Ok(StatusCode::NO_CONTENT)
}

/// `POST /v1/admin/models/{name}/delete` - SDUI alias of the DELETE route
/// (the renderer only issues POST for a row action).
#[utoipa::path(
    post,
    operation_id = "infer.delete_model_alias",
    path = "/v1/admin/models/{name}/delete",
    responses(
        (status = 200, description = "Model retired (SDUI redirect envelope)"),
        (status = 403, description = "Platform-admin required"),
        (status = 404, description = "Unknown model"),
        (status = 409, description = "Model holds the active seat"),
    ),
    tag = "infer",
)]
pub async fn delete_model_alias(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(name): Path<String>,
) -> Result<Json<sentin8::sdui::response::AdminUiResponse>, (StatusCode, String)> {
    let a = authorize_model_admin(&state, &headers).await?;
    crate::registry_admin::delete(&state, &a, &headers, &name).await?;
    Ok(Json(sentin8::sdui::response::AdminUiResponse::redirect("models")))
}

/// `POST /v1/admin/models/{name}/activate` - the activation swap
/// (DESIGN.md §3): drains in-flight generations, swaps the pointer;
/// a failed load keeps the current model serving.
#[utoipa::path(
    post,
    operation_id = "infer.activate_model",
    path = "/v1/admin/models/{name}/activate",
    responses(
        (status = 200, description = "Activated (or already active)"),
        (status = 403, description = "Platform-admin required"),
        (status = 422, description = "Unknown model"),
    ),
    tag = "infer",
)]
pub async fn activate_model(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(name): Path<String>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let _a = authorize_model_admin(&state, &headers).await?;
    // The swap drains in-flight generations then loads the new model
    // (DESIGN.md §3); the response confirms the swap.
    let accepted = serde_json::json!({
        "accepted": true,
        "model": name,
    });
    crate::registry_admin::spawn_swap(state.clone(), name).await?;
    Ok(Json(accepted))
}
