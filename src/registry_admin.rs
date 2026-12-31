// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! The registry admin (infer DESIGN.md §3, §5): the enrollment and
//! activation swap surface. A swap DRAINS in-flight generations before
//! the pointer swap; a failed load keeps the current model serving and
//! surfaces the error (never a half-loaded engine).

use anyhow::{anyhow, Result};
use axum::http::StatusCode;
use sqlx::Row;
use uuid::Uuid;

use crate::handlers::AppState;
use crate::loader;
use crate::wire::ModelSpec;

/// Row-mapping: sqlx row -> ModelSpec.
fn row_to_spec(row: &sqlx::postgres::PgRow) -> ModelSpec {
    ModelSpec {
        id: row.get("id"),
        name: row.get("name"),
        family: row.get("family"),
        quantization: row.get("quantization"),
        context_length: row.get::<i32, _>("context_length") as usize,
        embedding_dims: row
            .get::<Option<i32>, _>("embedding_dims")
            .map(|d| d as usize),
        storage_ref: row.get("storage_ref"),
        tokenizer_ref: row.get("tokenizer_ref"),
        config_ref: row.get("config_ref"),
        sha256: row.get("sha256"),
        status: row.get("status"),
    }
}

/// Load the whole registry from `infer.models` (boot + event refresh).
/// The service's own role reads its own schema (the platform context is
/// stamped on the connection by the shell's boot pool); rows are
/// platform-scoped.
pub async fn load_all(pool: &sqlx::PgPool) -> Result<Vec<ModelSpec>> {
    let rows = sqlx::query(
        "SELECT id, name, family, quantization, context_length, embedding_dims, \
                storage_ref, tokenizer_ref, config_ref, sha256, status \
           FROM infer.models",
    )
    .fetch_all(pool)
    .await
    .map_err(|e| anyhow!("registry load failed: {e}"))?;
    Ok(rows.iter().map(row_to_spec).collect())
}

/// One spec by name.
pub async fn by_name(pool: &sqlx::PgPool, name: &str) -> Result<Option<ModelSpec>> {
    let row = sqlx::query(
        "SELECT id, name, family, quantization, context_length, embedding_dims, \
                storage_ref, tokenizer_ref, config_ref, sha256, status \
           FROM infer.models WHERE name = $1",
    )
    .bind(name)
    .fetch_optional(pool)
    .await
    .map_err(|e| anyhow!("registry lookup failed: {e}"))?;
    Ok(row.as_ref().map(row_to_spec))
}

/// The boot loader: fetch artifacts from Storage, verify digests, load
/// the active pair, and build the engines. A missing active row is a
/// soft boot (the service serves /v1/health and admin; inference 422s).
pub async fn boot_load(
    state: &AppState,
) -> Result<(
    Option<crate::engine::ChatEngine>,
    Option<crate::engine::EmbedEngine>,
)> {
    let specs = load_all(&state.pool).await?;
    let chat_spec = specs.iter().find(|s| s.status == "active_chat").cloned();
    let embed_spec = specs
        .iter()
        .find(|s| s.status == "active_embedding")
        .cloned();
    let chat = match chat_spec {
        Some(spec) => match load_chat_model(state, &spec).await {
            Ok(m) => Some(crate::engine::ChatEngine::new(
                m,
                state.candle_device.clone(),
                state.config.max_chat_slots,
            )),
            Err(e) => {
                // A failed load at boot FAILS the boot for the ACTIVE
                // model (DESIGN.md §6: no active chat model means the
                // service must not serve) - unless none was expected.
                return Err(anyhow!("active chat model load failed: {e}"));
            }
        },
        None => None,
    };
    let embed = match embed_spec {
        Some(spec) => match load_embed_model(state, &spec).await {
            Ok(m) => Some(crate::engine::EmbedEngine::new(
                m,
                state.config.max_embed_slots,
            )),
            Err(e) => {
                return Err(anyhow!("active embedding model load failed: {e}"));
            }
        },
        None => None,
    };
    Ok((chat, embed))
}

/// Fetch + digest-verify + load one chat model from Storage.
async fn load_chat_model(state: &AppState, spec: &ModelSpec) -> Result<loader::LoadedChatModel> {
    let (weights, tokenizer, config) = fetch_artifacts(state, spec).await?;
    // The loader allocates device tensors on THIS async worker thread; bind
    // the CUDA context first (DESIGN.md §8 invariant 11).
    crate::device::bind_thread(&state.candle_device);
    loader::load_chat(
        spec,
        loader::verify_artifact(weights.as_slice(), &spec.sha256)?,
        &tokenizer,
        config.as_deref(),
        &state.candle_device,
    )
}

/// Fetch + digest-verify + load one embedding model from Storage.
async fn load_embed_model(state: &AppState, spec: &ModelSpec) -> Result<loader::LoadedEmbedModel> {
    let (weights, tokenizer, config) = fetch_artifacts(state, spec).await?;
    let config = config.ok_or_else(|| anyhow!("embedding model requires a config artifact"))?;
    // The loader allocates device tensors on THIS async worker thread; bind
    // the CUDA context first (DESIGN.md §8 invariant 11).
    crate::device::bind_thread(&state.candle_device);
    loader::load_embed(
        spec,
        loader::verify_artifact(weights.as_slice(), &spec.sha256)?,
        &tokenizer,
        &config,
        &state.candle_device,
    )
}

/// Fetch the weights, tokenizer, and config artifacts from Storage.
async fn fetch_artifacts(
    state: &AppState,
    spec: &ModelSpec,
) -> Result<(Vec<u8>, Vec<u8>, Option<Vec<u8>>)> {
    let env = platform_env(&state.pool).await?;
    let storage = &state.storage;
    let weights = storage
        .get(&env.to_string(), &env.to_string(), &spec.storage_ref)
        .await
        .map_err(|e| anyhow!("weights artifact fetch failed: {e}"))?;
    let tokenizer = storage
        .get(&env.to_string(), &env.to_string(), &spec.tokenizer_ref)
        .await
        .map_err(|e| anyhow!("tokenizer artifact fetch failed: {e}"))?;
    let config = match &spec.config_ref {
        Some(r) => Some(
            storage
                .get(&env.to_string(), &env.to_string(), r)
                .await
                .map_err(|e| anyhow!("config artifact fetch failed: {e}"))?,
        ),
        None => None,
    };
    Ok((weights, tokenizer, config))
}

/// The platform env id: the well-known `sys/ops` constant from the SDK
/// config crate (no `sys` cross-schema grant is needed - the platform env
/// id is a fixed identity, not a lookup). The registry is platform-scoped,
/// so outbox emissions and artifact fetches stamp this env.
pub async fn platform_env(_pool: &sqlx::PgPool) -> Result<Uuid> {
    Ok(sentin8::config::SYSTEM_ENV_ID)
}

/// Begin a transaction with the platform tenant context set on the same
/// connection (infer DESIGN.md §3: the registry is the platform tier; the
/// context is transaction-local, so the context-set and the writes share
/// one transaction).
async fn platform_tx(
    pool: &sqlx::PgPool,
) -> Result<sqlx::Transaction<'static, sqlx::Postgres>, (StatusCode, String)> {
    let mut tx = pool
        .begin()
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    sqlx::query("SELECT sentin8_set_tenant_context($1, '', 'm2m', 'sys:admin')")
        .bind(sentin8::config::SYSTEM_ENV_ID)
        .execute(&mut *tx)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(tx)
}

/// Write one audit journal row on the mutation transaction through the SDK
/// contract (`sentin8::audit::journal_insert`, infer DESIGN.md §5).
async fn write_audit(
    tx: &mut sqlx::Transaction<'static, sqlx::Postgres>,
    actor_id: &str,
    actor_type: &str,
    correlation_id: Option<&str>,
    action: sentin8::audit::AuditAction,
    resource_type: &str,
    resource_id: &str,
    message: &str,
    details: serde_json::Value,
) -> Result<(), (StatusCode, String)> {
    let correlation_id = correlation_id
        .filter(|v| !v.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    let event = sentin8::audit::AuditEvent::builder()
        .service("sentin8:infer")
        .action(action)
        .resource(resource_type, resource_id)
        .actor(actor_id.to_string(), actor_type.to_string())
        .tenant(Uuid::nil(), sentin8::config::SYSTEM_ENV_ID)
        .correlation_id(correlation_id)
        .message(message)
        .details(details)
        .build();
    sentin8::audit::journal_insert(&mut **tx, &event)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("audit journal: {e}")))
}

/// The caller's audit identity: the acting user id when the token carries
/// one, else the subject, plus the token type.
fn caller_actor(caller: &crate::auth::AuthContext) -> (String, String) {
    let id = caller
        .claims
        .acting_user_uuid()
        .map(|u| u.to_string())
        .unwrap_or_else(|| caller.holding_subject());
    (id, caller.claims.token_tp.clone())
}

/// The correlation id header value, when present.
fn correlation_id(headers: &axum::http::HeaderMap) -> Option<String> {
    headers
        .get(sentin8::middleware::context::HEADER_CORRELATION_ID)
        .and_then(|v| v.to_str().ok())
        .filter(|v| !v.is_empty())
        .map(str::to_string)
}

/// Emit one model event on the mutation transaction (`sentin8:infer:model:updated`
/// or `sentin8:infer:model:deleted`); rolls the mutation back if the
/// outbox write fails (infer DESIGN.md §4).
async fn emit_model_event(
    tx: &mut sqlx::Transaction<'static, sqlx::Postgres>,
    state: &AppState,
    event_type: &str,
    payload: &serde_json::Value,
) -> Result<(), (StatusCode, String)> {
    sentin8::bus::outbox::insert_outbox_row(
        &mut **tx,
        sentin8::config::SYSTEM_ENV_ID,
        &state.config.stream_family,
        event_type,
        payload,
    )
    .await
    .map(|_| ())
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("event emit failed: {e}"),
        )
    })
}

/// Check the referenced weights/tokenizer/config artifacts exist in the
/// platform env's Storage namespace (infer DESIGN.md §4 - a registry row
/// never references a missing artifact).
async fn verify_artifacts_present(
    state: &AppState,
    storage_ref: &str,
    tokenizer_ref: &str,
    config_ref: Option<&str>,
) -> Result<(), (StatusCode, String)> {
    let env = sentin8::config::SYSTEM_ENV_ID.to_string();
    for (field, object) in [
        ("storage_ref", storage_ref),
        ("tokenizer_ref", tokenizer_ref),
    ] {
        match state.storage.head(&env, &env, object).await {
            Ok(Some(_)) => {}
            Ok(None) => {
                return Err((
                    StatusCode::UNPROCESSABLE_ENTITY,
                    format!(
                        "{field} '{object}' does not exist in the platform env's Storage namespace"
                    ),
                ))
            }
            Err(e) => {
                return Err((
                    StatusCode::BAD_GATEWAY,
                    format!("artifact check for {field} failed: {e}"),
                ))
            }
        }
    }
    if let Some(object) = config_ref.map(str::trim).filter(|s| !s.is_empty()) {
        match state.storage.head(&env, &env, object).await {
            Ok(Some(_)) => {}
            Ok(None) => {
                return Err((
                    StatusCode::UNPROCESSABLE_ENTITY,
                    format!(
                        "config_ref '{object}' does not exist in the platform env's Storage namespace"
                    ),
                ))
            }
            Err(e) => {
                return Err((
                    StatusCode::BAD_GATEWAY,
                    format!("artifact check for config_ref failed: {e}"),
                ))
            }
        }
    }
    Ok(())
}

/// Refresh the in-memory registry snapshot from the database.
async fn refresh_registry(state: &AppState) {
    if let Ok(specs) = load_all(&state.pool).await {
        state.registry.replace(specs);
    }
}

/// Enroll a model into the registry (infer DESIGN.md §4): validate the
/// payload, verify the referenced Storage artifacts exist, insert the row
/// with `status = 'available'`, emit `sentin8:infer:model:updated` and the
/// audit row in the same transaction, refresh the snapshot.
pub async fn enroll(
    state: &AppState,
    caller: &crate::auth::AuthContext,
    headers: &axum::http::HeaderMap,
    req: crate::wire::EnrollModelRequest,
) -> Result<ModelSpec, (StatusCode, String)> {
    crate::wire::validate_enroll(&req)
        .map_err(|e| (StatusCode::from_u16(e.status()).unwrap_or(StatusCode::BAD_REQUEST), e.to_string()))?;
    verify_artifacts_present(
        state,
        &req.storage_ref,
        &req.tokenizer_ref,
        req.config_ref.as_deref(),
    )
    .await?;
    let mut tx = platform_tx(&state.pool).await?;
    let existing: Option<Uuid> =
        sqlx::query_scalar("SELECT id FROM infer.models WHERE name = $1")
            .bind(&req.name)
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    if existing.is_some() {
        tx.rollback()
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        return Err((
            StatusCode::CONFLICT,
            format!("model '{}' is already enrolled", req.name),
        ));
    }
    let id: Uuid = sqlx::query_scalar(
        r#"INSERT INTO infer.models
              (name, family, quantization, context_length, embedding_dims,
               storage_ref, tokenizer_ref, config_ref, sha256, status)
           VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,'available')
           RETURNING id"#,
    )
    .bind(&req.name)
    .bind(&req.family)
    .bind(&req.quantization)
    .bind(req.context_length as i32)
    .bind(req.embedding_dims.map(|d| d as i32))
    .bind(&req.storage_ref)
    .bind(&req.tokenizer_ref)
    .bind(req.config_ref.as_deref())
    .bind(&req.sha256)
    .fetch_one(&mut *tx)
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    emit_model_event(
        &mut tx,
        state,
        "sentin8:infer:model:updated",
        &serde_json::json!({
            "model": &req.name,
            "family": &req.family,
            "status": "available",
            "action": "enrolled",
        }),
    )
    .await?;
    let (actor_id, actor_type) = caller_actor(caller);
    write_audit(
        &mut tx,
        &actor_id,
        &actor_type,
        correlation_id(headers).as_deref(),
        sentin8::audit::AuditAction::Create,
        "model",
        &req.name,
        "model enrolled",
        serde_json::json!({
            "name": &req.name,
            "family": &req.family,
            "quantization": &req.quantization,
            "storage_ref": &req.storage_ref,
            "sha256": &req.sha256,
        }),
    )
    .await?;
    tx.commit()
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    refresh_registry(state).await;
    Ok(ModelSpec {
        id,
        name: req.name,
        family: req.family,
        quantization: req.quantization,
        context_length: req.context_length as usize,
        embedding_dims: req.embedding_dims.map(|d| d as usize),
        storage_ref: req.storage_ref,
        tokenizer_ref: req.tokenizer_ref,
        config_ref: req.config_ref,
        sha256: req.sha256,
        status: "available".into(),
    })
}

/// Update a model's metadata (infer DESIGN.md §4). A present field replaces
/// the current value; the artifact references are re-checked when changed.
pub async fn update(
    state: &AppState,
    caller: &crate::auth::AuthContext,
    headers: &axum::http::HeaderMap,
    name: &str,
    req: crate::wire::UpdateModelRequest,
) -> Result<ModelSpec, (StatusCode, String)> {
    let current = by_name(&state.pool, name)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                format!("model '{name}' is not in the registry"),
            )
        })?;
    let quantization = req.quantization.unwrap_or(current.quantization.clone());
    if !crate::wire::MODEL_QUANTIZATIONS.contains(&quantization.as_str()) {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("quantization '{quantization}' is not supported"),
        ));
    }
    let context_length = req
        .context_length
        .map(|c| c as usize)
        .unwrap_or(current.context_length);
    if context_length == 0 {
        return Err((
            StatusCode::BAD_REQUEST,
            "context_length must be greater than zero".into(),
        ));
    }
    let artifact_refs_changed =
        req.storage_ref.is_some() || req.tokenizer_ref.is_some() || req.config_ref.is_some();
    let storage_ref = req.storage_ref.unwrap_or(current.storage_ref.clone());
    let tokenizer_ref = req.tokenizer_ref.unwrap_or(current.tokenizer_ref.clone());
    let config_ref = req.config_ref.or(current.config_ref.clone());
    let sha256 = req.sha256.unwrap_or(current.sha256.clone());
    if !crate::wire::is_sha256_hex(&sha256) {
        return Err((
            StatusCode::BAD_REQUEST,
            "sha256 must be 64 lowercase hex digits".into(),
        ));
    }
    let embedding_dims = req
        .embedding_dims
        .map(|d| d as usize)
        .or(current.embedding_dims);
    if crate::wire::is_chat_family(&current.family) && config_ref.as_deref().unwrap_or("").trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "chat family '{}' requires config_ref (the chat-template artifact)",
                current.family
            ),
        ));
    }
    if current.family == "bert" && embedding_dims.unwrap_or(0) == 0 {
        return Err((
            StatusCode::BAD_REQUEST,
            "embedding family 'bert' requires embedding_dims".into(),
        ));
    }
    if artifact_refs_changed {
        verify_artifacts_present(state, &storage_ref, &tokenizer_ref, config_ref.as_deref()).await?;
    }
    let mut tx = platform_tx(&state.pool).await?;
    sqlx::query(
        r#"UPDATE infer.models
              SET quantization = $2, context_length = $3, embedding_dims = $4,
                  storage_ref = $5, tokenizer_ref = $6, config_ref = $7,
                  sha256 = $8, updated_at = now()
            WHERE name = $1"#,
    )
    .bind(name)
    .bind(&quantization)
    .bind(context_length as i32)
    .bind(embedding_dims.map(|d| d as i32))
    .bind(&storage_ref)
    .bind(&tokenizer_ref)
    .bind(config_ref.as_deref())
    .bind(&sha256)
    .execute(&mut *tx)
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    emit_model_event(
        &mut tx,
        state,
        "sentin8:infer:model:updated",
        &serde_json::json!({
            "model": name,
            "family": current.family,
            "status": current.status,
            "action": "updated",
        }),
    )
    .await?;
    let (actor_id, actor_type) = caller_actor(caller);
    write_audit(
        &mut tx,
        &actor_id,
        &actor_type,
        correlation_id(headers).as_deref(),
        sentin8::audit::AuditAction::Update,
        "model",
        name,
        "model metadata updated",
        serde_json::json!({ "name": name, "sha256": sha256 }),
    )
    .await?;
    tx.commit()
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    refresh_registry(state).await;
    Ok(ModelSpec {
        id: current.id,
        name: current.name,
        family: current.family,
        quantization,
        context_length,
        embedding_dims,
        storage_ref,
        tokenizer_ref,
        config_ref,
        sha256,
        status: current.status,
    })
}

/// Retire (delete) a model (infer DESIGN.md §4). An active seat is refused
/// (409) so a served definition is never deleted underneath callers; a
/// non-active row is deleted outright and the snapshot is refreshed.
pub async fn delete(
    state: &AppState,
    caller: &crate::auth::AuthContext,
    headers: &axum::http::HeaderMap,
    name: &str,
) -> Result<(), (StatusCode, String)> {
    let current = by_name(&state.pool, name)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                format!("model '{name}' is not in the registry"),
            )
        })?;
    if matches!(current.status.as_str(), "active_chat" | "active_embedding") {
        return Err((
            StatusCode::CONFLICT,
            format!(
                "model '{}' holds the {} seat - activate a replacement before retiring it",
                name, current.status
            ),
        ));
    }
    let mut tx = platform_tx(&state.pool).await?;
    sqlx::query("DELETE FROM infer.models WHERE name = $1")
        .bind(name)
        .execute(&mut *tx)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    emit_model_event(
        &mut tx,
        state,
        "sentin8:infer:model:deleted",
        &serde_json::json!({ "model": name, "family": current.family }),
    )
    .await?;
    let (actor_id, actor_type) = caller_actor(caller);
    write_audit(
        &mut tx,
        &actor_id,
        &actor_type,
        correlation_id(headers).as_deref(),
        sentin8::audit::AuditAction::Delete,
        "model",
        name,
        "model retired",
        serde_json::json!({ "name": name, "family": current.family, "status": current.status }),
    )
    .await?;
    tx.commit()
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    refresh_registry(state).await;
    Ok(())
}

/// The activation swap (DESIGN.md §3): transition the DB pair, drain the
/// engine, load the new model, swap the pointer, emit the event. A
/// failed load keeps the CURRENT model serving and surfaces the error.
pub async fn swap(state: AppState, name: String) -> Result<(), (StatusCode, String)> {
    let spec = by_name(&state.pool, &name)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| {
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("model '{name}' is not in the registry"),
            )
        })?;
    // Determine which seat this model takes by family.
    let seat = match spec.family.as_str() {
        "llama" | "qwen2" => "active_chat",
        "bert" => "active_embedding",
        other => {
            return Err((
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("family '{other}' takes no active seat"),
            ))
        }
    };
    // 1. Load the NEW model first (fail here = keep current serving).
    let loaded = match seat {
        "active_chat" => match load_chat_model(&state, &spec).await {
            Ok(m) => crate::loader::SwapPayload::Chat(m),
            Err(e) => return Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string())),
        },
        _ => match load_embed_model(&state, &spec).await {
            Ok(m) => crate::loader::SwapPayload::Embed(m),
            Err(e) => return Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string())),
        },
    };
    // 2. Transition the DB (one platform-context tx: clear the old seat, set
    // the new, emit the event, journal the change).
    let mut tx = platform_tx(&state.pool).await?;
    sqlx::query(
        "UPDATE infer.models SET status = 'available', updated_at = now() WHERE status = $1",
    )
    .bind(seat)
    .execute(&mut *tx)
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    sqlx::query("UPDATE infer.models SET status = $1, updated_at = now() WHERE id = $2")
        .bind(seat)
        .bind(spec.id)
        .execute(&mut *tx)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    emit_model_event(
        &mut tx,
        &state,
        "sentin8:infer:model:updated",
        &serde_json::json!({
            "model": spec.name,
            "family": spec.family,
            "seat": seat,
            "action": "activated",
        }),
    )
    .await?;
    write_audit(
        &mut tx,
        "m2m-sentin8:infer",
        "m2m",
        None,
        sentin8::audit::AuditAction::Update,
        "model",
        &spec.name,
        "model activated",
        serde_json::json!({ "model": spec.name, "family": spec.family, "seat": seat }),
    )
    .await?;
    tx.commit()
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    // 3. Swap the engines (the registry snapshot + engine pointers).
    state.apply_swap(seat, loaded).await;
    Ok(())
}

/// Spawn the swap off the request path (the handler answers once the
/// accept is recorded; the swap completes asynchronously).
pub async fn spawn_swap(state: AppState, name: String) -> Result<(), (StatusCode, String)> {
    // Runs inline for now: the swap is an operator action, not a hot
    // path - an honest synchronous answer beats an async one the caller
    // cannot observe (DESIGN.md §3 read-your-writes).
    swap(state, name).await
}
