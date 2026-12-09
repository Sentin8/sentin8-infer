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

/// The platform env id (cached at boot; the registry is platform-scoped
/// so emissions and artifact fetches stamp this env).
pub async fn platform_env(pool: &sqlx::PgPool) -> Result<Uuid> {
    let id: Option<Uuid> = sqlx::query_scalar(
        "SELECT e.id FROM sys.environments e \
           JOIN sys.organizations o ON o.id = e.org_id \
          WHERE o.slug = 'sys' AND e.slug = 'ops' LIMIT 1",
    )
    .fetch_optional(pool)
    .await
    .map_err(|e| anyhow!("platform env resolve failed: {e}"))?;
    id.ok_or_else(|| anyhow!("platform sys/ops env not found"))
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
        "llama" => "active_chat",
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
    // 2. Transition the DB (one tx: clear the old seat, set the new).
    let mut tx = state
        .pool
        .begin()
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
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
    // Emit the event in the same tx (the outbox pattern).
    let env = platform_env(&state.pool)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let payload = serde_json::json!({
        "model": spec.name,
        "family": spec.family,
        "seat": seat,
    });
    sentin8::bus::outbox::insert_outbox_row(
        &mut *tx,
        env,
        &state.config.stream_family,
        "sentin8:infer:model:updated",
        &payload,
    )
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("event emit failed: {e}"),
        )
    })?;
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
