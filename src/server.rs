// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! Axum server setup for Infer.

use axum::routing::{get, post};

use crate::handlers::{self, AppState};

/// Build state (infer DESIGN.md §2 boot order): config -> pool (shell
/// owns it) -> registry snapshot -> active models (weights resident) ->
/// device -> serve.
pub async fn build_state(
    core: sentin8::shell::ServiceCore,
) -> anyhow::Result<crate::handlers::AppState> {
    let config = crate::config::InferConfig::from_env();

    // Device selection: boot-time and honest (DESIGN.md §2). The CPU
    // baseline is always present - no host requirement.
    let (candle_device, device) = crate::device::select();

    // Storage client - CERT-PRESENTING (auth DESIGN §4.3f): the
    // `infer-storage` workload certificate (load-or-mint from Acme).
    let ca_cert_path = sentin8::auth::m2m::platform_ca_path();
    let storage = sentin8::auth::m2m::ensure_workload_certificate(
        &config.sentin8_auth_issuer,
        "infer-storage",
        &ca_cert_path,
    )
    .await
    .and_then(|cert| {
        sentin8_storage_sdk::client::StorageClient::with_workload_identity(
            &config.sentin8_storage_url,
            &cert.ca_cert_path,
            &cert.cert_path,
            &cert.key_path,
        )
        .map_err(|e| sentin8::auth::m2m::M2mError::Cert(e.to_string()))
    })
    .map_err(|e| {
        tracing::warn!(error = %e, "infer: Storage cert-presenting client build failed");
        e
    })
    .ok()
    .unwrap_or_else(|| {
        // Fail-soft dev fallback: a plain transport (Storage rejects it
        // loudly) rather than aborting boot - the certificate mint can
        // succeed on the next restart once Acme is up.
        tracing::warn!("infer: Storage client falling back to a plain transport (no identity)");
        sentin8_storage_sdk::client::StorageClient::new_dev_plain(&config.sentin8_storage_url)
    });

    // The engine placeholder - built once the registry is loaded below
    // (the engines need the config for slot counts).
    let state = AppState::new(crate::handlers::AppStateInner {
        config: std::sync::Arc::new(config.clone()),
        pool: core.pool.clone(),
        workload_registry: match sentin8::auth::workload_registry::WorkloadMap::boot_load(
            "sentin8:infer",
        )
        .await
        {
            Ok(map) => map,
            Err(e) => {
                tracing::warn!(error = %e, "infer: workload registry map unavailable at boot - certificate-workload calls fail-closed until next boot");
                sentin8::auth::workload_registry::WorkloadMap::boot_load_empty("sentin8:infer")
            }
        },
        policy: core.admin.policy.clone(),
        registry: std::sync::Arc::new(crate::loader::ModelRegistry::empty()),
        chat: tokio::sync::RwLock::new(None),
        embed: tokio::sync::RwLock::new(None),
        device,
        candle_device,
        storage,
        admin: sentin8::shield::admin::SharedAdminState {
            service: "sentin8:infer".to_string(),
            pool: core.pool.clone(),
            policy: core.admin.policy.clone(),
            auth_client: std::sync::Arc::new(config.auth_client.clone()),
        },
    });

    // Registry snapshot + active-pair load. The registry read runs on the
    // service's own schema; a fresh boot may carry zero rows (the service
    // serves health/admin; inference 422s until an operator activates).
    match crate::registry_admin::load_all(&state.pool).await {
        Ok(specs) => {
            let n = specs.len();
            state.registry.replace(specs);
            tracing::info!(models = n, "infer: registry loaded");
        }
        Err(e) => {
            return Err(anyhow::anyhow!("registry load failed at boot: {e}"));
        }
    }
    let (chat, embed) = crate::registry_admin::boot_load(&state).await?;
    *state.chat.write().await = chat;
    *state.embed.write().await = embed;
    tracing::info!(
        device = state.device.device,
        accelerated = state.device.accelerated,
        "infer: model runtime ready"
    );
    Ok(state)
}

/// Add this service's routes onto the shell-provided router.
pub fn routes(
    router: axum::Router<crate::handlers::AppState>,
) -> axum::Router<crate::handlers::AppState> {
    router
        .route("/v1/health", get(handlers::health))
        .route("/v1/chat/completions", post(handlers::chat_completions))
        .route("/v1/embeddings", post(handlers::embeddings))
        .route("/v1/models", get(handlers::list_models))
        // ── Admin (SDUI) ──────────────────────────────────────────────────
        .route("/v1/admin/ui/{*page}", get(crate::admin_ui::get_admin_ui))
        .route("/v1/admin/{resource}", get(crate::admin_ui::get_admin_data))
        .route(
            "/v1/admin/models",
            post(handlers::enroll_model),
        )
        .route(
            "/v1/admin/models/{name}",
            axum::routing::put(handlers::update_model).delete(handlers::delete_model),
        )
        .route(
            "/v1/admin/models/{name}/delete",
            post(handlers::delete_model_alias),
        )
        .route(
            "/v1/admin/models/{name}/activate",
            post(handlers::activate_model),
        )
        // ── Sentin8:Policy admin API (shared implementation) ─────────────
        .route(
            "/v1/admin/policy-sets",
            get(sentin8::shield::admin::list_policy_sets::<handlers::AppState>),
        )
        .route(
            "/v1/admin/policy-sets/{name}",
            get(sentin8::shield::admin::get_policy_set::<handlers::AppState>)
                .put(sentin8::shield::admin::put_policy_set::<handlers::AppState>)
                .delete(sentin8::shield::admin::delete_policy_set::<handlers::AppState>),
        )
        .route(
            "/v1/admin/policy-sets/{name}/test",
            post(sentin8::shield::admin::test_policy_set::<handlers::AppState>),
        )
        .route(
            "/v1/admin/policy-sets/enforce",
            post(sentin8::shield::admin::admin_enforce_policy_set::<handlers::AppState>),
        )
        .route(
            "/v1/admin/policy-sets/shadow",
            post(sentin8::shield::admin::admin_shadow_policy_set::<handlers::AppState>),
        )
        .route(
            "/v1/admin/policy-sets/disable",
            post(sentin8::shield::admin::admin_disable_policy_set::<handlers::AppState>),
        )
        .route(
            "/v1/admin/relations",
            get(sentin8::shield::admin::list_relations::<handlers::AppState>)
                .put(sentin8::shield::admin::put_relation::<handlers::AppState>)
                .delete(sentin8::shield::admin::delete_relation::<handlers::AppState>),
        )
        .route(
            "/v1/admin/relations/check",
            get(sentin8::shield::admin::check_relation::<handlers::AppState>),
        )
        .route(
            "/v1/admin/attributes",
            get(sentin8::shield::admin::list_attributes::<handlers::AppState>)
                .put(sentin8::shield::admin::put_attribute::<handlers::AppState>)
                .delete(sentin8::shield::admin::delete_attribute::<handlers::AppState>),
        )
}

/// Shared policy-admin surface accessor - the shared handlers extract
/// this service's admin state via [`HasPolicyAdmin`].
impl sentin8::shield::admin::HasPolicyAdmin for AppState {
    fn policy_admin(&self) -> &sentin8::shield::admin::SharedAdminState {
        &self.admin
    }
}
