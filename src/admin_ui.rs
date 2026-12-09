// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! Sentin8:Infer Admin UI handlers - SDUI definitions.
//! Served from `GET /v1/admin/ui/{page}`, rendered by Sentin8:Dash at
//! runtime (infer DESIGN.md §4 - the operator model registry surface).

use crate::handlers::AppState;
use axum::{
    extract::{Path, Query, State},
    http::HeaderMap,
    Json,
};
use sentin8::sdui::page::*;
use sentin8::sdui::response::AdminUiResponse;
use sentin8::sdui::widget::*;

/// The admin tenancy query (target_env_id required on data reads).
#[derive(Debug, serde::Deserialize)]
pub struct TargetEnvQuery {
    /// Target env (the registry is platform-scoped; the parameter keeps
    /// the platform convention for the Dash render).
    pub target_env_id: Option<String>,
}

/// Fetch admin ui.
#[utoipa::path(
    get,
    path = "/v1/admin/ui/{page}",
    params(
        ("page" = String, Path, description = "SDUI page name"),
        ("target_env_id" = String, Query, description = "Target env (RLS context)")
    ),
    responses(
        (status = 200, description = "SDUI page definition (rendered by Sentin8:Dash)", body = sentin8::sdui::AdminUiResponse),
        (status = 403, description = "Caller lacks a read scope"),
        (status = 404, description = "Unknown page"),
    ),
    tag = "admin-ui",
)]
pub async fn get_admin_ui(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(_q): Query<TargetEnvQuery>,
    Path(page): Path<String>,
) -> Result<Json<AdminUiResponse>, (axum::http::StatusCode, String)> {
    let a = crate::auth::verify_token(&state.config, &headers).await?;
    a.require_any_scope(&[
        "sentin8:infer:model:read",
        "sentin8:infer:model:write",
        "sentin8:sys:admin",
        "sentin8:sys:org:admin",
        "sentin8:sys:env:admin",
    ])?;
    let _ = &state;
    let def = match page.as_str() {
        "overview" => AdminPage::new("Model Runtime Overview")
            .widget(SduiWidget::Card(WidgetCard {
                title: Some("Runtime".into()),
                subtitle: Some(
                    "Active chat and embedding models, device posture, admission state.".into(),
                ),
                children: vec![],
                actions: vec![],
            }))
            .build(),
        "models" => AdminPage::new("Model Registry")
            .widget(SduiWidget::DataTable(WidgetDataTable {
                columns: vec![
                    WidgetDataTableColumn {
                        key: "name".into(),
                        label: "Model".into(),
                        sortable: true,
                        width: None,
                        format: None,
                    },
                    WidgetDataTableColumn {
                        key: "family".into(),
                        label: "Family".into(),
                        sortable: false,
                        width: None,
                        format: None,
                    },
                    WidgetDataTableColumn {
                        key: "quantization".into(),
                        label: "Quantization".into(),
                        sortable: false,
                        width: None,
                        format: None,
                    },
                    WidgetDataTableColumn {
                        key: "status".into(),
                        label: "Status".into(),
                        sortable: false,
                        width: None,
                        format: None,
                    },
                ],
                data_endpoint: "models".into(),
                sortable: false,
                filterable: false,
                page_size: 25,
                empty_message: Some("No models enrolled".into()),
                row_link: None,
                row_actions: vec![WidgetButton {
                    label: "Activate".into(),
                    button_type: ButtonType::Primary,
                    route: None,
                    endpoint: Some("models/{name}/activate".into()),
                    icon: None,
                }],
            }))
            .build(),
        _ => {
            return Err((
                axum::http::StatusCode::NOT_FOUND,
                format!("unknown admin page '{page}'"),
            ))
        }
    };
    Ok(Json(AdminUiResponse::page(def)))
}

/// Fetch admin data (the SDUI data endpoints).
#[utoipa::path(
    get,
    path = "/v1/admin/{resource}",
    params(
        ("resource" = String, Path, description = "Resource name"),
        ("target_env_id" = String, Query, description = "Target env (RLS context)")
    ),
    responses((status = 200, description = "Resource rows"), (status = 403, description = "Denied")),
    tag = "admin-ui",
)]
pub async fn get_admin_data(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(_q): Query<TargetEnvQuery>,
    Path(resource): Path<String>,
) -> Result<Json<serde_json::Value>, (axum::http::StatusCode, String)> {
    let a = crate::auth::verify_token(&state.config, &headers).await?;
    a.require_any_scope(&[
        "sentin8:infer:model:read",
        "sentin8:infer:model:write",
        "sentin8:sys:admin",
        "sentin8:sys:org:admin",
        "sentin8:sys:env:admin",
    ])?;
    match resource.as_str() {
        "overview" => Ok(Json(serde_json::json!({
            "device": state.device.device,
            "accelerated": state.device.accelerated,
            "build_supports_accel": state.device.build_supports_accel,
            "active_chat": state.registry.active_chat().map(|m| m.name.clone()),
            "active_embedding": state.registry.active_embedding().map(|m| m.name.clone()),
            "chat_slots": state.chat.try_read().ok().and_then(|g| g.as_ref().map(|e| e.slots())),
            "chat_busy": state.chat.try_read().ok().and_then(|g| g.as_ref().map(|e| e.busy())),
        }))),
        "models" => {
            // The registry snapshot - no DB on the admin read either.
            let rows: Vec<serde_json::Value> = state
                .registry
                .list()
                .iter()
                .map(|m| {
                    serde_json::json!({
                        "name": m.name,
                        "family": m.family,
                        "quantization": m.quantization,
                        "status": m.status,
                    })
                })
                .collect();
            Ok(Json(serde_json::json!({ "rows": rows })))
        }
        _ => Err((
            axum::http::StatusCode::NOT_FOUND,
            format!("unknown admin resource '{resource}'"),
        )),
    }
}
