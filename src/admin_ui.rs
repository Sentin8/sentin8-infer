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
            .action(AdminUiAction {
                label: "Enroll Model".into(),
                action_type: AdminUiActionType::Link,
                route: Some("models/new".into()),
                endpoint: None,
                icon: Some("add".into()),
            })
            .widget(SduiWidget::DataTable(WidgetDataTable {
                columns: vec![
                    WidgetDataTableColumn {
                        key: "id".into(),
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
                row_actions: vec![
                    WidgetButton {
                        label: "Activate".into(),
                        button_type: ButtonType::Primary,
                        route: None,
                        endpoint: Some("models/{id}/activate".into()),
                        icon: None,
                    },
                    WidgetButton {
                        label: "Retire".into(),
                        button_type: ButtonType::Secondary,
                        route: None,
                        endpoint: Some("models/{id}/delete".into()),
                        icon: None,
                    },
                ],
            }))
            .build(),
        "models/new" => AdminPage::new("Enroll Model")
            .widget(SduiWidget::Form(WidgetForm {
                fields: vec![
                    form_text("name", "Model Name", true, Some("qwen2.5-0.5b-instruct")),
                    form_select(
                        "family",
                        "Family",
                        vec![("llama", "llama"), ("qwen2", "qwen2"), ("bert", "bert")],
                    ),
                    form_select(
                        "quantization",
                        "Quantization",
                        vec![
                            ("q8_0", "q8_0"),
                            ("q6_k", "q6_k"),
                            ("q5_k", "q5_k"),
                            ("q4_k", "q4_k"),
                            ("f16", "f16"),
                            ("f32", "f32"),
                        ],
                    ),
                    form_number("context_length", "Context Length", true),
                    form_number("embedding_dims", "Embedding Dims (bert only)", false),
                    form_text("storage_ref", "Weights Object Ref", true, Some("infer/<model>/model.gguf")),
                    form_text("tokenizer_ref", "Tokenizer Object Ref", true, Some("infer/<model>/tokenizer.json")),
                    form_text("config_ref", "Chat Template Config Ref", false, Some("infer/<model>/tokenizer_config.json")),
                    form_text("sha256", "Weights SHA-256", true, Some("64 lowercase hex digits")),
                ],
                submit_endpoint: "/v1/admin/models".into(),
                submit_label: "Enroll Model".into(),
                cancel_label: "Cancel".into(),
                method: FormMethod::Post,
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
            // The registry snapshot - no DB on the admin read either. The
            // row `id` is the served name (the registry's natural key) so
            // the row actions (`models/{id}/activate`, `models/{id}/delete`)
            // address the model. The list rides `data` (the SDUI envelope
            // Sentin8:Dash reads).
            let rows: Vec<serde_json::Value> = state
                .registry
                .list()
                .iter()
                .map(|m| {
                    serde_json::json!({
                        "id": m.name,
                        "name": m.name,
                        "family": m.family,
                        "quantization": m.quantization,
                        "status": m.status,
                    })
                })
                .collect();
            Ok(Json(serde_json::json!({ "data": rows })))
        }
        _ => Err((
            axum::http::StatusCode::NOT_FOUND,
            format!("unknown admin resource '{resource}'"),
        )),
    }
}

/// A required/optional text form field.
fn form_text(
    key: &str,
    label: &str,
    required: bool,
    placeholder: Option<&str>,
) -> WidgetFormField {
    WidgetFormField {
        key: key.into(),
        label: label.into(),
        field_type: FormFieldType::Text,
        required,
        placeholder: placeholder.map(str::to_string),
        default_value: None,
        options: None,
        validation: None,
        width: None,
        help_text: None,
        visible_if: None,
    }
}

/// A numeric form field.
fn form_number(key: &str, label: &str, required: bool) -> WidgetFormField {
    WidgetFormField {
        field_type: FormFieldType::Number,
        ..form_text(key, label, required, None)
    }
}

/// A single-select form field with `(value, label)` options.
fn form_select(key: &str, label: &str, options: Vec<(&str, &str)>) -> WidgetFormField {
    WidgetFormField {
        key: key.into(),
        label: label.into(),
        field_type: FormFieldType::Select,
        required: true,
        placeholder: None,
        default_value: None,
        options: Some(
            options
                .into_iter()
                .map(|(v, l)| FormFieldOption {
                    value: v.into(),
                    label: l.into(),
                })
                .collect(),
        ),
        validation: None,
        width: None,
        help_text: None,
        visible_if: None,
    }
}
