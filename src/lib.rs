// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! Sentin8 Infer server - library re-exports for integration tests.

#![deny(missing_docs)]

/// Admin UI (SDUI) handlers.
pub mod admin_ui;
/// Auth verification.
pub mod auth;
/// Service configuration.
pub mod config;
/// The candle device layer (hardware-agnostic selection).
pub mod device;
/// The generation engines (bounded slots, streaming, abort).
pub mod engine;
/// HTTP handlers - inference endpoints and registry admin.
pub mod handlers;
/// The model loader (metadata-driven families, digest verification).
pub mod loader;
/// OpenAPI spec assembly.
pub mod openapi;
/// The chat pipeline (template rendering).
pub mod pipeline;
/// Shield (Sentin8:Policy) integration - shared bridge re-exports.
pub mod policy;
/// Service self-registration declarations.
pub mod registration;
/// The registry admin (enrollment, activation swap, artifact fetch).
pub mod registry_admin;
/// Axum router and server.
pub mod server;
/// The wire DTOs and validation.
pub mod wire;
/// Tool-call parsing (hermes blocks -> OpenAI wire shape).
pub mod tools;

// The utoipa dump for registration::print - mirrored from main.rs; the
// lib crate compiles registration::print too.
#[cfg_attr(test, allow(dead_code))]
static OPENAPI_DUMP: fn() -> serde_json::Value = || {
    use utoipa::OpenApi as _;
    serde_json::to_value(openapi::InferOpenApi::openapi()).unwrap_or(serde_json::Value::Null)
};

/// A loaded model awaiting its engine seat (the activation swap's
/// payload between the loader and the AppState appliance).
pub enum SwapPayload {
    /// A loaded chat model.
    Chat(crate::loader::LoadedChatModel),
    /// A loaded embedding model.
    Embed(crate::loader::LoadedEmbedModel),
}

impl SwapPayload {
    /// Unwrap as a chat model.
    pub fn into_chat(self) -> crate::loader::LoadedChatModel {
        match self {
            SwapPayload::Chat(m) => m,
            SwapPayload::Embed(_) => panic!("swap payload family mismatch"),
        }
    }

    /// Unwrap as an embedding model.
    pub fn into_embed(self) -> crate::loader::LoadedEmbedModel {
        match self {
            SwapPayload::Embed(m) => m,
            SwapPayload::Chat(_) => panic!("swap payload family mismatch"),
        }
    }
}
