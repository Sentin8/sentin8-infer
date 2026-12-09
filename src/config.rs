// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! Infer configuration loaded from environment variables.

use std::env;

use sentin8::auth::client::{Client as AuthClient, ClientOptions};

#[derive(Debug, Clone)]
/// Configuration for infer.
pub struct InferConfig {
    /// The port.
    pub port: u16,
    /// The database URL.
    pub database_url: String,
    /// The sentin8 auth issuer.
    pub sentin8_auth_issuer: String,
    /// The sentin8 auth JWKS URL.
    pub sentin8_auth_jwks_url: String,
    /// The sentin8 storage URL.
    pub sentin8_storage_url: String,
    /// The sentin8 bus URL (event publication).
    pub sentin8_bus_url: String,
    /// Bus stream family for Infer events (default `"infer"`).
    pub stream_family: String,
    /// Max concurrent chat generations (the bounded-slot admission,
    /// DESIGN.md §7; honest 429 beyond).
    pub max_chat_slots: usize,
    /// Max concurrent embedding batches.
    pub max_embed_slots: usize,
    /// Max input tokens per chat request (the input cap, DESIGN.md §5).
    pub max_input_tokens: usize,
    /// Default output cap when a request omits max_tokens.
    pub default_max_tokens: u32,
    /// Hard output cap (a request asking more is refused, not clamped -
    /// the refusal is honest, never a silent truncation).
    pub hard_max_tokens: u32,
    /// Shared Auth client - constructed once so the discovery and JWKS
    /// caches are reused across every request. Cloning is cheap.
    pub auth_client: AuthClient,
}

impl InferConfig {
    /// Handle from env.
    pub fn from_env() -> Self {
        let cfg = sentin8::config::Sentin8Config::from_env();
        let auth_client = AuthClient::new(ClientOptions {
            base_url: cfg.sentin8_auth_issuer(),
            ..Default::default()
        });
        Self {
            auth_client,
            port: env::var("SENTIN8_INFER_PORT")
                .expect("SENTIN8_INFER_PORT must be set by captain")
                .parse()
                .expect("SENTIN8_INFER_PORT must be a valid u16"),
            database_url: env::var("SENTIN8_INFER_DATABASE_URL").unwrap_or_else(|_| {
                env::var("DATABASE_URL").unwrap_or_else(|_| {
                    sentin8::config::Sentin8Config::default_database_url().to_string()
                })
            }),
            sentin8_auth_issuer: env::var("SENTIN8_AUTH_ISSUER")
                .unwrap_or_else(|_| cfg.sentin8_auth_issuer()),
            sentin8_auth_jwks_url: env::var("SENTIN8_AUTH_JWKS_URL")
                .unwrap_or_else(|_| cfg.sentin8_auth_jwks_url()),
            sentin8_storage_url: env::var("SENTIN8_STORAGE_URL")
                .unwrap_or_else(|_| cfg.sentin8_storage_url()),
            sentin8_bus_url: env::var("SENTIN8_BUS_URL")
                .unwrap_or_else(|_| cfg.sentin8_bus_url()),
            stream_family: env::var("SENTIN8_INFER_STREAM_FAMILY").unwrap_or("infer".into()),
            max_chat_slots: env::var("SENTIN8_INFER_MAX_CHAT_SLOTS")
                .unwrap_or("4".into())
                .parse()
                .unwrap_or(4),
            max_embed_slots: env::var("SENTIN8_INFER_MAX_EMBED_SLOTS")
                .unwrap_or("4".into())
                .parse()
                .unwrap_or(4),
            max_input_tokens: env::var("SENTIN8_INFER_MAX_INPUT_TOKENS")
                .unwrap_or("16384".into())
                .parse()
                .unwrap_or(16384),
            default_max_tokens: env::var("SENTIN8_INFER_DEFAULT_MAX_TOKENS")
                .unwrap_or("1024".into())
                .parse()
                .unwrap_or(1024),
            hard_max_tokens: env::var("SENTIN8_INFER_HARD_MAX_TOKENS")
                .unwrap_or("8192".into())
                .parse()
                .unwrap_or(8192),
        }
    }
}
