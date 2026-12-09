// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! HTTP client for Sentin8:Infer - the OpenAI-compatible surface
//! (chat completions + embeddings) against the in-fleet model runtime.
//!
//! The production caller is Sentin8:AI's provider adapter; the client
//! exists for direct integration tests and the SDK facade re-export.

use serde::de::DeserializeOwned;

/// Client errors.
#[derive(Debug, thiserror::Error)]
pub enum InferClientError {
    /// Transport failure.
    #[error("transport: {0}")]
    Transport(String),
    /// Non-2xx response.
    #[error("http {status}: {body}")]
    Status {
        /// The status code.
        status: u16,
        /// The body.
        body: String,
    },
    /// Decode failure.
    #[error("decode: {0}")]
    Decode(String),
}

/// The client.
#[derive(Clone)]
pub struct Client {
    base_url: String,
    http: reqwest::Client,
}

impl Client {
    /// Build a client for `base_url` (no trailing slash).
    pub fn new(base_url: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            http: reqwest::Client::new(),
        }
    }

    /// POST a JSON body and decode the JSON response.
    async fn post_json<T: DeserializeOwned>(
        &self,
        path: &str,
        body: serde_json::Value,
    ) -> Result<T, InferClientError> {
        let resp = self
            .http
            .post(format!("{}{path}", self.base_url))
            .json(&body)
            .send()
            .await
            .map_err(|e| InferClientError::Transport(e.to_string()))?;
        let status = resp.status().as_u16();
        let text = resp
            .text()
            .await
            .map_err(|e| InferClientError::Transport(e.to_string()))?;
        if !(200..300).contains(&status) {
            return Err(InferClientError::Status { status, body: text });
        }
        serde_json::from_str(&text).map_err(|e| InferClientError::Decode(e.to_string()))
    }

    /// Chat completion (buffered) - the OpenAI wire shape.
    pub async fn chat_completion(
        &self,
        body: serde_json::Value,
    ) -> Result<serde_json::Value, InferClientError> {
        self.post_json("/v1/chat/completions", body).await
    }

    /// Embeddings - the OpenAI wire shape.
    pub async fn embeddings(
        &self,
        body: serde_json::Value,
    ) -> Result<serde_json::Value, InferClientError> {
        self.post_json("/v1/embeddings", body).await
    }
}
