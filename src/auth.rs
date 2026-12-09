// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! Auth verification for Infer - certificate-first dual path (auth
//! DESIGN §4.3f; group DESIGN.md §3.1) with bearer fallback.
//!
//! The production caller of the inference endpoints is the Sentin8:AI
//! workload presenting its certificate (the `ai` registry map row); Dash
//! admin calls arrive as user/delegated bearer tokens. The same trust
//! model every cert-facing service uses.

use axum::http::{HeaderMap, StatusCode};

use crate::config::InferConfig;

pub use sentin8::auth::client::AuthContext;

/// Verify the Bearer token and return the auth context (user/delegated
/// flows keep their JWTs).
pub async fn verify_token(
    config: &InferConfig,
    headers: &HeaderMap,
) -> Result<AuthContext, (StatusCode, String)> {
    sentin8::auth::client::verify_bearer_token(&config.auth_client, headers).await
}

/// Certificate-first lifecycle authentication (auth DESIGN §4.3f): an
/// enrolled platform workload presents its Acme client certificate in
/// the TLS handshake - the TLS layer (having CA-verified it) injects
/// `X-Sentin8-Client-Cert-Subject/-Thumbprint` and strips client-supplied
/// copies. The subject resolves through the boot-loaded registry map to
/// scopes; the certificate IS the identity. Bearer tokens remain the
/// fallback for user/delegated callers.
pub async fn verify_cert_or_token(
    registry: &sentin8::auth::workload_registry::WorkloadMap,
    config: &InferConfig,
    headers: &HeaderMap,
) -> Result<AuthContext, (StatusCode, String)> {
    let subject = headers
        .get("x-sentin8-client-cert-subject")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty());
    let Some(subject) = subject else {
        return verify_token(config, headers).await;
    };
    let Some(workload) = subject.strip_prefix("m2m-").filter(|w| !w.is_empty()) else {
        return Err((
            StatusCode::UNAUTHORIZED,
            format!("certificate CN '{subject}' is not a platform workload identity"),
        ));
    };
    let Some(rec) = registry.get(workload).await else {
        return Err((
            StatusCode::UNAUTHORIZED,
            format!("workload '{workload}' is not enrolled"),
        ));
    };
    if !rec.enabled {
        return Err((
            StatusCode::UNAUTHORIZED,
            format!("workload '{workload}' is disabled"),
        ));
    }
    let now = chrono::Utc::now().timestamp();
    let (scope_str, vertical) = (rec.scopes.join(" "), rec.vertical.clone());
    Ok(AuthContext {
        claims: sentin8::auth::client::VerifiedClaims {
            sub: format!("m2m-{workload}"),
            iss: config.sentin8_auth_issuer.clone(),
            aud: String::new(),
            jti: "cert".to_string(),
            iat: now,
            exp: i64::MAX,
            token_tp: "m2m".to_string(),
            scope: scope_str,
            env_id: Some(sentin8::config::SYSTEM_ENV_ID.to_string()),
            email: None,
            act: None,
            vertical: Some(vertical),
            service_type: Some(rec.service_type.clone()),
        },
        workload: Some(sentin8::auth::client::WorkloadIdentity {
            workload: workload.to_string(),
            scopes: rec.scopes.clone(),
            vertical: Some(rec.vertical),
            service_type: Some(rec.service_type.clone()),
            thumbprint: headers
                .get("x-sentin8-client-cert-thumbprint")
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default()
                .to_string(),
        }),
    })
}
