// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! Shield (Sentin8:Policy) integration for infer.
//!
//! Thin re-export of the shared bridge (`sentin8::shield::runtime`) -
//! the consolidated implementation every service uses. Nothing is
//! service-specific here beyond the colon service_type.

#[allow(unused_imports)]
pub use sentin8::shield::runtime::{
    boot_full, check_policy, engine_for, policy_bus_client, request_ctx, require_policy,
    spawn_hot_reload,
};
pub use sentin8::shield::PolicyEngine as Engine;
