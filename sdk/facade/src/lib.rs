// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! sentin8-infer-sdk - per-service SDK mini-facade (SDD §3.1).
//!
//! Re-exports the service's client crates. No logic, no features
//! (SDD-4b). Consumers import as `use sentin8_infer_sdk::client::…`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

/// infer-client - HTTP client (re-export).
pub mod client {
    pub use sentin8_infer_client::*;
}
