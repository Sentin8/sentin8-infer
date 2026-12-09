// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! Service self-registration data for Sentin8:Infer.
//!
//! Output via `--print-registration`. The CLI runs the binary with this
//! flag and consumes the JSON to register the service in the platform DB
//! (infer DESIGN.md - the enrollment contract). DCR is dynamic: nothing
//! about this service is seeded statically anywhere.

use sentin8::registration::{
    AdminScope, AdminUi, AdminUiPage, PgRole, PolicySetDecl, Registration, SqlMigration,
};

const PG_ROLES: &[PgRole] = &[PgRole {
    scope: "sentin8:infer:read,sentin8:infer:write",
    role: "sentin8_infer_service",
    bypass_rls: false,
    database: "sentin8",
    cross_schema_grants: &[],
}];

const ADMIN_UI_PAGES: &[AdminUiPage] = &[
    AdminUiPage {
        route: "overview",
        label: "Overview",
        ui_endpoint: "/v1/admin/ui/overview",
        data_endpoint: "/v1/admin/overview",
        icon: "0xe1b1",
    },
    AdminUiPage {
        route: "models",
        label: "Models",
        ui_endpoint: "/v1/admin/ui/models",
        data_endpoint: "/v1/admin/models",
        icon: "0xe8f1",
    },
];

const SQL_1_INIT: &str = include_str!("../sql/init.sql");

/// Default declarative policy sets: action-granular scope permits over
/// the LIVE effective scope set.
const POLICIES: &[PolicySetDecl] = &[PolicySetDecl {
    policy_set_name: "scope-mirror",
    description: "Action-granular scope permits for sentin8:infer over the LIVE effective scope set. Enforced - step 5 is the only gate.",
    policies: "permit(principal, action == Action::\"sentin8:infer:chat:write\", resource) when { principal.scopes.contains(\"sentin8:infer:chat:write\") };\npermit(principal, action == Action::\"sentin8:infer:embeddings:write\", resource) when { principal.scopes.contains(\"sentin8:infer:embeddings:write\") };\npermit(principal, action == Action::\"sentin8:infer:model:read\", resource) when { principal.scopes.contains(\"sentin8:infer:model:read\") };\npermit(principal, action == Action::\"sentin8:infer:model:write\", resource) when { principal.scopes.contains(\"sentin8:infer:model:write\") };\npermit(principal, action == Action::\"sentin8:infer:model:write\", resource) when { principal.scopes.contains(\"sys:admin\") };",
    schema: None,
    mode: "enforced",
    default_enabled: true,
}];

/// M2M DCR workload grants (self-registration): this service's own
/// `certless:<workload>` rows, upserted by `vertical enroll`.
const M2M_GRANTS: &[sentin8::registration::M2mGrant] = &[
    sentin8::registration::M2mGrant {
        workload: "infer-audit",
        scopes: &["sentin8:sys:audit:write"],
    },
    // The service's own plane identity: bus produce (model events) and
    // artifact fetches through the storage client.
    sentin8::registration::M2mGrant {
        workload: "sentin8:infer",
        scopes: &[
            "sentin8:bus:consume",
            "sentin8:bus:produce",
            "sentin8:stat:measure",
        ],
    },
    // The artifact-fetch workload (the cert-presenting Storage client).
    sentin8::registration::M2mGrant {
        workload: "infer-storage",
        scopes: &["sentin8:storage:env:read"],
    },
    // The Shield policy hot-reload consumer presents the `{service}-policy`
    // certificate (the full colon identity `sentin8:infer-policy` - the
    // shield runtime formats `{service}-policy` from the service_type).
    // It consumes the policy SSE stream, so it needs bus:consume. The bare
    // `infer-policy` spelling covers the stat_emit path; the gate's
    // superset check admits whichever subset the cert requests.
    sentin8::registration::M2mGrant {
        workload: "sentin8:infer-policy",
        scopes: &["sentin8:bus:consume", "sentin8:stat:measure"],
    },
    sentin8::registration::M2mGrant {
        workload: "infer-policy",
        scopes: &["sentin8:bus:consume", "sentin8:stat:measure"],
    },
    // The database-free HostContextResolver resolve workload.
    sentin8::registration::M2mGrant {
        workload: "sentin8-infer-tls",
        scopes: &["sentin8:sys:instances:read"],
    },
];

/// Print the registration JSON to stdout.
pub fn print(section: Option<String>) -> anyhow::Result<()> {
    #[cfg(not(test))]
    let dump: fn() -> serde_json::Value = crate::OPENAPI_DUMP;
    #[cfg(test)]
    let dump: fn() -> serde_json::Value = || serde_json::Value::Null;

    let reg = Registration {
        service_type: "sentin8:infer",
        subdomain: "infer",
        health_path: "/v1/health",
        exposure: "",
        admin_scopes: &[
            AdminScope::Tuple("sentin8:infer:admin", "sentin8:infer:chat:write"),
            AdminScope::Tuple("sentin8:infer:admin", "sentin8:infer:embeddings:write"),
            AdminScope::Tuple("sentin8:infer:admin", "sentin8:infer:model:read"),
            AdminScope::Tuple("sentin8:infer:admin", "sentin8:infer:model:write"),
        ],
        error_codes: &[],
        consent_providers: &[],
        consent_flows: &[],
        admin_ui: Some(AdminUi {
            label: "Infer",
            icon: "0xe8f1",
            service_flag: "infer",
            pages: ADMIN_UI_PAGES,
        }),
        sql_migrations: vec![SqlMigration {
            version: 1,
            name: "init",
            sql: SQL_1_INIT,
        }],
        pg_roles: PG_ROLES,
        policies: POLICIES,
        relations: &[],
        event_triggers: &[],
        schedules: &[],
        audit_findings: None,
        service_actions: None,
        m2m_grants: Some(M2M_GRANTS),
        openapi_url: "/openapi.json",
        openapi: dump,
    };
    sentin8::registration::print_registration(section, &reg, dump)
}
