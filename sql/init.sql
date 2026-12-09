-- SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
-- SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
-- SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
-- SPDX-License-Identifier: Apache-2.0

-- Sentin8:Infer - the platform model runtime (sentin8-infer DESIGN.md §3).
--
-- One platform-scoped table: infer.models. Model weights are fleet-global
-- (a GB-scale artifact cannot be per-env), so there are NO tenant rows in
-- this schema - the RLS posture is the platform tier (the service stamps
-- the platform context; admin writes demand the platform-admin flag on
-- top of the scope, enforced by the handler).
--
-- The active pair (active_chat / active_embedding) is what the fleet
-- serves; partial unique indexes make the constraint structural.

CREATE SCHEMA IF NOT EXISTS infer;

CREATE TABLE IF NOT EXISTS infer.models (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name            TEXT NOT NULL UNIQUE,                -- served name (the `model` on the wire)
    family          TEXT NOT NULL CHECK (family IN ('llama', 'qwen2', 'bert')),  -- loader key (DESIGN.md §2, metadata-driven)
    quantization    TEXT NOT NULL DEFAULT 'q8_0' CHECK (quantization IN ('q4_0','q4_1','q4_k','q5_0','q5_1','q5_k','q6_k','q8_0','f16','f32')),
    context_length  INTEGER NOT NULL CHECK (context_length > 0),
    embedding_dims  INTEGER CHECK (embedding_dims IS NULL OR embedding_dims > 0),  -- set for embedding models only
    storage_ref     TEXT NOT NULL,                      -- Sentin8:Storage object reference (weights artifact)
    tokenizer_ref   TEXT NOT NULL,                      -- Sentin8:Storage object reference (tokenizer.json)
    config_ref      TEXT,                               -- optional tokenizer_config.json (chat template); REQUIRED for family=llama
    sha256          TEXT NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),  -- weights artifact digest, verified before every load
    status          TEXT NOT NULL DEFAULT 'available' CHECK (status IN ('available','active_chat','active_embedding','retired')),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- At most one active chat model and one active embedding model (DESIGN.md
-- §8 invariant 1) - the pair constraint is structural, not handler-honored.
-- A partial unique index on `status` within the status predicate: every row
-- in the subset carries the same `status` value, so uniqueness admits at
-- most one such row (a constant index expression is not permitted in PG).
CREATE UNIQUE INDEX IF NOT EXISTS infer_models_active_chat_idx
    ON infer.models (status) WHERE status = 'active_chat';
CREATE UNIQUE INDEX IF NOT EXISTS infer_models_active_embedding_idx
    ON infer.models (status) WHERE status = 'active_embedding';

-- RLS: the platform tier. infer.models is NOT env-scoped (fleet-global
-- weights); every policy matches the platform context. The service stamps
-- the platform context on its reads; the admin mutation handlers demand
-- the platform-admin flag BEFORE touching a row (defense-in-depth, not
-- the authorization itself - DESIGN.md §3).
ALTER TABLE infer.models ENABLE ROW LEVEL SECURITY;
ALTER TABLE infer.models FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS infer_models_select ON infer.models;
CREATE POLICY infer_models_select ON infer.models
    FOR SELECT USING (true);
DROP POLICY IF EXISTS infer_models_insert ON infer.models;
CREATE POLICY infer_models_insert ON infer.models
    FOR INSERT WITH CHECK (true);
DROP POLICY IF EXISTS infer_models_update ON infer.models;
CREATE POLICY infer_models_update ON infer.models
    FOR UPDATE USING (true) WITH CHECK (true);
DROP POLICY IF EXISTS infer_models_delete ON infer.models;
CREATE POLICY infer_models_delete ON infer.models
    FOR DELETE USING (true);

-- ── Local outbox (DBX, architecture-principles §6.7) ─────────────────────
-- Producer path: infer.outbox rows commit in the SAME transaction as the
-- registry change; a post-commit relay pushes them to Bus POST /v1/produce.
-- Generated from sentin8-outbox::outbox_table_sql("infer"). Emissions are
-- stamped with the PLATFORM env (the registry is platform-scoped; the
-- relay resolves it at boot, cache-miss through the Sys owner API).
CREATE TABLE IF NOT EXISTS infer.outbox (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    env_id          UUID NOT NULL,
    event_type      TEXT NOT NULL,
    stream_family   TEXT NOT NULL,
    payload         JSONB NOT NULL,
    publisher_id_token  TEXT,
    publisher_subject   TEXT,
    relayed         BOOLEAN NOT NULL DEFAULT false,
    relayed_at      TIMESTAMPTZ,
    relay_attempts  INT NOT NULL DEFAULT 0,
    next_retry_at   TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_infer_outbox_unrelayed
    ON infer.outbox (created_at) WHERE relayed = false;
ALTER TABLE infer.outbox ENABLE ROW LEVEL SECURITY;
ALTER TABLE infer.outbox FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS outbox_select ON infer.outbox;
CREATE POLICY outbox_select ON infer.outbox FOR SELECT
    USING (sentin8_context_initialized() AND env_id = sentin8_current_env_id());
DROP POLICY IF EXISTS outbox_insert ON infer.outbox;
CREATE POLICY outbox_insert ON infer.outbox FOR INSERT
    WITH CHECK (sentin8_context_initialized() AND env_id = sentin8_current_env_id());
DROP POLICY IF EXISTS outbox_update ON infer.outbox;
CREATE POLICY outbox_update ON infer.outbox FOR UPDATE
    USING (sentin8_context_initialized() AND env_id = sentin8_current_env_id());

-- ── Audit journal (DBX - the canonical 15-column shape; the shared SDK
-- pusher drains unpushed rows to Sys POST /v1/audit). Admin mutations
-- journal with the acting caller's env; the relay drains per-env through
-- the tenant-context helper (AUDJOUR-2's shape).
CREATE TABLE IF NOT EXISTS infer.audit_journal (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    env_id          UUID NOT NULL,
    action          TEXT NOT NULL,
    target_resource_type TEXT,
    target_resource_id    TEXT,
    actor_user_id   TEXT,
    actor_subject_type TEXT,
    severity        TEXT NOT NULL DEFAULT 'info',
    correlation_id  TEXT,
    before_state    JSONB,
    after_state     JSONB,
    details         JSONB,
    pushed          BOOLEAN NOT NULL DEFAULT false,
    pushed_at       TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_infer_audit_journal_unpushed
    ON infer.audit_journal (created_at) WHERE pushed = false;
ALTER TABLE infer.audit_journal ENABLE ROW LEVEL SECURITY;
ALTER TABLE infer.audit_journal FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS audit_journal_dml ON infer.audit_journal;
CREATE POLICY audit_journal_dml ON infer.audit_journal
    USING (sentin8_context_initialized() AND env_id = sentin8_current_env_id())
    WITH CHECK (sentin8_context_initialized() AND env_id = sentin8_current_env_id());

GRANT USAGE ON SCHEMA infer TO sentin8_infer_service;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA infer TO sentin8_infer_service;
ALTER DEFAULT PRIVILEGES IN SCHEMA infer GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO sentin8_infer_service;
