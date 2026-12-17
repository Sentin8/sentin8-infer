// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! Persistence for the Responses and conversation surfaces
//! (infer DESIGN.md §3).
//!
//! Every operation runs inside ONE transaction that first stamps the
//! caller's tenant context and then reads or writes on the same
//! connection. The context is transaction-local (`set_config(...,
//! true)`), so issuing it outside a transaction would evaporate before
//! the statement ran and `FORCE ROW LEVEL SECURITY` would deny every
//! write - which is why each function opens its own transaction instead
//! of accepting a pooled connection (DESIGN.md §3 invariant 8).

use anyhow::{anyhow, Result};
use sqlx::postgres::PgRow;
use sqlx::Row;
use uuid::Uuid;

use crate::responses_wire::MAX_CHAIN_DEPTH;

/// A stored conversation row.
#[derive(Debug, Clone)]
pub struct ConversationRow {
    /// Primary key.
    pub id: Uuid,
    /// Creation time (Unix seconds).
    pub created_at: i64,
    /// Caller metadata.
    pub metadata: serde_json::Value,
}

/// A stored response row.
#[derive(Debug, Clone)]
pub struct ResponseRow {
    /// Primary key.
    pub id: Uuid,
    /// The conversation this turn belongs to.
    pub conversation_id: Option<Uuid>,
    /// The response this turn continued from.
    pub previous_response_id: Option<Uuid>,
    /// The model name.
    pub model: String,
    /// `completed` | `incomplete` | `failed`.
    pub status: String,
    /// The instructions used.
    pub instructions: Option<String>,
    /// The request's own input items.
    pub input_items: serde_json::Value,
    /// The ordered output items.
    pub output: serde_json::Value,
    /// Token accounting.
    pub usage: Option<serde_json::Value>,
    /// Caller metadata.
    pub metadata: serde_json::Value,
    /// Whether it was persisted by request.
    pub store: bool,
    /// Creation time (Unix seconds).
    pub created_at: i64,
    /// Completion time (Unix seconds).
    pub completed_at: Option<i64>,
}

/// One stored conversation item.
#[derive(Debug, Clone)]
pub struct ItemRow {
    /// Primary key.
    pub id: Uuid,
    /// The canonical item JSON.
    pub item: serde_json::Value,
}

/// Stamp the tenant context on this connection (the RLS feed). Must run
/// inside the same transaction as the statements it gates.
async fn set_context(conn: &mut sqlx::PgConnection, env_id: Uuid) -> Result<()> {
    sqlx::query("SELECT sentin8_set_tenant_context($1)")
        .bind(env_id)
        .execute(&mut *conn)
        .await
        .map_err(|e| anyhow!("tenant context set failed: {e}"))?;
    Ok(())
}

fn unix_seconds(ts: chrono::DateTime<chrono::Utc>) -> i64 {
    ts.timestamp()
}

fn conversation_from_row(row: &PgRow) -> ConversationRow {
    ConversationRow {
        id: row.get("id"),
        created_at: unix_seconds(row.get("created_at")),
        metadata: row.get("metadata"),
    }
}

/// Insert one item, folding its server id into the stored JSON (the id is
/// part of the item as the API returns it, so it must replay with the
/// item).
async fn insert_item(
    conn: &mut sqlx::PgConnection,
    env_id: Uuid,
    conversation_id: Uuid,
    item: &serde_json::Value,
) -> Result<ItemRow> {
    let id = Uuid::new_v4();
    let mut stored = item.clone();
    if let Some(obj) = stored.as_object_mut() {
        obj.entry("id")
            .or_insert_with(|| serde_json::Value::String(format!("item_{}", id.simple())));
    }
    sqlx::query(
        "INSERT INTO infer.conversation_items (env_id, conversation_id, item) VALUES ($1, $2, $3)",
    )
    .bind(env_id)
    .bind(conversation_id)
    .bind(&stored)
    .execute(&mut *conn)
    .await?;
    Ok(ItemRow { id, item: stored })
}

// ── Conversations ─────────────────────────────────────────────────────────

/// Create a conversation (optionally seeded with items).
pub async fn create_conversation(
    pool: &sqlx::PgPool,
    env_id: Uuid,
    metadata: &serde_json::Value,
    items: &[serde_json::Value],
) -> Result<ConversationRow> {
    let mut tx = pool.begin().await?;
    set_context(&mut tx, env_id).await?;
    let row = sqlx::query(
        "INSERT INTO infer.conversations (env_id, metadata) VALUES ($1, $2) \
         RETURNING id, created_at, metadata",
    )
    .bind(env_id)
    .bind(metadata)
    .fetch_one(&mut *tx)
    .await?;
    let conv = conversation_from_row(&row);
    for item in items {
        insert_item(&mut *tx, env_id, conv.id, item).await?;
    }
    tx.commit().await?;
    Ok(conv)
}

/// Fetch one conversation.
pub async fn get_conversation(
    pool: &sqlx::PgPool,
    env_id: Uuid,
    id: Uuid,
) -> Result<Option<ConversationRow>> {
    let mut tx = pool.begin().await?;
    set_context(&mut tx, env_id).await?;
    let row = sqlx::query(
        "SELECT id, created_at, metadata FROM infer.conversations WHERE id = $1 AND env_id = $2",
    )
    .bind(id)
    .bind(env_id)
    .fetch_optional(&mut *tx)
    .await?;
    tx.commit().await?;
    Ok(row.as_ref().map(conversation_from_row))
}

/// Replace a conversation's metadata.
pub async fn update_conversation(
    pool: &sqlx::PgPool,
    env_id: Uuid,
    id: Uuid,
    metadata: &serde_json::Value,
) -> Result<Option<ConversationRow>> {
    let mut tx = pool.begin().await?;
    set_context(&mut tx, env_id).await?;
    let row = sqlx::query(
        "UPDATE infer.conversations SET metadata = $3 WHERE id = $1 AND env_id = $2 \
         RETURNING id, created_at, metadata",
    )
    .bind(id)
    .bind(env_id)
    .bind(metadata)
    .fetch_optional(&mut *tx)
    .await?;
    tx.commit().await?;
    Ok(row.as_ref().map(conversation_from_row))
}

/// Delete a conversation (items cascade).
pub async fn delete_conversation(pool: &sqlx::PgPool, env_id: Uuid, id: Uuid) -> Result<bool> {
    let mut tx = pool.begin().await?;
    set_context(&mut tx, env_id).await?;
    let res = sqlx::query("DELETE FROM infer.conversations WHERE id = $1 AND env_id = $2")
        .bind(id)
        .bind(env_id)
        .execute(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(res.rows_affected() > 0)
}

/// Append items to a conversation.
pub async fn append_items(
    pool: &sqlx::PgPool,
    env_id: Uuid,
    conversation_id: Uuid,
    items: &[serde_json::Value],
) -> Result<Vec<ItemRow>> {
    let mut tx = pool.begin().await?;
    set_context(&mut tx, env_id).await?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(insert_item(&mut *tx, env_id, conversation_id, item).await?);
    }
    tx.commit().await?;
    Ok(out)
}

/// List a conversation's items in insertion order.
pub async fn list_items(
    pool: &sqlx::PgPool,
    env_id: Uuid,
    conversation_id: Uuid,
    limit: usize,
    ascending: bool,
) -> Result<Vec<serde_json::Value>> {
    let sql = if ascending {
        "SELECT item FROM infer.conversation_items \
          WHERE conversation_id = $1 AND env_id = $2 ORDER BY seq ASC LIMIT $3"
    } else {
        "SELECT item FROM infer.conversation_items \
          WHERE conversation_id = $1 AND env_id = $2 ORDER BY seq DESC LIMIT $3"
    };
    let mut tx = pool.begin().await?;
    set_context(&mut tx, env_id).await?;
    let rows = sqlx::query(sql)
        .bind(conversation_id)
        .bind(env_id)
        .bind(limit as i64)
        .fetch_all(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(rows
        .iter()
        .map(|r| r.get::<serde_json::Value, _>("item"))
        .collect())
}

/// The ordered items of a conversation (oldest first, bounded).
pub async fn conversation_context(
    pool: &sqlx::PgPool,
    env_id: Uuid,
    conversation_id: Uuid,
    limit: usize,
) -> Result<Vec<serde_json::Value>> {
    let mut rows = list_items(pool, env_id, conversation_id, limit, false).await?;
    rows.reverse();
    Ok(rows)
}

/// Delete one item (matched by its stored `id` field).
pub async fn delete_item(
    pool: &sqlx::PgPool,
    env_id: Uuid,
    conversation_id: Uuid,
    item_id: &str,
) -> Result<bool> {
    let mut tx = pool.begin().await?;
    set_context(&mut tx, env_id).await?;
    let res = sqlx::query(
        "DELETE FROM infer.conversation_items \
          WHERE conversation_id = $1 AND env_id = $2 AND item->>'id' = $3",
    )
    .bind(conversation_id)
    .bind(env_id)
    .bind(item_id)
    .execute(&mut *tx)
    .await?;
    tx.commit().await?;
    Ok(res.rows_affected() > 0)
}

/// Fetch one item by its stored id.
pub async fn get_item(
    pool: &sqlx::PgPool,
    env_id: Uuid,
    conversation_id: Uuid,
    item_id: &str,
) -> Result<Option<serde_json::Value>> {
    let mut tx = pool.begin().await?;
    set_context(&mut tx, env_id).await?;
    let row = sqlx::query(
        "SELECT item FROM infer.conversation_items \
          WHERE conversation_id = $1 AND env_id = $2 AND item->>'id' = $3",
    )
    .bind(conversation_id)
    .bind(env_id)
    .bind(item_id)
    .fetch_optional(&mut *tx)
    .await?;
    tx.commit().await?;
    Ok(row.map(|r| r.get::<serde_json::Value, _>("item")))
}

// ── Responses ─────────────────────────────────────────────────────────────

fn response_from_row(row: &PgRow) -> ResponseRow {
    ResponseRow {
        id: row.get("id"),
        conversation_id: row.get("conversation_id"),
        previous_response_id: row.get("previous_response_id"),
        model: row.get("model"),
        status: row.get("status"),
        instructions: row.get("instructions"),
        input_items: row.get("input_items"),
        output: row.get("output"),
        usage: row.get("usage"),
        metadata: row.get("metadata"),
        store: row.get("store"),
        created_at: unix_seconds(row.get("created_at")),
        completed_at: row
            .get::<Option<chrono::DateTime<chrono::Utc>>, _>("completed_at")
            .map(unix_seconds),
    }
}

/// The fields written for a finished turn.
pub struct NewResponse<'a> {
    /// The caller's env.
    pub env_id: Uuid,
    /// The conversation this turn belongs to.
    pub conversation_id: Option<Uuid>,
    /// The response continued from.
    pub previous_response_id: Option<Uuid>,
    /// The model name.
    pub model: &'a str,
    /// `completed` | `incomplete` | `failed`.
    pub status: &'a str,
    /// The instructions used.
    pub instructions: Option<&'a str>,
    /// This turn's input items.
    pub input_items: &'a [serde_json::Value],
    /// The ordered output items.
    pub output: &'a [serde_json::Value],
    /// Token accounting.
    pub usage: Option<serde_json::Value>,
    /// Caller metadata.
    pub metadata: &'a serde_json::Value,
    /// Whether it was persisted by request.
    pub store: bool,
}

/// Persist a response row.
pub async fn insert_response(pool: &sqlx::PgPool, new: NewResponse<'_>) -> Result<ResponseRow> {
    let mut tx = pool.begin().await?;
    set_context(&mut tx, new.env_id).await?;
    let row = sqlx::query(
        "INSERT INTO infer.responses \
            (env_id, conversation_id, previous_response_id, model, status, instructions, \
             input_items, output, usage, metadata, store, completed_at) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, \
                 CASE WHEN $5 = 'in_progress' THEN NULL ELSE now() END) \
         RETURNING *",
    )
    .bind(new.env_id)
    .bind(new.conversation_id)
    .bind(new.previous_response_id)
    .bind(new.model)
    .bind(new.status)
    .bind(new.instructions)
    .bind(serde_json::Value::Array(new.input_items.to_vec()))
    .bind(serde_json::Value::Array(new.output.to_vec()))
    .bind(new.usage)
    .bind(new.metadata)
    .bind(new.store)
    .fetch_one(&mut *tx)
    .await?;
    tx.commit().await?;
    Ok(response_from_row(&row))
}

/// Fetch one response.
pub async fn get_response(
    pool: &sqlx::PgPool,
    env_id: Uuid,
    id: Uuid,
) -> Result<Option<ResponseRow>> {
    let mut tx = pool.begin().await?;
    set_context(&mut tx, env_id).await?;
    let row = sqlx::query("SELECT * FROM infer.responses WHERE id = $1 AND env_id = $2")
        .bind(id)
        .bind(env_id)
        .fetch_optional(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(row.as_ref().map(response_from_row))
}

/// Delete one response.
pub async fn delete_response(pool: &sqlx::PgPool, env_id: Uuid, id: Uuid) -> Result<bool> {
    let mut tx = pool.begin().await?;
    set_context(&mut tx, env_id).await?;
    let res = sqlx::query("DELETE FROM infer.responses WHERE id = $1 AND env_id = $2")
        .bind(id)
        .bind(env_id)
        .execute(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(res.rows_affected() > 0)
}

/// Walk a `previous_response_id` chain and flatten it into replayable
/// items: for each turn oldest-first, its input items followed by its
/// output items. The walk is depth-bounded so a corrupted chain cannot
/// turn into an unbounded read (DESIGN.md §3 invariant 9), and it runs in
/// ONE transaction (one tenant context, one connection).
pub async fn chain_context(
    pool: &sqlx::PgPool,
    env_id: Uuid,
    previous_response_id: Uuid,
) -> Result<Vec<serde_json::Value>> {
    let mut tx = pool.begin().await?;
    set_context(&mut tx, env_id).await?;
    let mut turns: Vec<(Vec<serde_json::Value>, Vec<serde_json::Value>)> = Vec::new();
    let mut cursor = Some(previous_response_id);
    let mut seen = 0usize;
    while let Some(id) = cursor {
        if seen >= MAX_CHAIN_DEPTH {
            break;
        }
        seen += 1;
        let row = sqlx::query("SELECT * FROM infer.responses WHERE id = $1 AND env_id = $2")
            .bind(id)
            .bind(env_id)
            .fetch_optional(&mut *tx)
            .await?;
        let Some(row) = row else {
            if seen == 1 {
                tx.rollback().await.ok();
                return Err(anyhow!(
                    "previous_response_id does not resolve in this environment"
                ));
            }
            break;
        };
        let row = response_from_row(&row);
        turns.push((as_items(&row.input_items), as_items(&row.output)));
        cursor = row.previous_response_id;
    }
    tx.commit().await?;
    turns.reverse();
    let mut flat = Vec::new();
    for (input, output) in turns {
        flat.extend(input);
        flat.extend(output);
    }
    Ok(flat)
}

/// Coerce a stored JSON column into an item array.
fn as_items(value: &serde_json::Value) -> Vec<serde_json::Value> {
    match value {
        serde_json::Value::Array(items) => items.clone(),
        _ => vec![],
    }
}

/// Append the turn's input then output items to its conversation (the
/// auto-append the Responses contract promises when `conversation` is
/// set), in one transaction.
pub async fn append_turn_to_conversation(
    pool: &sqlx::PgPool,
    env_id: Uuid,
    conversation_id: Uuid,
    input_items: &[serde_json::Value],
    output: &[serde_json::Value],
) -> Result<()> {
    let mut combined: Vec<serde_json::Value> = Vec::with_capacity(input_items.len() + output.len());
    combined.extend(input_items.iter().cloned());
    combined.extend(output.iter().cloned());
    if combined.is_empty() {
        return Ok(());
    }
    append_items(pool, env_id, conversation_id, &combined).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_items_tolerates_non_arrays() {
        assert!(as_items(&serde_json::Value::Null).is_empty());
        assert_eq!(as_items(&serde_json::json!([{"type":"message"}])).len(), 1);
    }

    #[test]
    fn unix_seconds_is_seconds_not_millis() {
        let ts = chrono::DateTime::from_timestamp(1_700_000_000, 0).unwrap();
        assert_eq!(unix_seconds(ts), 1_700_000_000);
    }
}
