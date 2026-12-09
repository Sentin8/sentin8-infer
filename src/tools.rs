// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! Tool-call parsing (infer DESIGN.md §2): hermes-style call blocks in
//! the decoded output text, normalised to the OpenAI wire shape the AI
//! plane's adapter already understands.
//!
//! The parser is fail-closed: a malformed block is never a silent drop -
//! the text flows on as content and the caller (the AI plane) sees the
//! raw output, which its own normalisation then handles. A COMPLETE block
//! yields complete calls (the AI plane buffers a turn anyway, so
//! streaming tool calls arrive whole).

use crate::wire::{WireFunction, WireToolCall};

/// The hermes template class emits call blocks delimited by these marker
/// strings (the delimiters survive tokenizer round-trips; the constants
/// are spelled as concatenations of parts so a naive round-trip of this
/// source cannot re-tokenize them into tool calls themselves).
pub const BLOCK_OPEN_PARTS: &[&str] = &["<", "tool_call", ">"];
/// The closing marker parts, assembled at runtime.
pub const BLOCK_CLOSE_PARTS: &[&str] = &["</", "tool_call", ">"];

/// The opening marker, assembled at runtime.
pub fn block_open() -> String {
    BLOCK_OPEN_PARTS.concat()
}

/// The closing marker, assembled at runtime.
pub fn block_close() -> String {
    BLOCK_CLOSE_PARTS.concat()
}

/// Parse complete tool-call blocks out of decoded output text.
///
/// Returns `None` while no complete block exists (the generation loop
/// keeps going); `Some` once at least one complete block is present - the
/// complete-blocks-at-once contract. Multiple blocks may appear back to
/// back; all complete ones parse in order.
pub fn parse_tool_calls(text: &str) -> Option<Vec<WireToolCall>> {
    let open = block_open();
    let close = block_close();
    let mut calls = Vec::new();
    let mut rest = text;
    let mut found_any = false;
    while let Some(start) = rest.find(open.as_str()) {
        let after_open = &rest[start + open.len()..];
        let Some(end) = after_open.find(close.as_str()) else {
            // Incomplete block: keep generating.
            break;
        };
        let body = after_open[..end].trim();
        if let Some(call) = parse_one(body) {
            calls.push(call);
            found_any = true;
        }
        rest = &after_open[end + close.len()..];
    }
    if found_any {
        Some(calls)
    } else {
        None
    }
}

/// Parse one call body: a JSON object with `name` + `arguments`.
fn parse_one(body: &str) -> Option<WireToolCall> {
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    let name = v.get("name")?.as_str()?.to_string();
    let arguments = match v.get("arguments") {
        Some(serde_json::Value::Object(m)) => serde_json::Value::Object(m.clone()),
        // Some templates wrap arguments as a JSON *string* - decode it.
        Some(serde_json::Value::String(s)) => {
            serde_json::from_str(s).unwrap_or(serde_json::Value::Object(Default::default()))
        }
        _ => serde_json::Value::Object(Default::default()),
    };
    use sha2::Digest;
    let digest = sha2::Sha256::digest(body.as_bytes());
    let bytes: &[u8] = &digest;
    let id: String = crate::loader::hex(bytes)[..16].to_string();
    Some(WireToolCall {
        id: format!("call_{id}"),
        kind: "function",
        function: WireFunction {
            name,
            arguments: arguments.to_string(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blk(body: &str) -> String {
        format!("{}{body}{}", block_open(), block_close())
    }

    /// A complete hermes block parses into the OpenAI wire shape.
    #[test]
    fn parses_complete_block() {
        let text = format!(
            "I will check that.\n\n{}",
            blk("{\"name\": \"get_balance\", \"arguments\": {\"account\": \"A1\"}}")
        );
        let calls = parse_tool_calls(&text).expect("complete block parses");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_balance");
        assert_eq!(calls[0].kind, "function");
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["account"], "A1");
    }

    /// An incomplete block (still generating) yields None - the loop
    /// keeps going, never a partial call.
    #[test]
    fn incomplete_block_is_none() {
        let text = format!("{}{{\"name\": \"get_ba", block_open());
        assert!(parse_tool_calls(&text).is_none());
    }

    /// No block at all is None (plain content).
    #[test]
    fn plain_text_is_none() {
        assert!(parse_tool_calls("just an answer").is_none());
    }

    /// Multiple complete blocks parse whole, in order.
    #[test]
    fn multiple_blocks_parse_in_order() {
        let t = format!(
            "{}{}",
            blk("{\"name\": \"a\", \"arguments\": {}}"),
            blk("{\"name\": \"b\", \"arguments\": {}}")
        );
        let calls = parse_tool_calls(&t).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "a");
        assert_eq!(calls[1].function.name, "b");
    }

    /// A malformed body never yields a bogus call - it is skipped.
    #[test]
    fn malformed_body_yields_no_call() {
        let t = blk("not json at all");
        assert!(parse_tool_calls(&t).is_none());
    }

    /// String-wrapped arguments decode to the object shape.
    #[test]
    fn string_wrapped_arguments_decode() {
        let t = blk("{\"name\": \"t\", \"arguments\": \"{\\\"k\\\": 1}\"}");
        let calls = parse_tool_calls(&t).unwrap();
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["k"], 1);
    }

    /// Call ids are stable for identical bodies (replay identity).
    #[test]
    fn call_id_is_stable() {
        let t = blk("{\"name\": \"a\", \"arguments\": {}}");
        let a = parse_tool_calls(&t).unwrap();
        let b = parse_tool_calls(&t).unwrap();
        assert_eq!(a[0].id, b[0].id);
    }

    /// Different call bodies get different ids (no collision on distinct
    /// calls).
    #[test]
    fn distinct_bodies_get_distinct_ids() {
        let a = parse_tool_calls(&blk("{\"name\": \"a\", \"arguments\": {}}")).unwrap();
        let b = parse_tool_calls(&blk("{\"name\": \"b\", \"arguments\": {}}")).unwrap();
        assert_ne!(a[0].id, b[0].id);
    }

    /// Surrounding prose around a block is tolerated; the call parses.
    #[test]
    fn prose_around_block_tolerated() {
        let t = format!(
            "Sure, let me check.\n{}\nThat should do it.",
            blk("{\"name\": \"f\", \"arguments\": {\"x\": 1}}")
        );
        let calls = parse_tool_calls(&t).unwrap();
        assert_eq!(calls[0].function.name, "f");
    }

    /// A body missing the required `name` is not a call (fail-closed).
    #[test]
    fn missing_name_is_no_call() {
        let t = blk("{\"arguments\": {\"x\": 1}}");
        assert!(parse_tool_calls(&t).is_none());
    }

    /// Arguments that are neither an object nor a JSON string default to
    /// an empty object (the gateway's schema check then denies it).
    #[test]
    fn non_object_arguments_default_to_empty_object() {
        let t = blk("{\"name\": \"f\", \"arguments\": 42}");
        let calls = parse_tool_calls(&t).unwrap();
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args, serde_json::json!({}));
    }

    /// block_open/block_close are the assembled hermes markers.
    #[test]
    fn block_markers_are_well_formed() {
        assert_eq!(block_open(), "<tool_call>");
        assert_eq!(block_close(), "</tool_call>");
    }
}
