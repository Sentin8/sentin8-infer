// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! The chat pipeline (infer DESIGN.md §2): render the artifact's chat
//! template over the wire messages, minijinja-driven - no per-model
//! code. The template lives in the artifact's tokenizer_config; the
//! render receives the OpenAI-shaped message list plus the declared
//! tools.

use anyhow::{anyhow, Result};

use crate::wire::ChatCompletionRequest;

/// Render the chat template over the request.
///
/// The template receives `messages` (the wire list verbatim), `tools`
/// (the declared JSON-Schema functions), and `tool_choice`. Artifacts in
/// the hermes class route tool calls through the parser's block markers;
/// other templates render plain text - both flow through unchanged.
pub fn render_chat(template_source: &str, req: &ChatCompletionRequest) -> Result<String> {
    let mut env = minijinja::Environment::new();
    env.add_template("chat", template_source)
        .map_err(|e| anyhow!("chat template invalid: {e}"))?;
    let tmpl = env
        .get_template("chat")
        .map_err(|e| anyhow!("chat template lookup failed: {e}"))?;
    // minijinja's serde bridge is the explicit `Serde` wrapper (a
    // serializable type never auto-converts - the boundary is deliberate).
    let ctx = minijinja::context! {
        messages => minijinja::value::Serde(&req.messages),
        tools => minijinja::value::Serde(&req.tools),
        tool_choice => minijinja::value::Serde(&req.tool_choice),
        add_generation_prompt => true,
    };
    let rendered = tmpl
        .render(ctx)
        .map_err(|e| anyhow!("chat template render failed: {e}"))?;
    Ok(rendered)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::ChatMessage;

    fn req(messages: Vec<ChatMessage>) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: String::new(),
            messages,
            temperature: None,
            max_tokens: Some(16),
            seed: None,
            stream: false,
            stream_options: None,
            tools: vec![],
            tool_choice: None,
            stop: None,
        }
    }

    /// A llama-class template renders the roles in order.
    #[test]
    fn renders_message_list() {
        let src = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}ASSISTANT:";
        let out = render_chat(
            src,
            &req(vec![
                ChatMessage::text("system", "be brief"),
                ChatMessage::text("user", "hello"),
            ]),
        )
        .unwrap();
        assert!(out.contains("system: be brief"));
        assert!(out.contains("user: hello"));
        assert!(out.ends_with("ASSISTANT:"));
    }

    /// A malformed template is a load/render failure, never a silent
    /// passthrough (the fail-closed rule).
    #[test]
    fn malformed_template_fails() {
        assert!(render_chat(
            "{% for m in messages",
            &req(vec![ChatMessage::text("user", "hi")])
        )
        .is_err());
    }

    /// tools[] reach the template context (a chat model with declared
    /// tools must be able to render them into its prompt).
    #[test]
    fn tools_are_in_context() {
        let src = "{% if tools %}TOOLS={{ tools|length }}{% endif %}";
        let mut r = req(vec![ChatMessage::text("user", "hi")]);
        r.tools = vec![
            crate::wire::ToolDef {
                function: serde_json::json!({"name": "a"}),
            },
            crate::wire::ToolDef {
                function: serde_json::json!({"name": "b"}),
            },
        ];
        let out = render_chat(src, &r).unwrap();
        assert!(out.contains("TOOLS=2"), "got {out:?}");
    }

    /// tool_choice reaches the template context.
    #[test]
    fn tool_choice_is_in_context() {
        let src = "{% if tool_choice %}CHOICE={{ tool_choice }}{% endif %}";
        let mut r = req(vec![ChatMessage::text("user", "hi")]);
        r.tool_choice = Some("auto".into());
        let out = render_chat(src, &r).unwrap();
        assert!(out.contains("CHOICE=auto"), "got {out:?}");
    }

    /// add_generation_prompt is exposed (llama-family templates branch on
    /// it to append the assistant turn).
    #[test]
    fn generation_prompt_flag_is_set() {
        let src = "{% if add_generation_prompt %}GEN{% endif %}";
        let out = render_chat(src, &req(vec![ChatMessage::text("user", "hi")])).unwrap();
        assert!(out.contains("GEN"), "got {out:?}");
    }

    /// A system-only prompt renders without a user turn (allowed by the
    /// wire; some prompts are pure system instructions).
    #[test]
    fn system_only_renders() {
        let src = "{% for m in messages %}{{ m.role }};{% endfor %}";
        let out = render_chat(src, &req(vec![ChatMessage::text("system", "rules")])).unwrap();
        assert_eq!(out, "system;");
    }

    /// Message content with template metacharacters is escaped as data,
    /// never interpreted as template syntax (no injection).
    #[test]
    fn user_content_is_not_template_evaluated() {
        let src = "{{ messages[0].content }}";
        let out = render_chat(
            src,
            &req(vec![ChatMessage::text("user", "{{ 7*7 }} and {% raw %}")]),
        )
        .unwrap();
        // The literal text is echoed, not evaluated to "49".
        assert!(out.contains("{{ 7*7 }}"), "got {out:?}");
        assert!(!out.contains("49"), "content must not be evaluated");
    }

    /// An empty message list renders an empty (but successful) prompt -
    /// validation rejects it earlier on the real path; the renderer itself
    /// stays total.
    #[test]
    fn empty_messages_render_total() {
        let src = "{% for m in messages %}{{ m.content }}{% endfor %}done";
        assert_eq!(render_chat(src, &req(vec![])).unwrap(), "done");
    }
}
