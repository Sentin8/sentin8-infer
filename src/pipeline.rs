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
}
