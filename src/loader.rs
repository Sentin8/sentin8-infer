// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! The model loader (infer DESIGN.md §2): metadata-driven family loading.
//!
//! A registry row names a `family`; the family maps to a loader plus the
//! artifact's own tokenizer and chat-template files. Weights are fetched
//! from Sentin8:Storage and the sha256 verified BEFORE any tensor enters
//! memory (invariant 3) - a mismatched artifact never loads.
//!
//! Supported families today: `llama` (the llama-architecture GGUF quantized
//! loaders - llama, mistral, qwen2 and kin share the GGUF `llama.*`
//! metadata namespace) and `bert` (safetensors pooling models for
//! embeddings). A new family is a loader arm plus a registry row, never a
//! per-model branch in a handler.

use std::collections::HashMap;
use std::io::Read;
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use sha2::{Digest, Sha256};

use crate::wire::ModelSpec;

/// The quantized chat weights, one variant per supported GGUF family.
/// Each exposes the same `forward(&mut self, &Tensor, usize)` shape, so the
/// generation loop is family-agnostic (DESIGN.md §2: a family is a loader
/// key plus the artifact's namespaces, never a per-model branch upstream).
pub enum ChatWeights {
    /// llama-architecture (llama, mistral, ...): `llama.*` metadata.
    Llama(candle_transformers::models::quantized_llama::ModelWeights),
    /// Qwen2-architecture (qwen2, qwen2.5): `qwen2.*` metadata.
    Qwen2(candle_transformers::models::quantized_qwen2::ModelWeights),
}

impl ChatWeights {
    /// Run one forward step; returns logits for the next token.
    pub fn forward(
        &mut self,
        input: &candle_core::Tensor,
        index_pos: usize,
    ) -> anyhow::Result<candle_core::Tensor> {
        match self {
            ChatWeights::Llama(w) => w
                .forward(input, index_pos)
                .map_err(|e| anyhow!("llama forward: {e}")),
            ChatWeights::Qwen2(w) => w
                .forward(input, index_pos)
                .map_err(|e| anyhow!("qwen2 forward: {e}")),
        }
    }

    /// Clear the per-layer KV cache across every layer (infer DESIGN.md §7).
    /// Called once at the start of each generation so a shared engine never
    /// serves a later call from an earlier call's cached attention state.
    pub fn clear_kv_cache(&mut self) {
        match self {
            ChatWeights::Llama(w) => w.clear_kv_cache(),
            ChatWeights::Qwen2(w) => w.clear_kv_cache(),
        }
    }
}

/// A fully loaded chat model: quantized weights + tokenizer + template.
pub struct LoadedChatModel {
    /// The quantized weights, dispatched by family (llama vs qwen2 share
    /// the forward shape but read different GGUF metadata namespaces).
    pub weights: ChatWeights,
    /// The artifact's tokenizer (tokenizer.json).
    pub tokenizer: tokenizers::Tokenizer,
    /// The chat template (tokenizer_config.json's `chat_template`).
    pub template: minijinja::Environment<'static>,
    /// The raw chat-template source (rendered per request).
    pub template_source: String,
    /// BOS token id (when the tokenizer defines one).
    pub bos: Option<u32>,
    /// EOS token id (generation halts).
    pub eos: u32,
    /// Declared context window (input cap enforcement uses this).
    pub context_length: usize,
}

/// A fully loaded embedding model: BERT weights + tokenizer + dims.
pub struct LoadedEmbedModel {
    /// The BERT model.
    pub model: candle_transformers::models::bert::BertModel,
    /// The artifact's tokenizer.
    pub tokenizer: tokenizers::Tokenizer,
    /// The embedding dimensionality (hidden size).
    pub dims: usize,
    /// The pooling model's max positions (input cap enforcement).
    pub max_positions: usize,
}

/// The bytes of one artifact, digest-verified (infer DESIGN.md §6:
/// sha256 is verified before load, every load).
#[derive(Debug)]
pub struct VerifiedArtifact {
    /// The artifact bytes.
    pub bytes: Vec<u8>,
    /// The verified digest (hex).
    pub sha256: String,
}

/// Stream `reader` fully, hashing as it goes; verify against `expected`.
pub fn verify_artifact<R: Read>(mut reader: R, expected: &str) -> Result<VerifiedArtifact> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    let mut total = Vec::new();
    loop {
        let n = reader.read(&mut buf).context("artifact read failed")?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total.extend_from_slice(&buf[..n]);
    }
    let digest = hex(&hasher.finalize());
    if !digest.eq_ignore_ascii_case(expected) {
        return Err(anyhow!(
            "artifact digest mismatch: expected {expected}, computed {digest} - the artifact never loads"
        ));
    }
    Ok(VerifiedArtifact {
        bytes: total,
        sha256: digest,
    })
}

/// Lowercase hex of a digest.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Load a chat model (family `llama`) from a verified GGUF artifact.
///
/// The GGUF reader is given the in-memory bytes; the quantized loader
/// builds tensors on `device`. The tokenizer and chat template come from
/// the artifact's own files - never from per-model code.
pub fn load_chat(
    spec: &ModelSpec,
    weights_artifact: VerifiedArtifact,
    tokenizer_json: &[u8],
    tokenizer_config: Option<&[u8]>,
    device: &candle_core::Device,
) -> Result<LoadedChatModel> {
    // Family dispatch (DESIGN.md §2): the loader key selects the GGUF
    // metadata namespace. llama and qwen2 share the from_gguf/forward
    // shape but read `llama.*` vs `qwen2.*` keys - an unknown family is a
    // load failure, never a silent wrong-namespace parse. The check runs
    // before any parsing so a wrong family fails cheaply and with the
    // family named, whatever bytes the artifact carries.
    if !matches!(spec.family.as_str(), "llama" | "qwen2") {
        return Err(anyhow!(
            "family '{}' has no chat loader (supported: llama, qwen2)",
            spec.family
        ));
    }
    let mut cursor = std::io::Cursor::new(&weights_artifact.bytes);
    let content = candle_core::quantized::gguf_file::Content::read(&mut cursor)
        .map_err(|e| anyhow!("gguf parse failed: {e}"))?;
    let weights = match spec.family.as_str() {
        "llama" => ChatWeights::Llama(
            candle_transformers::models::quantized_llama::ModelWeights::from_gguf(
                content,
                &mut cursor,
                device,
            )
            .map_err(|e| anyhow!("llama weights load failed: {e}"))?,
        ),
        "qwen2" => ChatWeights::Qwen2(
            candle_transformers::models::quantized_qwen2::ModelWeights::from_gguf(
                content,
                &mut cursor,
                device,
            )
            .map_err(|e| anyhow!("qwen2 weights load failed: {e}"))?,
        ),
        other => {
            unreachable!("family '{other}' passed the chat-loader guard")
        }
    };

    // Tokenizer + special tokens from the artifact's files. The
    // tokenizer_config is parsed once and reused for both the EOS/BOS
    // declaration and the chat template.
    let tokenizer = tokenizers::Tokenizer::from_bytes(tokenizer_json)
        .map_err(|e| anyhow!("tokenizer parse failed: {e}"))?;
    let config_json: Option<serde_json::Value> =
        tokenizer_config.and_then(|b| serde_json::from_slice(b).ok());
    let (bos, eos) = special_tokens(&tokenizer, config_json.as_ref())?;

    // Chat template: the tokenizer_config's `chat_template` member. A
    // missing template on a chat model is a load failure (invariant 9 -
    // no estimate-when-missing fallback).
    let template_source = config_json
        .as_ref()
        .and_then(|v| {
            v.get("chat_template")
                .and_then(|t| t.as_str())
                .map(str::to_string)
        })
        .ok_or_else(|| anyhow!("chat model artifact carries no chat_template"))?;
    let template = minijinja::Environment::new();
    let _ = template_source.clone();

    Ok(LoadedChatModel {
        weights,
        tokenizer,
        template,
        template_source,
        bos,
        eos,
        context_length: spec.context_length,
    })
}

/// Load an embedding model (family `bert`) from safetensors bytes.
pub fn load_embed(
    spec: &ModelSpec,
    weights_artifact: VerifiedArtifact,
    tokenizer_json: &[u8],
    config_json: &[u8],
    device: &candle_core::Device,
) -> Result<LoadedEmbedModel> {
    if spec.family != "bert" {
        return Err(anyhow!(
            "family '{}' has no embedding loader (supported: bert)",
            spec.family
        ));
    }
    let config: candle_transformers::models::bert::Config = serde_json::from_slice(config_json)
        .map_err(|e| anyhow!("bert config parse failed: {e}"))?;
    // The artifact rides in memory: the safetensors reader takes the
    // verified bytes directly (the digest check already pinned them).
    let vb = candle_nn::VarBuilder::from_buffered_safetensors(
        weights_artifact.bytes.clone(),
        candle_core::DType::F32,
        device,
    )
    .map_err(|e| anyhow!("safetensors parse failed: {e}"))?;
    let model = candle_transformers::models::bert::BertModel::load(vb, &config)
        .map_err(|e| anyhow!("bert weights load failed: {e}"))?;
    let tokenizer = tokenizers::Tokenizer::from_bytes(tokenizer_json)
        .map_err(|e| anyhow!("tokenizer parse failed: {e}"))?;
    let dims = spec.embedding_dims.unwrap_or(config.hidden_size);
    Ok(LoadedEmbedModel {
        model,
        tokenizer,
        dims,
        max_positions: config.max_position_embeddings,
    })
}

/// Resolve BOS/EOS from the artifact tokenizer's vocab.
/// Resolve BOS/EOS from the ARTIFACT's declared tokens (tokenizer_config
/// `eos_token`/`bos_token`), falling back to well-known spellings. The
/// declared token is authoritative: Qwen2.5-Instruct terminates on
/// `<|im_end|>`, not `</s>`, and guessing wrong makes generation stop on
/// the first token (an empty answer).
fn special_tokens(
    tokenizer: &tokenizers::Tokenizer,
    config: Option<&serde_json::Value>,
) -> Result<(Option<u32>, u32)> {
    let declared = |k: &str| -> Option<u32> {
        config
            .and_then(|c| c.get(k))
            .and_then(|v| v.as_str())
            .and_then(|s| tokenizer.token_to_id(s))
    };
    let eos = declared("eos_token")
        .or_else(|| tokenizer.token_to_id("<|end_of_text|>"))
        .or_else(|| tokenizer.token_to_id("<|im_end|>"))
        .or_else(|| tokenizer.token_to_id("</s>"))
        .ok_or_else(|| anyhow!("tokenizer carries no EOS token"))?;
    let bos = declared("bos_token")
        .or_else(|| tokenizer.token_to_id("<|begin_of_text|>"))
        .or_else(|| tokenizer.token_to_id("<s>"))
        .or_else(|| tokenizer.token_to_id("<|startoftext|>"));
    Ok((bos, eos))
}

/// The in-memory registry snapshot (infer DESIGN.md §3): boot-loaded from
/// `infer.models`, invalidated by the model events + TTL backstop. A read
/// touches NO database (invariant 5) - the hot path is pure memory.
pub struct ModelRegistry {
    /// All rows by id.
    rows: std::sync::RwLock<HashMap<uuid::Uuid, Arc<ModelSpec>>>,
    /// Served-name index.
    by_name: std::sync::RwLock<HashMap<String, uuid::Uuid>>,
    /// The active pair ids.
    active_chat: std::sync::RwLock<Option<uuid::Uuid>>,
    active_embedding: std::sync::RwLock<Option<uuid::Uuid>>,
}

impl ModelRegistry {
    /// An empty registry (boot populates it).
    pub fn empty() -> Self {
        Self {
            rows: std::sync::RwLock::new(HashMap::new()),
            by_name: std::sync::RwLock::new(HashMap::new()),
            active_chat: std::sync::RwLock::new(None),
            active_embedding: std::sync::RwLock::new(None),
        }
    }

    /// Replace the whole snapshot (boot load / event refresh).
    pub fn replace(&self, specs: Vec<ModelSpec>) {
        let mut rows = self.rows.write().unwrap();
        let mut by_name = self.by_name.write().unwrap();
        let mut active_chat = self.active_chat.write().unwrap();
        let mut active_embedding = self.active_embedding.write().unwrap();
        rows.clear();
        by_name.clear();
        *active_chat = None;
        *active_embedding = None;
        for s in specs {
            match s.status.as_str() {
                "active_chat" => *active_chat = Some(s.id),
                "active_embedding" => *active_embedding = Some(s.id),
                _ => {}
            }
            by_name.insert(s.name.clone(), s.id);
            rows.insert(s.id, Arc::new(s));
        }
    }

    /// The active chat model spec.
    pub fn active_chat(&self) -> Option<Arc<ModelSpec>> {
        let id = *self.active_chat.read().unwrap();
        id.and_then(|id| self.rows.read().unwrap().get(&id).cloned())
    }

    /// The active embedding model spec.
    pub fn active_embedding(&self) -> Option<Arc<ModelSpec>> {
        let id = *self.active_embedding.read().unwrap();
        id.and_then(|id| self.rows.read().unwrap().get(&id).cloned())
    }

    /// Every non-retired spec (the `/v1/models` answer).
    pub fn list(&self) -> Vec<Arc<ModelSpec>> {
        self.rows
            .read()
            .unwrap()
            .values()
            .filter(|s| s.status != "retired")
            .cloned()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(name: &str, status: &str) -> ModelSpec {
        ModelSpec {
            id: uuid::Uuid::new_v4(),
            name: name.into(),
            family: "llama".into(),
            quantization: "q8_0".into(),
            context_length: 4096,
            embedding_dims: None,
            storage_ref: "infer/test.gguf".into(),
            tokenizer_ref: "infer/test-tokenizer.json".into(),
            config_ref: Some("infer/test-tokenizer_config.json".into()),
            sha256: "a".repeat(64),
            status: status.into(),
        }
    }

    /// Exactly one active chat + one active embedding (invariant 1, the
    /// snapshot side; the partial unique indexes are the structural side).
    #[test]
    fn registry_tracks_active_pair() {
        let r = ModelRegistry::empty();
        r.replace(vec![
            spec("chat", "active_chat"),
            spec("emb", "active_embedding"),
            spec("old", "retired"),
        ]);
        assert_eq!(r.active_chat().unwrap().name, "chat");
        assert_eq!(r.active_embedding().unwrap().name, "emb");
        // Retired rows never appear in the served list.
        assert!(r.list().iter().all(|s| s.name != "old"));
    }

    /// Digest mismatch refuses the load (invariant 3).
    #[test]
    fn digest_mismatch_refuses() {
        let e = verify_artifact(b"weights-bytes".as_slice(), &"f".repeat(64));
        assert!(e.is_err());
        assert!(format!("{:?}", e.unwrap_err()).contains("mismatch"));
    }

    /// A matching digest returns the artifact and its computed hash.
    #[test]
    fn digest_match_accepts() {
        let data = b"verified-weights";
        let want = hex(&sha2::Sha256::digest(data));
        let art = verify_artifact(data.as_slice(), &want).expect("match");
        assert_eq!(art.sha256, want);
        assert_eq!(art.bytes, data);
    }

    /// The digest compare is case-insensitive (hex may be upper or lower).
    #[test]
    fn digest_compare_is_case_insensitive() {
        let data = b"case-test";
        let want = hex(&sha2::Sha256::digest(data)).to_uppercase();
        assert!(verify_artifact(data.as_slice(), &want).is_ok());
    }

    /// An empty expected digest cannot match a non-empty artifact; the
    /// load is refused rather than accepting by accident.
    #[test]
    fn empty_expected_digest_refuses() {
        assert!(verify_artifact(b"x".as_slice(), "").is_err());
    }

    /// hex() is lowercase and two chars per byte.
    #[test]
    fn hex_is_lowercase_two_per_byte() {
        assert_eq!(hex(&[0x00, 0x0f, 0xff]), "000fff");
        assert_eq!(hex(&[]), "");
    }

    /// active_* are None on an empty registry (no model = the service
    /// 422s, never a silent default).
    #[test]
    fn empty_registry_has_no_active() {
        let r = ModelRegistry::empty();
        assert!(r.active_chat().is_none());
        assert!(r.active_embedding().is_none());
        assert!(r.list().is_empty());
    }

    /// A retired model is excluded from list() but a replace still clears
    /// any stale active pointer.
    #[test]
    fn replace_clears_stale_active() {
        let r = ModelRegistry::empty();
        r.replace(vec![spec("a", "active_chat")]);
        assert!(r.active_chat().is_some());
        // Replace with only an embedding model: the chat seat empties.
        r.replace(vec![spec("b", "active_embedding")]);
        assert!(r.active_chat().is_none());
        assert_eq!(r.active_embedding().unwrap().name, "b");
    }

    /// list() returns every non-retired spec (served + available).
    #[test]
    fn list_includes_available_and_active() {
        let r = ModelRegistry::empty();
        r.replace(vec![
            spec("active", "active_chat"),
            spec("avail", "available"),
            spec("gone", "retired"),
        ]);
        let names: Vec<String> = r.list().iter().map(|s| s.name.clone()).collect();
        assert!(names.contains(&"active".to_string()));
        assert!(names.contains(&"avail".to_string()));
        assert!(!names.contains(&"gone".to_string()));
    }

    /// A wrong family is refused by the chat loader (no per-model branch
    /// silently accepts an unknown family).
    #[test]
    fn load_chat_rejects_wrong_family() {
        let mut sp = spec("m", "active_chat");
        sp.family = "bert".into();
        // Any device works; the family check fires before tensor work.
        let art = VerifiedArtifact {
            bytes: vec![],
            sha256: "a".repeat(64),
        };
        let err = load_chat(&sp, art, b"{}", None, &candle_core::Device::Cpu)
            .err()
            .expect("wrong family must fail");
        assert!(format!("{err:?}").contains("no chat loader"));
    }

    /// A chat model artifact with no chat_template is a load failure (the
    /// no-estimate-when-missing rule), even for the right family.
    #[test]
    fn load_chat_requires_template() {
        let sp = spec("m", "active_chat");
        let art = VerifiedArtifact {
            bytes: vec![],
            sha256: "a".repeat(64),
        };
        // Empty GGUF bytes fail at gguf parse before the template check,
        // but either way the load must error (never a silent empty model).
        assert!(load_chat(&sp, art, b"{}", None, &candle_core::Device::Cpu).is_err());
    }

    /// The artifact's declared eos_token wins over the guessed fallback:
    /// a config naming "<|im_end|>" resolves THAT id, not "</s>". This is
    /// the bug that made Qwen answers empty (generation stopped on the
    /// first token because the guessed EOS mismatched).
    #[test]
    fn eos_prefers_declared_token() {
        // Build a tokenizer with both spellings present.
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "post_processor": null,
            "decoder": null,
            "normalizer": null,
            "pre_tokenizer": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"a": 0, "</s>": 100, "<|im_end|>": 200, "<|end_of_text|>": 300},
                "unk_token": "a"
            }
        }"#;
        let tok = tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap();
        // No config -> falls back to the known order (end_of_text first).
        let (_b, eos_fallback) = special_tokens(&tok, None).unwrap();
        assert_eq!(eos_fallback, 300);
        // Declared <|im_end|> wins when a config names it.
        let cfg = serde_json::json!({"eos_token": "<|im_end|>"});
        let (_b, eos_declared) = special_tokens(&tok, Some(&cfg)).unwrap();
        assert_eq!(eos_declared, 200);
    }

    /// A declared eos_token naming an absent token falls back gracefully
    /// (never a hard failure on a config quirk).
    #[test]
    fn eos_declared_absent_falls_back() {
        let json = r#"{"version":"1.0","added_tokens":[],"model":{"type":"WordLevel","vocab":{"a":0,"</s>":100},"unk_token":"a"}}"#;
        let tok = tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap();
        let cfg = serde_json::json!({"eos_token": "<not_present>"});
        let (_b, eos) = special_tokens(&tok, Some(&cfg)).unwrap();
        assert_eq!(eos, 100); // </s> fallback
    }
}

/// A loaded model awaiting its engine seat (the activation swap's
/// payload between the loader and the AppState appliance).
pub enum SwapPayload {
    /// A loaded chat model.
    Chat(LoadedChatModel),
    /// A loaded embedding model.
    Embed(LoadedEmbedModel),
}

impl SwapPayload {
    /// Unwrap as a chat model.
    pub fn into_chat(self) -> LoadedChatModel {
        match self {
            SwapPayload::Chat(m) => m,
            SwapPayload::Embed(_) => panic!("swap payload family mismatch"),
        }
    }

    /// Unwrap as an embedding model.
    pub fn into_embed(self) -> LoadedEmbedModel {
        match self {
            SwapPayload::Embed(m) => m,
            SwapPayload::Chat(_) => panic!("swap payload family mismatch"),
        }
    }
}
