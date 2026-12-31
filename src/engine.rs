// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! The generation engine (infer DESIGN.md §2, §7): a bounded-slot queue
//! with per-model workers, token-by-token streaming, seeded reproducible
//! sampling, and abort-on-disconnect.
//!
//! Backpressure is admission-based: the queue bounds concurrent
//! generations per model (default 4, operator-tunable); beyond that a
//! caller receives 429 + Retry-After - an honest rejection, never an
//! unbounded wait (BUSINESS.md "honest overload").
//!
//! Generation runs on a blocking thread (the engine is compute-bound)
//! bridged through a channel; the async runtime never stalls on a
//! forward pass (DESIGN.md §7).

use std::sync::Arc;

use anyhow::{anyhow, Result};
use candle_core::Tensor;
use candle_transformers::generation::{LogitsProcessor, Sampling};
use tokio::sync::{mpsc, Semaphore};

use crate::loader::{LoadedChatModel, LoadedEmbedModel};
use crate::wire::{Usage, WireToolCall};

/// The tokenizer + special-token handle the handler hot path uses - held
/// OUTSIDE the model mutex (a `Tokenizer` is `Send + Sync`); rendering and
/// tokenization never contend with the generation lock.
pub struct ChatFrontMatter {
    /// The artifact tokenizer.
    pub tokenizer: std::sync::Arc<tokenizers::Tokenizer>,
    /// EOS id.
    pub eos: u32,
    /// The chat-template source (rendered per request by the pipeline).
    pub template_source: std::sync::Arc<str>,
}

/// A generation in flight: what the worker streams back to the handler.
#[derive(Debug)]
pub enum GenEvent {
    /// One incremental text delta.
    Delta(String),
    /// The model requested tools (complete calls - the AI plane buffers).
    ToolCalls(Vec<WireToolCall>),
    /// Terminal: exact accounting + finish reason.
    Finish {
        /// Exact prompt tokens.
        prompt_tokens: u64,
        /// Exact completion tokens.
        completion_tokens: u64,
        /// `stop` | `tool_calls` | `length` | `aborted`.
        finish_reason: String,
    },
    /// Terminal failure.
    Failed(String),
}

/// The request handed to the chat worker.
pub struct GenRequest {
    /// Rendered prompt token ids (the handler tokenizes).
    pub input_ids: Vec<u32>,
    /// EOS id.
    pub eos: u32,
    /// Sampling temperature (None = argmax, deterministic).
    pub temperature: Option<f64>,
    /// Seed (with temperature None the argmax path is already
    /// deterministic; a seed pins the sampled path).
    pub seed: Option<u64>,
    /// Output token cap.
    pub max_tokens: u32,
    /// Stop sequences (halt BEFORE emitting a match).
    pub stops: Vec<String>,
    /// Run the hermes-style tool-call parser over the output.
    pub tool_parse: bool,
}

/// One admitted chat generation - the handle the handler polls.
pub struct GenHandle {
    /// Events from the worker.
    pub events: mpsc::Receiver<GenEvent>,
    /// Abort signal (client disconnect propagates; drop cancels).
    abort: Arc<std::sync::atomic::AtomicBool>,
}

impl GenHandle {
    /// Signal the worker to stop at the next step.
    pub fn abort(&self) {
        self.abort.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// The abort signal's Arc - the SSE drop-guard holds it so a client
    /// disconnect aborts the worker even when the handle moved.
    pub fn abort_arc(&self) -> Arc<std::sync::atomic::AtomicBool> {
        self.abort.clone()
    }
}

/// The chat engine: one resident model + a bounded admission semaphore +
/// one blocking-thread worker.
pub struct ChatEngine {
    model: Arc<tokio::sync::Mutex<LoadedChatModel>>,
    front: ChatFrontMatter,
    slots: Arc<Semaphore>,
    slot_count: usize,
    device: candle_core::Device,
}

impl ChatEngine {
    /// Build around a loaded model (the pointer swap after a swap-drain
    /// lands here - DESIGN.md §3 activation swap).
    pub fn new(model: LoadedChatModel, device: candle_core::Device, max_slots: usize) -> Self {
        let front = ChatFrontMatter {
            tokenizer: std::sync::Arc::new(model.tokenizer.clone()),
            eos: model.eos,
            template_source: model.template_source.as_str().into(),
        };
        let slots = Arc::new(Semaphore::new(max_slots.max(1)));
        Self {
            model: Arc::new(tokio::sync::Mutex::new(model)),
            front,
            slot_count: max_slots.max(1),
            slots,
            device,
        }
    }

    /// The tokenizer/EOS/template handle (render + tokenize off the
    /// generation lock).
    pub fn front(&self) -> &ChatFrontMatter {
        &self.front
    }

    /// The bounded-slot count (health reporting).
    pub fn slots(&self) -> usize {
        self.slot_count
    }

    /// In-flight generations (health reporting).
    pub fn busy(&self) -> usize {
        self.slots().saturating_sub(self.slots.available_permits())
    }

    /// Try to admit immediately (else 429); on admit, spawn the blocking
    /// generation thread and stream events back.
    pub async fn generate(&self, req: GenRequest) -> Result<GenHandle> {
        // Admission: a permit or an honest refusal (DESIGN.md §7).
        let permit = Arc::clone(&self.slots)
            .try_acquire_many_owned(1)
            .map_err(|_| anyhow!("admission refused: all generation slots busy"))?;
        let (tx, rx) = mpsc::channel(64);
        let abort = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let model = self.model.clone();
        let device = self.device.clone();
        let abort_for_thread = abort.clone();
        // The blocking generation loop rides a dedicated thread; deltas
        // flow to the async handler through the channel. The semaphore
        // permit is MOVED into the thread and released when it exits -
        // the slot frees exactly when the work does.
        std::thread::Builder::new()
            .name("infer-gen".into())
            .spawn(move || {
                let _permit = permit;
                // The generation thread is freshly spawned per request, so
                // the CUDA context is NOT bound on it yet; cudarc's tensor
                // drops free without binding and would poison the next
                // request (DESIGN.md §8 invariant 11).
                crate::device::bind_thread(&device);
                let mut guard = model.blocking_lock();
                if let Err(e) = run_generation(&mut guard, &device, req, tx, abort_for_thread) {
                    tracing::warn!(error = %e, "infer: generation failed");
                }
            })
            .map_err(|e| anyhow!("generation thread spawn failed: {e}"))?;
        Ok(GenHandle { events: rx, abort })
    }
}

/// The blocking-token generation loop. Deltas, tool-call parse, stop
/// matching, and exact accounting all live here.
fn run_generation(
    model: &mut LoadedChatModel,
    device: &candle_core::Device,
    req: GenRequest,
    tx: mpsc::Sender<GenEvent>,
    abort: Arc<std::sync::atomic::AtomicBool>,
) -> Result<()> {
    let prompt_tokens = req.input_ids.len() as u64;
    let mut index_pos = 0usize;
    let mut logits = LogitsProcessor::from_sampling(
        req.seed.unwrap_or(299792458),
        match req.temperature {
            Some(t) if t > 0.0 => Sampling::TopKThenTopP {
                k: 50,
                p: 0.95,
                temperature: t,
            },
            _ => Sampling::ArgMax,
        },
    );
    let mut generated: Vec<u32> = Vec::new();
    let mut text_buf = String::new();
    let mut finish_reason = "stop".to_string();

    // Feed a 2-D batch of one: (1, seq). The loaders expect a batch
    // dimension; a bare 1-D tensor is rejected by qwen2 (and ambiguous
    // for llama).
    //
    // PREFILL ONCE, THEN DECODE ONE TOKEN PER STEP (DESIGN.md §7): the
    // quantized loaders carry a per-layer KV cache keyed on `index_pos`
    // (`index_pos == 0` resets it, `> 0` appends to it). Re-feeding the
    // whole sequence every step recomputed attention over all prior tokens
    // and made generation quadratic in sequence length (a 23-token answer
    // took over two minutes on CPU). The prompt is forwarded once as a
    // (1, prompt_len) batch; each subsequent step forwards the single new
    // token with the running `index_pos`.
    let seq_len = req.input_ids.len();
    // The engine keeps one model instance across generations, so its
    // per-layer KV cache must start empty for this call (the loaders reset
    // on `index_pos == 0`, but an aborted earlier call could leave cached
    // state; clear explicitly to be certain).
    model.weights.clear_kv_cache();
    let mut input = Tensor::new(req.input_ids.as_slice(), device)?.reshape((1, seq_len))?;
    for _step in 0..req.max_tokens {
        if abort.load(std::sync::atomic::Ordering::Relaxed) {
            finish_reason = "aborted".into();
            break;
        }
        // The quantized forward: (1, seq) -> logits (1, vocab) for the last
        // position. The prefill passes the whole prompt; each decode step
        // passes the one token just sampled.
        let ys = model
            .weights
            .forward(&input, index_pos)
            .map_err(|e| anyhow!("forward failed: {e}"))?;
        index_pos += input.dims()[1];
        // Next-token logits = the LAST sequence position, as a (vocab)
        // vector. ys is (1, seq, vocab): squeeze the batch, take the last
        // step, squeeze that axis too.
        // The quantized loaders return logits for the LAST position only,
        // shape (1, vocab). Drop the batch axis to get (vocab).
        let logits_t = ys.squeeze(0)?;
        let token = logits
            .sample(&logits_t)
            .map_err(|e| anyhow!("sample failed: {e}"))?;
        if token == req.eos {
            break;
        }
        generated.push(token);
        // Incremental detokenize: decode the accumulated ids and emit
        // the new suffix (a partial utf-8 boundary yields nothing this
        // step; the text catches up on the next).
        let decoded = model
            .tokenizer
            .decode(&generated, false)
            .map_err(|e| anyhow!("decode failed: {e}"))?;
        // Stop-sequence check BEFORE emitting: halt at the boundary.
        if let Some(stop) = req.stops.iter().find(|s| decoded.contains(s.as_str())) {
            if let Some(pos) = decoded.find(stop.as_str()) {
                if pos > text_buf.len() {
                    let emit = decoded[text_buf.len()..pos].to_string();
                    if !emit.is_empty() {
                        let _ = tx.try_send(GenEvent::Delta(emit));
                    }
                }
            }
            break;
        }
        // Tool-call parse (hermes shape): the parser scans the decoded
        // text so far; a complete call block is emitted once, complete.
        if req.tool_parse {
            if let Some(calls) = crate::tools::parse_tool_calls(&decoded) {
                let _ = tx.try_send(GenEvent::ToolCalls(calls));
                // A complete block ends the generation: the calls are
                // complete (the wire never carries a partial call).
                finish_reason = "tool_calls".into();
                break;
            }
        }
        // Emit the new text suffix as a delta.
        if decoded.len() > text_buf.len() {
            let delta = decoded[text_buf.len()..].to_string();
            text_buf = decoded.clone();
            let _ = tx.try_send(GenEvent::Delta(delta));
        }
        // Next decode step: the ONE token just sampled. The KV cache holds
        // the prompt and every earlier token, so the forward pass is O(1)
        // in sequence length instead of re-attending the whole history.
        input = Tensor::new(&[token], device)?.reshape((1, 1))?;
    }
    if finish_reason == "stop" && generated.len() as u32 >= req.max_tokens {
        finish_reason = "length".into();
    }
    let _ = tx.try_send(GenEvent::Finish {
        prompt_tokens,
        completion_tokens: generated.len() as u64,
        finish_reason,
    });
    Ok(())
}

/// The embeddings engine: same admission discipline, batch forward,
/// mean-pool + L2-normalize (the standard sentence-embedding shape).
pub struct EmbedEngine {
    model: Arc<tokio::sync::Mutex<LoadedEmbedModel>>,
    tokenizer: std::sync::Arc<tokenizers::Tokenizer>,
    max_positions: usize,
    dims: usize,
    slots: Arc<Semaphore>,
}

impl EmbedEngine {
    /// Build around a loaded embedding model.
    pub fn new(model: LoadedEmbedModel, max_slots: usize) -> Self {
        let max_positions = model.max_positions;
        let dims = model.dims;
        Self {
            tokenizer: std::sync::Arc::new(model.tokenizer.clone()),
            max_positions,
            dims,
            model: Arc::new(tokio::sync::Mutex::new(model)),
            slots: Arc::new(Semaphore::new(max_slots.max(1))),
        }
    }

    /// The artifact tokenizer (encode off the model lock).
    pub fn tokenizer(&self) -> std::sync::Arc<tokenizers::Tokenizer> {
        self.tokenizer.clone()
    }

    /// The pooling model max positions (input cap).
    pub fn max_positions(&self) -> usize {
        self.max_positions
    }

    /// The embedding dimensionality.
    pub fn dims(&self) -> usize {
        self.dims
    }

    /// Embed a batch, returning one normalized vector per input in input
    /// order (the wire order invariant).
    pub async fn embed(&self, inputs: Vec<Vec<u32>>) -> Result<(Vec<Vec<f32>>, Usage)> {
        let _permit = self
            .slots
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| anyhow!("embed engine closed"))?;
        let model = self.model.clone();
        let tokens: u64 = inputs.iter().map(|v| v.len() as u64).sum();
        let vectors = tokio::task::spawn_blocking(move || -> Result<Vec<Vec<f32>>> {
            let m = model.blocking_lock();
            // A blocking-pool thread is arbitrary; bind the CUDA context on
            // it before touching any tensor (DESIGN.md §8 invariant 11).
            crate::device::bind_thread(&m.model.device);
            let mut out = Vec::with_capacity(inputs.len());
            for ids in &inputs {
                let device = m.model.device.clone();
                let input = Tensor::new(ids.as_slice(), &device)?;
                let attn = Tensor::zeros((1, ids.len()), candle_core::DType::U32, &device)?;
                let token_type = attn.clone();
                let hidden = m
                    .model
                    .forward(&input, &token_type, Some(&attn))
                    .map_err(|e| anyhow!("bert forward failed: {e}"))?;
                // Mean-pool over the sequence, L2-normalize.
                let pooled = hidden.mean(1).map_err(|e| anyhow!("pool failed: {e}"))?;
                // L2-normalize with an epsilon floor (a zero vector
                // stays zero rather than dividing by zero).
                let sq = pooled.powf(2.0)?;
                let denom = sq.sum(1)?.sqrt()?.squeeze(0)?;
                let denom = denom.maximum(&denom.ones_like()?.affine(1e-6, 1.0)?)?;
                let norm = pooled.broadcast_div(&denom.reshape((1, 1))?)?;
                let flat = norm
                    .flatten_all()?
                    .to_vec1::<f32>()
                    .map_err(|e| anyhow!("vector read failed: {e}"))?;
                out.push(flat);
            }
            Ok(out)
        })
        .await
        .map_err(|e| anyhow!("embed task join failed: {e}"))??;
        Ok((
            vectors,
            Usage {
                prompt_tokens: tokens,
                completion_tokens: 0,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GenHandle's abort flag is shared: abort() flips the same Arc that
    /// abort_arc() hands to the SSE drop-guard (so a client disconnect and
    /// an explicit cancel are the same signal).
    #[test]
    fn gen_handle_abort_shares_the_arc() {
        let (_tx, rx) = mpsc::channel::<GenEvent>(4);
        let abort = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let handle = GenHandle {
            events: rx,
            abort: abort.clone(),
        };
        let guard = handle.abort_arc();
        assert!(!guard.load(std::sync::atomic::Ordering::Relaxed));
        handle.abort();
        // The guard's Arc sees the flip (same underlying atomic).
        assert!(guard.load(std::sync::atomic::Ordering::Relaxed));
    }

    /// abort_arc returns a distinct Arc handle to the SAME flag - cloning
    /// the abort signal never forks it.
    #[test]
    fn abort_arc_is_a_shared_alias() {
        let (_tx, rx) = mpsc::channel::<GenEvent>(4);
        let handle = GenHandle {
            events: rx,
            abort: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        let a = handle.abort_arc();
        let b = handle.abort_arc();
        a.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(b.load(std::sync::atomic::Ordering::Relaxed));
    }

    /// GenRequest carries the exact input shape the worker consumes; a
    /// tool-call parse is declared by a non-empty tool set upstream (the
    /// handler sets `tool_parse`), which the request preserves verbatim.
    #[test]
    fn gen_request_preserves_fields() {
        let req = GenRequest {
            input_ids: vec![1, 2, 3],
            eos: 2,
            temperature: Some(0.7),
            seed: Some(1234),
            max_tokens: 64,
            stops: vec!["</s>".into()],
            tool_parse: true,
        };
        assert_eq!(req.input_ids, vec![1, 2, 3]);
        assert_eq!(req.eos, 2);
        assert_eq!(req.temperature, Some(0.7));
        assert_eq!(req.seed, Some(1234));
        assert_eq!(req.max_tokens, 64);
        assert_eq!(req.stops, vec!["</s>".to_string()]);
        assert!(req.tool_parse);
    }
}
