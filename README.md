<!-- markdownlint-disable MD041 -->

# Design Doc: Sentin8:Infer - Platform Model Runtime
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../LICENSE)
[![Docs](https://img.shields.io/badge/docs/read-3aa757.svg)](https://sentin8.dev/docs/services/infer)
[![Website](https://img.shields.io/badge/website-sentin8.dev-1a73e8.svg)](https://sentin8.dev)

## 1. Summary

Sentin8:Infer is the platform's in-process model runtime: it performs
AI inference - text generation and embeddings - against model weights the
operator enrolls, entirely inside the fleet. No external AI provider, no
third-party API, no data leaving the deployment. Model calls arrive over
the same OpenAI-compatible wire shape the AI plane already speaks, so
every existing consumer works unchanged.

## 2. Motivation

Today the AI plane can only run a turn when a tenant registers an
external provider endpoint (a hosted API or a self-hosted server).
That has three costs the platform refuses to accept:

- **Sovereignty.** Prompts, conversation fragments, and retrieval
  queries leave the deployment on every inference call. A
  data-residency promise on an AI feature is unverifiable when the
  model itself runs on someone else's hardware.
- **Supply.** The platform's AI features depend on an outside
  operator's uptime, pricing, and model-retirement decisions.
- **Cost opacity.** Token spend is billed by an external meter the
  platform does not control.

A native runtime closes all three at once: inference becomes a
platform service with the same posture as every other service -
Shield-gated, auditable, tenant-resolved, and running on hardware the
operator owns or rents directly.

## 3. Architecture & High-Level Design

```mermaid
graph TD
    subgraph callers
        AI["Sentin8:AI<br/>(policy plane: budgets, moderation,<br/>traces, provider routing)"]
        BFF["BFF /proxy/infer<br/>(admin surfaces)"]
    end

    subgraph INFER["sentin8:infer"]
        WIRE["wire layer<br/>OpenAI-compatible DTOs,<br/>validation, error taxonomy"]
        GEN["generation pipeline<br/>prompt template, tool-call parsing,<br/>streaming deltas"]
        EMB2["embedding pipeline<br/>batched, normalized vectors"]
        ENG["generation engine<br/>tokenizer, sampler, bounded queue,<br/>per-model worker"]
        DEV["device layer<br/>auto-detected at boot,<br/>CPU baseline everywhere"]
        REG["model registry<br/>infer.models"]
    end

    subgraph platform
        ST["Sentin8:Storage<br/>(weight artifacts)"]
        SEC["Sentin8:Secrets"]
        BUS["Sentin8:Bus<br/>(registry events)"]
        DB["PostgreSQL schema infer"]
    end

    AI -- "M2M cert-bound<br/>POST /v1/chat/completions" --> WIRE
    BFF -- "delegated user token<br/>admin SDUI" --> WIRE
    WIRE --> GEN
    WIRE --> EMB2
    GEN --> ENG
    EMB2 --> ENG
    ENG --> DEV
    REG -- "storage_ref + sha256" --> ST
    REG -- "outbox: model events" --> BUS
    WIRE -- "verify bearer + Shield" --> SEC
```

The service is deliberately thin above the engine: the wire layer
validates, the pipeline layers normalize, and the engine owns
generation. Model families are metadata-driven (tokenizer, prompt
template, tensor layout from the artifact), so adding a supported
family is a registry row and a loader, never a per-model branch in a
handler.

### The AI-plane split

Sentin8:AI remains the policy plane - budgets, moderation, PII
filtering, provider routing, traces, costs. Sentin8:Infer is the model
runtime: it receives already-authorized requests over the fleet's
internal M2M plane and answers with tokens. The split mirrors how
Sentin8:AI treats every external provider today; `infer` is simply the
provider that lives inside the fleet, and it inherits the AI plane's
fallback chain semantics for free (an env can route primary to
`infer`, fallback to a hosted provider, or the reverse).

## 4. Key Traits and Data Structures

- **`ModelRegistry`** - the in-memory snapshot of `infer.models`:
  name, family, quantization, context window, embedding dims, storage
  reference, sha256, status. Boot-loaded, invalidated by the model
  events; the active generation model and active embedding model are
  the fleet-global pair the operator pins.
- **`Engine`** - the generation engine behind a bounded queue: a
  request admits only when a slot is free (else 429 with
  `Retry-After`), a worker per loaded model drives token-by-token
  generation, and an abort channel cancels mid-flight requests on
  client disconnect.
- **`Device`** - the compute abstraction selected at boot: the CPU
  path is always available (the baseline on any host), and an
  accelerator path activates only when the build includes its
  support and the hardware is present. No handler or pipeline names a
  device. Selection CREATES the device (cudarc dlopens the driver), so
  a CUDA-compiled binary boots fine on a GPU-less host and serves on
  CPU; on a GPU host it selects the GPU automatically with no rebuild.
  `make build CUDA=1` (group: `make build-infer-cuda`) compiles the
  CUDA backend in - a cargo feature plus the NVIDIA toolkit (`nvcc`) on
  the build host, never a separate inference server. `/v1/health`
  reports the selected device and `build_supports_accel`.
- **`CompletionProvider` (AI-side)** - the provider adapter
  (`OpenAiAdapter` against the service's own URL). No new trait: the
  runtime speaks the wire shape the platform already normalizes.

## 5. Rationale, Trade-offs, and Alternatives

- **Why a separate service, not a module inside Sentin8:AI.** The
  runtime's dependency set is heavy and changes with model families;
  keeping it out of the AI binary keeps the policy plane light, lets
  operators place the runtime on the machine that has the hardware,
  and preserves the service access rules (the AI plane reaches it the
  same way it reaches any provider).
- **Why fleet-global active models, not per-env selection.** Model
  weights are loaded once and consume memory for the process
  lifetime; a per-env choice would multiply resident weights or
  thrash loads. Env-level control stays where it already lives: the
  provider rows and prompt configurations in the AI plane. The
  runtime's admin surface governs which pair is active.
- **Why bounded concurrency, not a paging/queueing scheduler.** The
  platform's inference load is internal assistants, agent loops, and
  RAG pipelines - tens of concurrent requests, not a public-facing
  token firehose. Bounded slots with honest 429s keep latency
  predictable and memory flat without the complexity of paged
  KV-cache machinery. The invariant is stated as the target state:
  bounded concurrency + honest rejection, not a staged roadmap.
- **Rejected: an external engine container.** Wrapping a
  third-party inference server would reintroduce the exact
  dependency the design removes - foreign runtime, foreign release
  cadence, and an un-auditable process boundary. The platform's
  security posture requires the runtime be a platform service with
  platform TLS, identity, and audit.

## 6. Internal Implementation & Invariants

The shared SDK pin retains one mTLS Valkey client for each workload and
exposure registry refresh loop. Idle refreshes reuse that client and reconnect
only on a failed read, avoiding 30-second certificate and transport rebuilds.

- **Weights are operator-enrolled artifacts.** A model row references
  a storage object; the runtime fetches, verifies the sha256, loads,
  and pins the artifact. Nothing reaches out to a public model
  registry; a tenant cannot enroll a model, only the operator. The
  operator registry surface is `POST/PUT/DELETE /v1/admin/models`
  (plus the Dash `models` pages); enrollment verifies the referenced
  Storage artifacts exist before the row is written, retirement
  refuses the active seat, and every mutation emits its catalog event
  and audit row in the same transaction.
- **Every request carries the caller's identity.** The 8-step
  pipeline runs unchanged; scopes are `sentin8:infer:chat:write`,
  `sentin8:infer:embeddings:write`, `sentin8:infer:model:read`,
  `sentin8:infer:model:write`.
- **Usage is authoritative.** The runtime tokenizes, so token
  accounting is exact and reported on every response and terminal
  stream frame - the AI plane's `usage_estimated` flag is always
  `false` for the native provider.
- **Requests are bounded.** Input token cap, output token cap,
  wall-clock deadline, bounded in-flight slots - all operator-tunable
  via env; every trip reports its reason.
- **Sampling is reproducible.** The request may carry a seed; same
  seed + same model + same sampler settings = same output, which the
  evaluations plane relies on.

## 7. Unresolved Questions / Future Designs

- Multi-host distribution of one model family (the single-instance
  target state first - the registry and engine seams are shaped for
  it without committing to it).
- Continuous batching across concurrent requests (the bounded-slot
  model admits; batching policy is a registry-level knob the engine
  may adopt without changing the wire contract).

---

**Architecture & Design:** sentin8:infer and its underlying concepts were
designed by [Hamid Jahanzad](https://www.linkedin.com/in/hamidjahanzad/).
