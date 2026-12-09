# Sentin8:Infer - Product Definition

## What it is

The platform's model runtime: a service that serves chat
completions and embeddings from operator-enrolled model weights,
in-process, entirely inside the deployment.

## What it replaces

The dependency on outside AI providers for platform AI features. The
AI policy plane (Sentin8:AI) keeps its provider abstraction - the
native runtime is simply the provider that lives in the fleet.

## Product pillars

- **Sovereignty by default.** Prompts, conversations, and retrieval
  never leave the deployment.
- **No vendor dependency.** AI features cannot be priced out or
  turned off by a third party.
- **Exact accounting.** The runtime tokenizes; token counts are
  facts, and budgets charge against facts.
- **Operator control.** Model choice, activation, and capacity are
  platform-admin actions, behind the platform's standard
  authorization and audit.

## Where it sits

- Consumers reach it only through the AI plane (which applies
  budgets, moderation, and tracing first) or the Dash admin
  surfaces.
- Weights arrive as storage artifacts; the runtime verifies
  integrity and loads them. No public model marketplaces, no
  outbound fetch of weights at runtime.

## Non-goals

- A public-facing model API (the platform's internal surface only).
- Tenant-selectable models per environment (fleet-global active
  pair; tenant routing stays in the AI plane).
- Training or fine-tuning (inference only; adapter loading is a
  deferred surface).
