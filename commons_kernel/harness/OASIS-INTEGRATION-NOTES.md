# OASIS-Backed Runner — Architectural Notes & Future Work

> Findings as of 2026-05-12. This file documents what was learned about
> wiring a Commons Kernel SpeciesRunner directly on top of CAMEL-AI's
> OASIS substrate, so future sessions don't have to re-discover the same
> architectural constraints.

## TL;DR

OASIS is **specifically a social-network simulator**. It models REDDIT
and TWITTER as platforms; its agents (`SocialAgent` extending
`camel.agents.ChatAgent`) operate through actions like `CREATE_POST`,
`FOLLOW`, `RETWEET`, etc.

Commons Kernel species do not naturally map onto these primitives.
Roles like `tenant`, `tenant-organizer`, `landlord`, `civic-partner`
do not communicate by posting and retweeting; scripts like
`rent-spike-on-corridor` or `eviction-notice` aren't social-media events.
Force-fitting our model onto these primitives would produce simulation
artifacts disconnected from the underlying reality we want to deliberate
about.

**Decision (v0):** Skip OASIS's social-platform shell. Use CAMEL-AI's
LLM abstraction directly (it's a transitive dep through OASIS, no extra
weight) and build runners (`LLMRunner`, `RoleEnsembleRunner`) that don't
assume social-media primitives.

## What OASIS provides (mapped)

| OASIS concept | Where it lives | Useful to us? |
|---|---|---|
| `ModelFactory`, `BaseModelBackend`, `ModelPlatformType` | CAMEL-AI | YES — Kernel can use these via a CAMELModelClient adapter behind ModelClient Protocol (future) |
| `ModelManager` (round-robin multi-model) | CAMEL-AI | YES — for diverse-model species runs (future) |
| `SocialAgent` extending `ChatAgent` | `oasis/social_agent/agent.py` | PARTIAL — `ChatAgent` is what we'd want; `SocialAgent`'s `UserInfo` + `recsys_type` is not relevant |
| `AgentGraph` (igraph or Neo4j social graph) | `oasis/social_agent/agent_graph.py` | NO — our species don't have follower graphs |
| `OasisEnv` / `oasis.make()` | `oasis/environment/env.py` / `oasis/environment/make.py` | NO — assumes platform-typed environment (REDDIT/TWITTER) |
| `ActionType.CREATE_POST` etc | OASIS public API | NO — wrong primitive for community deliberation |
| `LLMAction` / `ManualAction` | OASIS public API | NO at this level — useful concept, but tied to platform-typed action enum |

## What would a real OASIS-backed L4 look like?

To run Commons Kernel through OASIS *properly* requires adding a new
**non-social platform plugin** to OASIS — call it
`DefaultPlatformType.COMMONS_DELIBERATION`. That platform would:

1. Define a new `ActionType` enum with primitives like `PROPOSE_MOVE`,
   `RESIST_MOVE`, `CITE_EVIDENCE`, `ESCALATE_CONFLICT`,
   `CONVENE_CEREMONY` — the actual primitives community deliberation
   runs on.
2. Implement the platform's `Channel` and database schema for these
   actions.
3. Provide a Commons-Kernel-aware `recsys` (or no recsys — community
   deliberation doesn't have an algorithmic feed).
4. Map Commons Kernel `Role` → `SocialAgent`'s `UserInfo` (with the role
   metadata embedded).
5. Map Commons Kernel `Script.trigger` → platform-level event injection.

This is **substantial OASIS-side work** that should NOT be undertaken
prematurely (SPEC §2). It belongs in a v1+ effort, possibly as a
contribution upstream to CAMEL-AI if the platform plugin is general
enough to be useful beyond Commons Kernel.

## What we ship for L4 in v0

`RoleEnsembleRunner` — a SpeciesRunner that elicits one LLM-driven
perspective per role within a species, then aggregates with role
attribution. This is the *honest* L4: multi-agent reasoning per species,
without the social-platform mismatch.

Architecture:
  - Each species's roles → one LLM-driven perspective each
  - Per-role system prompt names the role + lists other roles as
    counterparts (so the LLM understands its position relative to peers)
  - Outputs aggregated with `[role_name]` prefixes preserved
  - Variance reported across roles, not just across runs
  - Doctrine enforcement (FORBIDDEN_OBJECTIVES, forbidden-shape guards)
    holds at the per-role-output level

## Future tasks (when the time comes)

1. **CAMELModelClient adapter** — implement ModelClient Protocol against
   `camel.models.ModelFactory`. Gives access to OpenAI / Qwen / DeepSeek
   / VLLM via the substrate's existing path, alongside AnthropicModelClient.

2. **Conversational mode for RoleEnsembleRunner** — roles take turns and
   see prior turns. Closer to actual community deliberation. Needs
   turn-order policy + transcript handling.

3. **`COMMONS_DELIBERATION` OASIS platform** — the proper L4-as-
   originally-framed. Multi-session effort; should be paired with a
   broader OASIS-side conversation about whether non-social platforms
   are in scope for CAMEL-AI's upstream OASIS.

4. **Diverse-model species runs** — different species could be run
   against different model providers (Claude / GPT / Qwen) to surface
   model-dependent reasoning artifacts. Use `ModelManager` from CAMEL.

## Open question

Should L4-proper happen here in the fork, or as a contribution upstream
to CAMEL-AI/OASIS? The SPEC's fork policy (§2) says: general-purpose
additions are upstream candidates, regen-specific additions stay in
this layer. A `COMMONS_DELIBERATION` platform sits in the middle — it's
*more general than regen-specific* (any community deliberation could
use it), but it's *not vanilla social-platform*. Worth raising with
the May 22 convening co-hosts.
