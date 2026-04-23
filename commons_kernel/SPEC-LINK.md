# Commons Kernel Specification

Canonical spec: **Commons Kernel SPEC-v0.1** (2026-04-22).

**Source of truth (private CSOS workspace during v0.x):**
`~/csos/0.Claude/commons-kernel/SPEC-v0.md` (CSOS Claude Core workspace)

**Public publication target:**
- Zenodo DOI (first deposit: target 2026-05-06; see SPEC §10)
- Dedicated spec repo (target: post-May-convening v1, co-host-consortium-owned)

## Versioning

- `v0.x` — pre-May-convening, CSOS authored
- `v1.x` — post-May-convening, co-host-governed
- `v2.x` — post first Comparative Run, amended from real use

## Four components to implement against

1. **Model-Species Adapter** (SPEC §3.1) — `commons_kernel/adapter/`
2. **Comparative Harness** (SPEC §3.2) — `commons_kernel/harness/`
3. **Deliberation Report** (SPEC §3.3) — `commons_kernel/report/`
4. **Concierge Agent** (SPEC §3.4) — `commons_kernel/concierge/`

## First species lineup targets (v0 Bayview run)

- `bayview-connect-v0` (Div / Bayview 3rd, Replit app)
- `tenant-organizing-v0` (907 Valencia / D10)
- `gaia-commons-v0` (Gaia Commons)
- `regen-network-v0` (Regen Network)
- `hypha-v0` (Hypha)
- `zentient-swarm-v0` (CSOS — Cortex-authored, not Claude Core)
- `playtime-v0` (Ruskar)

Bayview beta question:

> What patterns most sustain 3rd Street small businesses, resident
> participation, and housing stability over the next five years?

First public Deliberation Report target: July 22, 2026.

## Fork policy (SPEC §2)

- General-purpose additions (schema validation framework, harness contract,
  report renderer) are candidates for upstream contribution to CAMEL-AI OASIS.
- Regen-economy-specific additions stay in this `commons_kernel/` layer.
- We do NOT upstream prematurely; wait until there is something general
  enough to genuinely contribute.
