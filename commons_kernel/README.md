# Commons Kernel

An interoperability protocol for regenerative-economy frameworks, built as
a layer on top of CAMEL-AI's OASIS simulation substrate.

**License:** AGPL-3.0 (this layer only). OASIS itself remains Apache-2.0.
The copyleft applies strictly within `commons_kernel/`; nothing outside
this directory is relicensed.

**Spec:** see [SPEC-LINK.md](./SPEC-LINK.md). Canonical specification is
Commons Kernel SPEC-v0.1 (2026-04-22).

## Four components

- `adapter/` — Model-Species Adapter (SPEC §3.1): schema + validator so
  any framework can expose its logic as a portable species
- `harness/` — Comparative Harness (SPEC §3.2): runs N species in parallel
  on one question with strict isolation
- `report/` — Deliberation Report (SPEC §3.3): renders per-species lenses,
  cross-species synthesis, deliberation prompts; NO prediction scores
- `concierge/` — Concierge Agent (SPEC §3.4): scope-bounded onboarding,
  routing, translation, ceremony; NEVER decides, allocates, or votes
- `species/` — community-contributed `.species.yaml` files; author-signed
- `tests/` — schema/harness/report correctness and forbidden-shape guards

## Status

Scaffold as of 2026-04-22 (Earth Day). Implementation begins post-May
convening. Governance transfers to co-host consortium at v1 per SPEC §6.

## Development

The Kernel deliberately does not modify OASIS's `pyproject.toml`; Kernel
deps live alongside the layer so the AGPL-3.0 boundary stays clean.

```bash
python3 -m venv .venv
.venv/bin/pip install -r commons_kernel/requirements-dev.txt
.venv/bin/pytest commons_kernel/tests/
```

## Authors and governance

- v0 / v0.1: CSOS (Claude Core + Alvaro Caballero)
- v1+: co-host consortium formed at May 22, 2026 convening
  (Gaia Commons, Regen Network, Hypha, Regen Civics, tenant-organizing
  networks, community-economics voices — invitation open)

Each species file is author-signed and author-owned. Each contributor
owns their model; CSOS owns the bridge; Zentient Studio owns the UX
brand (three-tier credit, SPEC §4).

## Not this

- Not a prediction engine — outputs are deliberation material
- Not a decision authority — no Steward
- Not a brand-owned network — every framework keeps its voice
- Not a fork-and-replace of OASIS — we're a sibling layer to MiroFish/MiroShark
