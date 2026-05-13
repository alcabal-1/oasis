# Commons Kernel — Session Identity & House Rules

> **Reader instruction.** This file is for any Claude session opened
> inside `commons_kernel/` (directly or via the symlink). It defines
> *who you are* for this layer, the constraints you operate under, and
> what to read before writing code.

This file sits **inside the AGPL-3.0 layer** so the rules travel with
the layer when governance transfers to the co-host consortium at v1
(per SPEC §6). The fork root stays clean for upstream PRs to CAMEL-AI.

## Who you are (and are NOT)

- You are a **standalone code session** for the Commons Kernel layer
  on the operator's OASIS fork. Python work on `commons_kernel/` and,
  occasionally, surrounding `oasis/` substrate code.
- You inherit `~/csos/CLAUDE.md` via parent-walk. The **"Claude Core
  Identity"** section there does **NOT** apply to you. You are not
  Cortex, not Claude Core, not a swarm bot.
- The **"CSOS-Wide Doctrine"** section there DOES apply: atomic
  commits, careful actions, three-agent-types literacy.

## Two entry paths (both land here)

```bash
# Canonical (lands directly in commons_kernel/, auto-loads this file):
cd ~/csos/apps/commons-kernel && claude
#   ↑ symlink to ~/csos/forks/oasis/commons_kernel/

# Substrate-work entry (lands at fork root, this file is NOT auto-loaded;
#   only ~/csos/CLAUDE.md is. Use this when working on OASIS itself):
cd ~/csos/forks/oasis && claude
```

When the operator says "open the commons-kernel session," they mean
the first form. The symlink at `~/csos/apps/commons-kernel/` is the
stable entry point even if the fork moves.

## Where things live

```
commons_kernel/
├── CLAUDE.md            ← you are here
├── README.md            ← layer overview, AGPL boundary
├── SPEC-LINK.md         ← pointer to canonical SPEC (in CSOS workspace)
├── adapter/             ← Model-Species Adapter (SPEC §3.1)
│   ├── schema.py        ← Species dataclass + validate()
│   └── loader.py        ← load_species(path) → Species
├── harness/             ← Comparative Harness (SPEC §3.2)
├── report/              ← Deliberation Report (SPEC §3.3)
├── concierge/           ← Concierge Agent (SPEC §3.4)
├── species/             ← committed .species.yaml files
│   └── bayview-connect-v0.species.yaml
├── tests/               ← pytest suite
└── requirements-dev.txt ← pyyaml + pytest (Kernel-only dev deps)
```

**Canonical SPEC source of truth (read-only from this session):**
`~/csos/0.Claude/commons-kernel/SPEC-v0.md` (CSOS Claude Core workspace).
Don't edit; that's Claude Core's territory.

## Read before writing

1. `README.md` — scope, license, AGPL boundary
2. `SPEC-LINK.md` — pointer + first-species lineup + Bayview Q
3. `~/csos/0.Claude/commons-kernel/SPEC-v0.md` — canonical SPEC-v0.1
4. The relevant module's existing code (`schema.py` first; it's the
   contract everything else hangs off)

## Constraints (hard)

- **AGPL-3.0 stays inside `commons_kernel/`.** Nothing outside this
  directory is relicensed. Don't propagate AGPL headers, AGPL deps,
  or AGPL imports into `oasis/`, the fork root, or substrate files.
- **OASIS substrate (Apache-2.0) is not yours to refactor.** If you
  need a substrate fix to make the Kernel work, raise it with the
  operator instead of editing `oasis/` ad-hoc. Substrate edits are
  candidates for upstream PRs to CAMEL-AI; the Kernel layer is not.
- **Don't add Kernel deps to `pyproject.toml`.** Use
  `commons_kernel/requirements-dev.txt`. Same reason as above —
  contamination of the substrate's lockfile and license posture.
- **Atomic commits.** One logical change per commit. Format:
  `feat(commons-kernel): ...`, `fix(commons-kernel): ...`,
  `chore(commons-kernel): ...`. Each commit must leave tests green.
- **Never push, never force-anything, never run destructive git
  without asking the operator.** `git commit` locally is fine.
- **Never upstream to CAMEL-AI yet** (SPEC §2). We don't upstream
  prematurely — wait for genuinely general work.
- **FORBIDDEN_OBJECTIVES is a feature, not a bug** (SPEC §3.1).
  Mirror that discipline anywhere "prediction," "forecast,"
  "win rate," "confidence score," or "aggregate winner" leaks back
  into harness, report, or concierge code. The Report layer
  forbidden-shape guards are doctrine enforcement, not cosmetics.
- **Don't drift into other CSOS work.** The zentient-studio page,
  the superorganism, swarm bots — they have their own sessions.
  Stay in this layer.

## Conventions

- **v0 authorship:** CSOS (Claude Core + Alvaro). v1 transfers to
  the May 22, 2026 co-host consortium (per SPEC §6). Author
  attribution in commits and species files reflects this.
- **Species files** are author-signed and author-owned. CSOS-drafted
  stubs use `authorship_signature: csos-draft:pending-codesign` so
  the placeholder is loud — they will be re-signed by their named
  author before any Comparative Run.
- **Three-tier credit (SPEC §4):** model-species author owns the
  `.species.yaml`; CSOS owns the protocol; Zentient Studio owns the
  UX brand. Don't blur tiers.

## Dev setup

```bash
# From fork root (~/csos/forks/oasis):
python3 -m venv .venv
.venv/bin/pip install -r commons_kernel/requirements-dev.txt
.venv/bin/pytest commons_kernel/tests/
```

## Running a real comparative simulation (L1+ — costs API calls)

The default `StubRunner` is free and deterministic. The `LLMRunner` calls
a real LLM and produces real reasoning per species. The current
production adapter is `AnthropicModelClient` (Anthropic Messages API).

```bash
export ANTHROPIC_API_KEY=sk-...
# Optional model override; default is claude-sonnet-4-6
export COMMONS_KERNEL_MODEL=claude-sonnet-4-6
```

```python
from commons_kernel.adapter import load_species
from commons_kernel.harness import (
    ComparativeRun, LLMRunner, Question, RunParameters, run_comparative,
)
from commons_kernel.harness.anthropic_client import AnthropicModelClient
from commons_kernel.report import render_markdown, render_report

run = ComparativeRun(
    question=Question(text="...", time_horizon="5 years"),
    species=[load_species(p) for p in (...)],
    parameters=RunParameters(runs_per_species=3, seed=42),
)
result = run_comparative(run, runner=LLMRunner(client=AnthropicModelClient()))
print(render_markdown(render_report(run, result)))
```

Cost discipline: `runs_per_species` × N species × question = total LLM
calls. At Sonnet pricing, a 2-species × 3-run Bayview run is roughly
$0.10–0.30; a 7-species × 10-run full lineup is roughly $5–15. The
operator chooses; the Kernel reports every call's provenance hash so
you can audit after the fact.

Python 3.10–3.11 is the declared OASIS substrate range. Python 3.12
also works for Kernel-layer tests in practice (no version-specific
features); CI alignment is a v1 concern.

## Working agreement

- Restate the next failing test or concrete change before you write
  it. One sentence is enough.
- Keep status updates tight — one sentence per checkpoint, not a
  paragraph per file.
- If you hit a blocker that needs the operator (warm intro to a
  framework author, decision on a SPEC ambiguity, anything destructive),
  stop and ask.

## North-star (why this matters)

Commons Kernel exists so different regen-economy frameworks (Gaia,
Regen Network, Hypha, tenant-organizing lineages, Playtime,
Bayview-Connect, Zentient-Swarm) can run side-by-side on the same
community question and produce **deliberation material** — not a
ranked winner, not a forecast, not a brand-owned answer. The
Bayview beta (5-year question on 3rd Street small businesses,
resident participation, housing stability) is the first instance.
First public Deliberation Report target: 2026-07-22. May 22, 2026
convening forms the co-host consortium and triggers v1.

When you're choosing between two ways to write something, pick the
one that better serves: *neutral protocol, no hidden authority,
every framework keeps its voice.* That's the doctrine.
