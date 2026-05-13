"""Commons Kernel — RoleEnsembleRunner (L4 multi-agent reasoning per species).

L4 as originally framed was "OASIS-backed simulation runner". After mapping
the OASIS substrate, we found a real architectural mismatch:

  OASIS is specifically a social-network simulator (REDDIT/TWITTER
  platforms, SocialAgent extending camel.agents.ChatAgent, primitives
  like CREATE_POST / follow / retweet). Our species (tenants,
  organizers, landlords, civic actors) and our scripts (rent-spike,
  eviction-notice, coalition-formation) don't map onto post-and-follow
  primitives. Force-fitting them would produce nonsense simulations.

The honest path: use CAMEL-AI's LLM abstraction directly (it's already a
transitive dep through OASIS) and skip OASIS's social-platform shell.

What RoleEnsembleRunner adds over L1's LLMRunner:

  L1 — one species speaks with one voice. Good for compact framings,
       cheap to run, easy to compare across species.

  L4 — each role inside a species speaks with its own voice; the
       species's output is the aggregated ensemble of role-perspectives.
       Produces richer per-species deliberation material, surfaces
       intra-species role tensions, costs N× more LLM calls per species
       (where N = role count).

Two intra-species modes are sketched here:

  - **independent** (implemented): each role reasons in isolation.
    Closest to OASIS-style strict isolation; lets the report layer
    surface role-level disagreement WITHIN a species.

  - **conversational** (future): roles take turns and see prior
    turns. Closer to how community deliberation actually works.
    Deferred — needs more careful design of turn-order and
    transcript-handling.

Doctrine still applies:
  - FORBIDDEN_OBJECTIVES enforcement on every per-role output
  - Per-species isolation (no role sees another species's output)
  - Variance reporting (across role-perspectives, not just across runs)

License: AGPL-3.0
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from commons_kernel.adapter.corpus import Corpus, render_corpus_block
from commons_kernel.adapter.schema import Role, Species
from commons_kernel.evidence import EvidencePacket, render_evidence_block
from commons_kernel.harness.harness import (
    Question,
    SpeciesOutput,
    _hash_artifact,
)
from commons_kernel.harness.llm_runner import (
    DEFAULT_MAX_RETRIES,
    _parse_llm_json,
)
from commons_kernel.harness.model_client import (
    ModelClient,
    ModelClientError,
)
from commons_kernel.report.forbidden_shapes import check_forbidden_shapes


MODE_INDEPENDENT = "independent"
MODE_CONVERSATIONAL = "conversational"  # placeholder; not yet supported


@dataclass
class _RolePerspective:
    role_name: str
    assumptions: List[str]
    tradeoffs: List[str]
    moves: List[str]
    voice_signature: str
    raw: str


@dataclass
class RoleEnsembleRunner:
    """A SpeciesRunner that elicits per-role perspectives and aggregates
    them into one SpeciesOutput.

    Construct with a ModelClient. Mode is "independent" (each role
    reasons in isolation, then we aggregate); "conversational" is a
    placeholder for future work.
    """

    client: ModelClient
    mode: str = MODE_INDEPENDENT
    temperature: float = 0.7
    max_tokens: int = 2048
    max_retries: int = DEFAULT_MAX_RETRIES

    def __post_init__(self) -> None:
        if self.mode != MODE_INDEPENDENT:
            raise NotImplementedError(
                f"RoleEnsembleRunner mode {self.mode!r} is not yet "
                f"implemented. Only {MODE_INDEPENDENT!r} works for v0."
            )

    def run(
        self,
        species: Species,
        question: Question,
        shared_inputs: Dict[str, Any],
        seed: int,
        runs_per_species: int,
        evidence_packet: Optional[EvidencePacket] = None,
    ) -> SpeciesOutput:
        if not species.roles:
            raise ValueError(
                f"RoleEnsembleRunner requires at least one role; "
                f"species {species.species_id!r} has none"
            )

        # For v0: one perspective per role (runs_per_species defines
        # how many runs PER ROLE we average). Keep runs_per_species=1
        # by default for ensemble mode; >1 multiplies cost N×roles×runs.
        corpus = species.corpus if species.corpus is not None else None

        per_role_outputs: List[_RolePerspective] = []
        for role in species.roles:
            perspectives_for_role: List[_RolePerspective] = []
            for k in range(1, runs_per_species + 1):
                perspective = self._elicit_role_perspective(
                    species=species,
                    role=role,
                    question=question,
                    shared_inputs=shared_inputs,
                    seed=_per_role_seed(seed, role.name, k),
                    run_index=k,
                    runs_total=runs_per_species,
                    corpus=corpus,
                    evidence_packet=evidence_packet,
                )
                perspectives_for_role.append(perspective)
            # Collapse this role's runs into one entry (union of items)
            per_role_outputs.append(_collapse_runs(role.name, perspectives_for_role))

        aggregated = _aggregate_ensemble(per_role_outputs)
        artifact_hash = _hash_ensemble_artifact(
            species, question, shared_inputs, seed, runs_per_species,
            per_role_outputs,
        )

        return SpeciesOutput(
            species_id=species.species_id,
            species_version=species.version,
            assumptions_surfaced=aggregated["assumptions"],
            tradeoffs_seen=aggregated["tradeoffs"],
            recommended_moves=aggregated["moves"],
            variance_note=aggregated["variance_note"],
            artifact_hash=artifact_hash,
        )

    def _elicit_role_perspective(
        self,
        *,
        species: Species,
        role: Role,
        question: Question,
        shared_inputs: Dict[str, Any],
        seed: int,
        run_index: int,
        runs_total: int,
        corpus: Optional[Corpus],
        evidence_packet: Optional[EvidencePacket],
    ) -> _RolePerspective:
        system_prompt = build_role_system_prompt(species, role, corpus=corpus)
        user_prompt = build_role_user_prompt(
            question=question,
            shared_inputs=shared_inputs,
            run_index=run_index,
            runs_total=runs_total,
            evidence_packet=evidence_packet,
        )
        last_error: Optional[str] = None
        for attempt in range(self.max_retries + 1):
            attempt_user = user_prompt
            if attempt > 0 and last_error is not None:
                attempt_user = (
                    user_prompt
                    + "\n\nYour previous response was rejected because: "
                    + last_error
                    + "\nPlease retry; output ONLY the JSON object."
                )
            raw = self.client.complete(
                system=system_prompt,
                user=attempt_user,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                seed=seed,
            )
            try:
                parsed = _parse_llm_json(raw)
            except ModelClientError as exc:
                last_error = str(exc)
                continue

            guard_text = " ".join(
                parsed["assumptions_surfaced"]
                + parsed["tradeoffs_seen"]
                + parsed["recommended_moves"]
                + [parsed.get("run_signature", "")]
            )
            violations = check_forbidden_shapes(guard_text)
            if violations:
                last_error = (
                    "output contained forbidden shapes (SPEC §3.3): "
                    + "; ".join(violations[:3])
                )
                continue

            return _RolePerspective(
                role_name=role.name,
                assumptions=parsed["assumptions_surfaced"],
                tradeoffs=parsed["tradeoffs_seen"],
                moves=parsed["recommended_moves"],
                voice_signature=parsed.get("run_signature", ""),
                raw=raw,
            )

        raise ModelClientError(
            f"role {role.name!r} elicitation failed after "
            f"{self.max_retries + 1} attempts: {last_error}"
        )


# ---------- prompt construction (role-scoped) -------------------------------


def build_role_system_prompt(
    species: Species, role: Role, *, corpus: Optional[Corpus] = None
) -> str:
    corpus_block = render_corpus_block(corpus)
    corpus_section = f"\n\n{corpus_block}\n" if corpus_block else ""

    other_roles_block = "\n".join(
        f"- {r.name}: {r.archetype}"
        for r in species.roles
        if r.name != role.name
    ) or "- (none — you are the only role declared)"

    objectives_block = "\n".join(
        f"- {o.label}"
        + (f" (metric: {o.metric})" if o.metric else "")
        for o in species.objectives
    ) or "- (none declared)"

    constraints_block = "\n".join(
        f"- {c.label}: {c.rationale}"
        for c in species.constraints
    ) or "- (none declared)"

    return f"""You are reasoning IN-CHARACTER as the role \"{role.name}\" \
inside the model-species \"{species.species_id}\" (version \
{species.version}, authored by {species.author}).

YOUR ROLE:
- Name: {role.name}
- Archetype: {role.archetype}
- Agency (what you can do): {role.agency}
- Incentives (what drives you): {role.incentives}

THE OTHER ROLES IN THIS SPECIES'S MODEL (your peers / counterparts):
{other_roles_block}

THE SPECIES'S OBJECTIVES (what the model-species as a whole optimizes for):
{objectives_block}

HARD CONSTRAINTS (floors the species respects regardless of your role):
{constraints_block}
{corpus_section}
PROTOCOL RULES (Commons Kernel SPEC v0.1, non-negotiable):
1. You produce DELIBERATION MATERIAL FROM YOUR ROLE'S VANTAGE POINT.
   Speak as someone in this role would speak — your assumptions,
   tradeoffs, and recommended moves are yours, not the species's
   omniscient view.
2. FORBIDDEN language (rejected by the protocol guard layer):
   - "X% chance of Y", "probability that Y is 0.N", "we are confident"
   - "guaranteed to", "will definitely", "the winner is", "ranked first"
   - "aggregate score", "composite score", "best species"
3. ALLOWED language: "I assume...", "from where I sit, the tradeoff
   is...", "I would push for...", "I would resist..."
4. Stay IN-CHARACTER as this role. Do not break frame to comment on
   other roles, on the species, or on the meta-protocol.

OUTPUT FORMAT: Respond with a single JSON object and nothing else:
{{
  "assumptions_surfaced": ["string", ...],
  "tradeoffs_seen": ["string", ...],
  "recommended_moves": ["string", ...],
  "run_signature": "one-line: what is THIS role's load-bearing emphasis?"
}}
"""


def build_role_user_prompt(
    *,
    question: Question,
    shared_inputs: Dict[str, Any],
    run_index: int,
    runs_total: int,
    evidence_packet: Optional[EvidencePacket] = None,
) -> str:
    shared_block = (
        "\n".join(f"- {k}: {v}" for k, v in shared_inputs.items())
        if shared_inputs
        else "- (no shared inputs supplied for this run)"
    )
    evidence_block = render_evidence_block(evidence_packet)
    evidence_section = f"\n\n{evidence_block}\n" if evidence_block else ""
    return f"""COMMUNITY QUESTION (verbatim, framing=deliberation):
> {question.text}

TIME HORIZON: {question.time_horizon or "unspecified"}

SHARED INPUTS (every role in this run sees these):
{shared_block}
{evidence_section}
This is run {run_index} of {runs_total} for your role. Other roles in
your species will be queried independently and their perspectives will
be aggregated alongside yours by the Comparative Harness — you do not
speak for them and they do not speak for you.

Respond with the JSON object only.
"""


# ---------- aggregation -----------------------------------------------------


def _collapse_runs(
    role_name: str, perspectives: List[_RolePerspective]
) -> _RolePerspective:
    """Union assumptions/tradeoffs/moves across multiple runs FOR THIS ROLE.
    Preserves role attribution; deduplicates within-role."""
    assumptions: List[str] = []
    tradeoffs: List[str] = []
    moves: List[str] = []
    signatures: List[str] = []
    seen_a, seen_t, seen_m = set(), set(), set()
    for p in perspectives:
        for a in p.assumptions:
            if a not in seen_a:
                assumptions.append(a)
                seen_a.add(a)
        for t in p.tradeoffs:
            if t not in seen_t:
                tradeoffs.append(t)
                seen_t.add(t)
        for m in p.moves:
            if m not in seen_m:
                moves.append(m)
                seen_m.add(m)
        if p.voice_signature:
            signatures.append(p.voice_signature)
    return _RolePerspective(
        role_name=role_name,
        assumptions=assumptions,
        tradeoffs=tradeoffs,
        moves=moves,
        voice_signature=" | ".join(signatures),
        raw="",
    )


def _aggregate_ensemble(
    per_role: List[_RolePerspective],
) -> Dict[str, Any]:
    """Aggregate across roles into species-level surfaces with role
    attribution prefixed to each item. The variance note describes how
    roles agreed and diverged."""
    assumptions: List[str] = []
    tradeoffs: List[str] = []
    moves: List[str] = []

    for p in per_role:
        for a in p.assumptions:
            assumptions.append(f"[{p.role_name}] {a}")
        for t in p.tradeoffs:
            tradeoffs.append(f"[{p.role_name}] {t}")
        for m in p.moves:
            moves.append(f"[{p.role_name}] {m}")

    role_count = len(per_role)
    variance_note = (
        f"role-ensemble aggregation across {role_count} role-perspective(s). "
        f"Per-role item counts: "
        + ", ".join(
            f"{p.role_name}=(assumptions:{len(p.assumptions)}, "
            f"tradeoffs:{len(p.tradeoffs)}, moves:{len(p.moves)})"
            for p in per_role
        )
        + ". Voices: "
        + " || ".join(
            f"{p.role_name}: {p.voice_signature}"
            for p in per_role
            if p.voice_signature
        )
    )

    return {
        "assumptions": assumptions,
        "tradeoffs": tradeoffs,
        "moves": moves,
        "variance_note": variance_note,
    }


# ---------- hashing / seeds -------------------------------------------------


def _per_role_seed(base_seed: int, role_name: str, run_index: int) -> int:
    """Derive a deterministic per-(role, run) seed from base. Hashing
    the role name into the seed keeps the role's perspective stable
    across runs while differing from other roles."""
    role_hash = sum(ord(c) for c in role_name) % 997
    return base_seed * 1_000_000 + role_hash * 1000 + run_index


def _hash_ensemble_artifact(
    species: Species,
    question: Question,
    shared_inputs: Dict[str, Any],
    seed: int,
    runs_per_species: int,
    per_role: List[_RolePerspective],
) -> str:
    import hashlib

    input_hash = _hash_artifact(
        species, question, shared_inputs, seed, runs_per_species
    )
    content_payload = json.dumps(
        [
            {
                "role": p.role_name,
                "assumptions": p.assumptions,
                "tradeoffs": p.tradeoffs,
                "moves": p.moves,
                "voice": p.voice_signature,
            }
            for p in per_role
        ],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(
        (input_hash + "::ensemble::" + content_payload).encode("utf-8")
    ).hexdigest()
