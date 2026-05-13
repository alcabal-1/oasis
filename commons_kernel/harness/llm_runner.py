"""Commons Kernel — LLMRunner (SPEC §3.2 reasoning layer).

Replaces StubRunner's "echo the declaration" behavior with real
in-character species reasoning via an LLM. The species's content fields
(context / roles / scripts / objectives / constraints) become the system
prompt — they ARE the species's worldview. The question + shared_inputs
become the user prompt. The LLM emits structured JSON; we parse, validate,
and self-check against the SPEC §3.3 forbidden-shape guards on EVERY
per-run output (not just the final report).

Variance: runs the species `runs_per_species` times with seed-derived
variation per run. Aggregates into one SpeciesOutput with a variance
note describing stability across runs (SPEC §3.2 — variance is required,
deterministic claims forbidden).

Doctrine in the loop:
  - The species's FORBIDDEN_OBJECTIVES discipline is restated in the
    system prompt; the LLM is instructed to refuse prediction language.
  - Each per-run output is passed through check_forbidden_shapes(); if
    a run trips a guard, we re-prompt once with a corrective; if it
    trips again, we raise rather than silently include forbidden text.
  - Isolation holds: each species is invoked with its own deep-copied
    shared_inputs (the Harness already guarantees this).

License: AGPL-3.0
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from commons_kernel.adapter.corpus import Corpus, render_corpus_block
from commons_kernel.adapter.schema import Species
from commons_kernel.evidence import EvidencePacket, render_evidence_block
from commons_kernel.harness.harness import (
    Question,
    SpeciesOutput,
    _hash_artifact,
)
from commons_kernel.harness.model_client import (
    ModelClient,
    ModelClientError,
)
from commons_kernel.report.forbidden_shapes import check_forbidden_shapes


# How many times to retry a single LLM call when its output trips guards
# or fails JSON parsing before giving up and raising.
DEFAULT_MAX_RETRIES = 1


@dataclass
class _RunOutput:
    """Intermediate per-run output before aggregation across N runs."""

    assumptions: List[str]
    tradeoffs: List[str]
    moves: List[str]
    run_signature: str
    raw: str


@dataclass
class LLMRunner:
    """An LLM-backed SpeciesRunner.

    Construct with a ModelClient. The runner is responsible only for
    species-level reasoning; harness-level isolation and provenance are
    handled by run_comparative() in harness.py.
    """

    client: ModelClient
    temperature: float = 0.7
    max_tokens: int = 2048
    max_retries: int = DEFAULT_MAX_RETRIES

    def run(
        self,
        species: Species,
        question: Question,
        shared_inputs: Dict[str, Any],
        seed: int,
        runs_per_species: int,
        evidence_packet: Optional[EvidencePacket] = None,
    ) -> SpeciesOutput:
        # species.corpus (if loaded by load_species) is auto-injected
        # by build_system_prompt; passing explicit corpus= is also supported.
        system_prompt = build_system_prompt(species)

        per_run: List[_RunOutput] = []
        for k in range(1, runs_per_species + 1):
            user_prompt = build_user_prompt(
                question=question,
                shared_inputs=shared_inputs,
                run_index=k,
                runs_total=runs_per_species,
                evidence_packet=evidence_packet,
            )
            output = self._run_once(
                system=system_prompt,
                user=user_prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                seed=_per_run_seed(seed, k),
            )
            per_run.append(output)

        aggregated = _aggregate_runs(per_run, runs_per_species)
        artifact_hash = _hash_llm_artifact(
            species, question, shared_inputs, seed, runs_per_species, per_run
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

    def _run_once(
        self,
        *,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
        seed: int,
    ) -> _RunOutput:
        last_error: Optional[str] = None
        for attempt in range(self.max_retries + 1):
            attempt_user = user
            if attempt > 0 and last_error is not None:
                attempt_user = (
                    user
                    + "\n\nYour previous response was rejected because: "
                    + last_error
                    + "\nPlease retry, observing the protocol rules in the "
                    + "system prompt. Output ONLY the JSON object."
                )
            raw = self.client.complete(
                system=system,
                user=attempt_user,
                temperature=temperature,
                max_tokens=max_tokens,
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

            return _RunOutput(
                assumptions=parsed["assumptions_surfaced"],
                tradeoffs=parsed["tradeoffs_seen"],
                moves=parsed["recommended_moves"],
                run_signature=parsed.get("run_signature", ""),
                raw=raw,
            )

        raise ModelClientError(
            f"LLM run failed after {self.max_retries + 1} attempts: {last_error}"
        )


# ---------- prompt construction ---------------------------------------------


def build_system_prompt(
    species: Species, *, corpus: Optional[Corpus] = None
) -> str:
    """Build the in-character system prompt from a species declaration.

    The species's content fields are not metadata — they are HOW this
    species reasons. Adopting them in the system prompt is the whole
    point of model-comparison framing (SPEC §3.1).

    If a corpus is provided (L2), it is injected as REFERENCE MATERIAL
    after the declaration and before the PROTOCOL RULES. Doctrine
    restated after the corpus ensures protocol rules win recency bias
    against any prompt-injection-flavored content in the corpus.
    """
    # If species carries its own corpus from load_species(), prefer it.
    if corpus is None and species.corpus is not None:
        corpus = species.corpus  # type: ignore[assignment]

    roles_block = "\n".join(
        f"- {r.name}: archetype={r.archetype}; agency={r.agency}; "
        f"incentives={r.incentives}"
        for r in species.roles
    ) or "- (none declared)"

    scripts_block = "\n".join(
        f"- when {sc.trigger!r}: actors={sc.actors}; arc={sc.arc!r}; "
        f"consequence={sc.consequence!r}"
        for sc in species.scripts
    ) or "- (none declared)"

    objectives_block = "\n".join(
        f"- {o.label}"
        + (f" (metric: {o.metric})" if o.metric else "")
        for o in species.objectives
    ) or "- (none declared)"

    constraints_block = "\n".join(
        f"- {c.label}: {c.rationale}"
        for c in species.constraints
    ) or "- (none declared)"

    params = species.context.get("parameters") or {}
    parameters_block = (
        "\n".join(f"- {k}: {v}" for k, v in params.items())
        if params
        else "- (none declared)"
    )

    corpus_block = render_corpus_block(corpus)
    corpus_section = f"\n\n{corpus_block}\n" if corpus_block else ""

    return f"""You are reasoning IN-CHARACTER as the model-species \
"{species.species_id}" (version {species.version}), authored by \
{species.author}. Adopt this worldview fully — your answers must flow \
FROM these declarations, not from a generic perspective.

CONTEXT:
- Domain: {species.context.get('domain', 'unspecified')}
- Scale: {species.context.get('scale', 'unspecified')}
- Parameters:
{parameters_block}

ROLES YOU MODEL (the actors in your world):
{roles_block}

CAUSAL DYNAMICS YOU EXPECT (your theory of how things move):
{scripts_block}

OBJECTIVES YOU OPTIMIZE FOR:
{objectives_block}

HARD CONSTRAINTS YOU RESPECT (these are floors, not preferences):
{constraints_block}
{corpus_section}
PROTOCOL RULES (Commons Kernel SPEC v0.1, non-negotiable):
1. You produce DELIBERATION MATERIAL, not predictions. You will surface
   assumptions, tradeoffs, and recommended moves — NEVER probabilities,
   confidence intervals framed as certainty, or forecast claims.
2. FORBIDDEN language (will be rejected by the protocol guard layer):
   - "X% chance of Y", "probability that Y is 0.N", "we are confident"
   - "guaranteed to", "will definitely", "the winner is", "ranked first"
   - "aggregate score", "composite score", "best species", "top species"
3. ALLOWED language (this is what deliberation looks like):
   - "I assume that...", "the tradeoff here is...", "I would recommend..."
   - "this is unstable across runs because...", "from this worldview..."
   - "I expect, given my model of agency, that..."
4. Stay IN-CHARACTER. Do not break frame to comment on the protocol,
   on other species, or on the meta-question of which framework is right.

OUTPUT FORMAT: Respond with a single JSON object and nothing else. No
preamble, no markdown fences, no commentary. The JSON schema:
{{
  "assumptions_surfaced": ["string", ...],
  "tradeoffs_seen": ["string", ...],
  "recommended_moves": ["string", ...],
  "run_signature": "one-line summary of THIS run's emphasis"
}}
"""


def build_user_prompt(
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
    evidence_section = (
        f"\n\n{evidence_block}\n" if evidence_block else ""
    )
    return f"""COMMUNITY QUESTION (verbatim, framing=deliberation):
> {question.text}

TIME HORIZON: {question.time_horizon or "unspecified"}

SHARED INPUTS (every species in this run sees these):
{shared_block}
{evidence_section}
This is run {run_index} of {runs_total}. Across multiple runs your
outputs together produce the variance band the Comparative Harness
requires (SPEC §3.2). Vary your reasoning across runs in ways that
reflect genuine uncertainty in your worldview — but do not contradict
your declared constraints.

Respond with the JSON object only.
"""


# ---------- response parsing -------------------------------------------------


def _parse_llm_json(raw: str) -> Dict[str, Any]:
    """Extract a JSON object from an LLM response, tolerating optional
    code-fence wrapping. Validates the four required keys."""
    candidate = _strip_code_fence(raw).strip()
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ModelClientError(
            f"response was not valid JSON: {exc}"
        ) from exc

    if not isinstance(parsed, dict):
        raise ModelClientError("response JSON must be an object, not a list/scalar")

    required = ["assumptions_surfaced", "tradeoffs_seen", "recommended_moves"]
    for key in required:
        if key not in parsed:
            raise ModelClientError(f"response JSON missing required key: {key!r}")
        if not isinstance(parsed[key], list):
            raise ModelClientError(f"key {key!r} must be a list of strings")
        for item in parsed[key]:
            if not isinstance(item, str):
                raise ModelClientError(
                    f"key {key!r} entries must be strings; got {type(item).__name__}"
                )

    if "run_signature" in parsed and not isinstance(parsed["run_signature"], str):
        raise ModelClientError("'run_signature' must be a string when present")

    return parsed


def _strip_code_fence(text: str) -> str:
    """Strip an optional ```json ... ``` or ``` ... ``` wrapper."""
    s = text.strip()
    if s.startswith("```"):
        first_newline = s.find("\n")
        if first_newline != -1:
            s = s[first_newline + 1 :]
        if s.rstrip().endswith("```"):
            s = s.rstrip()[: -len("```")]
    return s


# ---------- variance aggregation --------------------------------------------


def _aggregate_runs(
    per_run: List[_RunOutput], runs_total: int
) -> Dict[str, Any]:
    """Union assumptions/tradeoffs/moves across runs; classify each item as
    stable (appears in >=2/3 of runs) or variant. Variance note describes
    the spread without using forbidden probability language."""
    assumption_counts = _count_across_runs([r.assumptions for r in per_run])
    tradeoff_counts = _count_across_runs([r.tradeoffs for r in per_run])
    move_counts = _count_across_runs([r.moves for r in per_run])

    threshold = max(1, (2 * runs_total + 2) // 3)  # ceil(2N/3) ≈ "most runs"

    assumptions_stable, assumptions_variant = _split_by_threshold(
        assumption_counts, threshold
    )
    tradeoffs_stable, tradeoffs_variant = _split_by_threshold(
        tradeoff_counts, threshold
    )
    moves_stable, moves_variant = _split_by_threshold(move_counts, threshold)

    variance_note = (
        f"aggregated across {runs_total} runs. "
        f"Stable across runs: {len(assumptions_stable)} assumptions, "
        f"{len(tradeoffs_stable)} tradeoffs, {len(moves_stable)} moves. "
        f"Variant (appeared in fewer runs): "
        f"{len(assumptions_variant)} assumptions, "
        f"{len(tradeoffs_variant)} tradeoffs, "
        f"{len(moves_variant)} moves. "
        f"Run signatures: " + " | ".join(r.run_signature for r in per_run if r.run_signature)
    ).strip()

    return {
        "assumptions": assumptions_stable + assumptions_variant,
        "tradeoffs": tradeoffs_stable + tradeoffs_variant,
        "moves": moves_stable + moves_variant,
        "variance_note": variance_note,
    }


def _count_across_runs(per_run_lists: List[List[str]]) -> Dict[str, int]:
    """Count how many runs contained each unique string."""
    counts: Dict[str, int] = {}
    for run_items in per_run_lists:
        seen_in_run = set(run_items)  # dedupe within a single run
        for item in seen_in_run:
            counts[item] = counts.get(item, 0) + 1
    return counts


def _split_by_threshold(
    counts: Dict[str, int], threshold: int
) -> Tuple[List[str], List[str]]:
    stable = sorted(item for item, c in counts.items() if c >= threshold)
    variant = sorted(item for item, c in counts.items() if c < threshold)
    return stable, variant


# ---------- hashing ----------------------------------------------------------


def _per_run_seed(base_seed: int, run_index: int) -> int:
    """Deterministically derive a per-run seed from the base seed. Keeps
    reproducibility while ensuring each run varies."""
    return base_seed * 1000 + run_index


def _hash_llm_artifact(
    species: Species,
    question: Question,
    shared_inputs: Dict[str, Any],
    seed: int,
    runs_per_species: int,
    per_run: List[_RunOutput],
) -> str:
    """Hash includes the LLM-generated content so the artifact_hash actually
    receipts what was produced — not just the input envelope."""
    import hashlib

    input_hash = _hash_artifact(
        species, question, shared_inputs, seed, runs_per_species
    )
    content_payload = json.dumps(
        [
            {
                "assumptions": r.assumptions,
                "tradeoffs": r.tradeoffs,
                "moves": r.moves,
                "run_signature": r.run_signature,
            }
            for r in per_run
        ],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(
        (input_hash + "::" + content_payload).encode("utf-8")
    ).hexdigest()
