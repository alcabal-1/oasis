"""Commons Kernel — Comparative Harness (SPEC §3.2).

Contract for running N species in parallel against one community question
with strict isolation. The MVP runner is a deterministic stub that derives
SpeciesOutput from the species's own declaration (assumptions, tradeoffs,
recommended moves all surface from the committed Species dataclass). Real
LLM-driven runners plug in via the SpeciesRunner Protocol without changing
the contract.

What this layer guarantees (SPEC §3.2):
  - prediction framing is rejected at construction (framing="deliberation")
  - minimum 2 species per run
  - isolation: each species sees a fresh copy of shared_inputs; no species
    can observe another species's intermediate state during the run
  - reproducibility: inputs_hash is stable across runs; given (species,
    question, shared_inputs, seed), a runner's artifact_hash is stable
  - cross-species synthesis is NOT produced here — that belongs to the
    Deliberation Report layer (SPEC §3.3)

License: AGPL-3.0
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Protocol

from commons_kernel.adapter.schema import Species
from commons_kernel.evidence import EvidencePacket


KERNEL_VERSION = "v0.1.0-dev"
ISOLATION_STRICT = "strict"
FRAMING_DELIBERATION = "deliberation"


class HarnessContractError(ValueError):
    """Raised when a ComparativeRun violates a SPEC §3.2 hard contract rule."""


@dataclass
class Question:
    text: str
    framing: str = FRAMING_DELIBERATION
    time_horizon: str = ""

    def __post_init__(self) -> None:
        if self.framing != FRAMING_DELIBERATION:
            raise HarnessContractError(
                f"question framing must be {FRAMING_DELIBERATION!r}; "
                f"prediction framing is forbidden (SPEC §3.2, §1.1)"
            )
        if not self.text.strip():
            raise HarnessContractError("question text cannot be empty")


@dataclass
class RunParameters:
    runs_per_species: int = 10
    seed: int = 0
    isolation: str = ISOLATION_STRICT

    def __post_init__(self) -> None:
        if self.isolation != ISOLATION_STRICT:
            raise HarnessContractError(
                f"isolation must be {ISOLATION_STRICT!r} (SPEC §3.2)"
            )
        if self.runs_per_species < 1:
            raise HarnessContractError("runs_per_species must be >= 1")


@dataclass
class ComparativeRun:
    question: Question
    species: List[Species]
    shared_inputs: Dict[str, Any] = field(default_factory=dict)
    parameters: RunParameters = field(default_factory=RunParameters)
    # L3: optional shared evidence packet — every species in the run sees
    # the same packet. The packet's question_text must match the run's
    # Question.text verbatim (drift between gathered-for and asked is
    # how silent misalignment creeps in).
    evidence_packet: Optional[EvidencePacket] = None

    MIN_SPECIES = 2

    def __post_init__(self) -> None:
        if len(self.species) < self.MIN_SPECIES:
            raise HarnessContractError(
                f"comparative run requires >= {self.MIN_SPECIES} species "
                f"(SPEC §3.2); got {len(self.species)}"
            )
        ids = [s.species_id for s in self.species]
        if len(ids) != len(set(ids)):
            raise HarnessContractError(
                f"species_ids must be unique within a run; got {ids}"
            )
        for s in self.species:
            errors = s.validate()
            if errors:
                raise HarnessContractError(
                    f"species {s.species_id!r} failed validate(): {errors}"
                )
        if (
            self.evidence_packet is not None
            and not self.evidence_packet.matches_question(self.question.text)
        ):
            raise HarnessContractError(
                "evidence_packet.question_text must match Question.text "
                "verbatim; drift between gathered-for and asked is forbidden"
            )


@dataclass
class SpeciesOutput:
    species_id: str
    species_version: str
    assumptions_surfaced: List[str]
    tradeoffs_seen: List[str]
    recommended_moves: List[str]
    variance_note: str
    artifact_hash: str


@dataclass
class Provenance:
    kernel_version: str
    substrate_version: str
    timestamp: str
    inputs_hash: str
    seed: int


@dataclass
class RunResult:
    question: Question
    species_outputs: List[SpeciesOutput]
    provenance: Provenance


class SpeciesRunner(Protocol):
    """Pluggable runner — given a species + question + isolated shared inputs
    + seed (+ optional evidence_packet), produce a SpeciesOutput. Real
    LLM-backed runners implement this against OASIS substrate; the
    StubRunner below is the default for MVP."""

    def run(
        self,
        species: Species,
        question: Question,
        shared_inputs: Dict[str, Any],
        seed: int,
        runs_per_species: int,
        evidence_packet: Optional[EvidencePacket] = None,
    ) -> SpeciesOutput: ...


class StubRunner:
    """Deterministic, LLM-free runner. Surfaces what the species itself
    declared — its constraints, its objectives, its scripts — as plain-text
    deliberation material. Same inputs + seed → identical SpeciesOutput.
    """

    def run(
        self,
        species: Species,
        question: Question,
        shared_inputs: Dict[str, Any],
        seed: int,
        runs_per_species: int,
        evidence_packet: Optional[EvidencePacket] = None,
    ) -> SpeciesOutput:
        assumptions = [
            f"this species frames the domain as {species.context.get('domain', 'unspecified')!r}",
            f"this species operates at scale {species.context.get('scale', 'unspecified')!r}",
        ] + [
            f"role {r.name!r} has agency: {r.agency}"
            for r in species.roles
        ]

        tradeoffs = [
            f"optimizing {obj.label!r} may trade against the no-displacement floor "
            f"and other declared constraints"
            for obj in species.objectives
        ]

        recommended_moves = [
            f"on trigger {sc.trigger!r}, expect arc {sc.arc!r} → consequence {sc.consequence!r}"
            for sc in species.scripts
        ]

        variance_note = (
            f"stub runner is deterministic (seed={seed}, "
            f"runs_per_species={runs_per_species}); real runners must report "
            f"per-species variance bands (SPEC §3.2)"
        )

        artifact_hash = _hash_artifact(species, question, shared_inputs, seed, runs_per_species)

        return SpeciesOutput(
            species_id=species.species_id,
            species_version=species.version,
            assumptions_surfaced=assumptions,
            tradeoffs_seen=tradeoffs,
            recommended_moves=recommended_moves,
            variance_note=variance_note,
            artifact_hash=artifact_hash,
        )


def run_comparative(
    comparative_run: ComparativeRun,
    runner: Optional[SpeciesRunner] = None,
    substrate_version: str = "unknown",
    now: Optional[datetime] = None,
) -> RunResult:
    """Execute a ComparativeRun and return a RunResult.

    Each species is invoked with a deep-copied shared_inputs dict so a
    species mutating its copy cannot affect another species's view —
    that's the isolation guarantee (SPEC §3.2). The runner Protocol is
    pluggable; default is StubRunner.

    Cross-species synthesis is NOT performed here. The RunResult carries
    per-species outputs + provenance; the Report layer (SPEC §3.3) is
    responsible for surfacing agreement / divergence / hidden-assumption
    tensions and for refusing forbidden shapes.
    """
    runner = runner or StubRunner()
    inputs_hash = _hash_inputs(comparative_run)

    outputs: List[SpeciesOutput] = []
    for species in comparative_run.species:
        isolated_inputs = copy.deepcopy(comparative_run.shared_inputs)
        output = runner.run(
            species=species,
            question=comparative_run.question,
            shared_inputs=isolated_inputs,
            seed=comparative_run.parameters.seed,
            runs_per_species=comparative_run.parameters.runs_per_species,
            evidence_packet=comparative_run.evidence_packet,
        )
        outputs.append(output)

    timestamp = (now or datetime.now(timezone.utc)).isoformat()

    provenance = Provenance(
        kernel_version=KERNEL_VERSION,
        substrate_version=substrate_version,
        timestamp=timestamp,
        inputs_hash=inputs_hash,
        seed=comparative_run.parameters.seed,
    )

    return RunResult(
        question=comparative_run.question,
        species_outputs=outputs,
        provenance=provenance,
    )


def _canonical_json(obj: Any) -> str:
    """Stable JSON encoding for hashing — sorted keys, no whitespace drift."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _hash_inputs(comparative_run: ComparativeRun) -> str:
    payload = {
        "question": {
            "text": comparative_run.question.text,
            "framing": comparative_run.question.framing,
            "time_horizon": comparative_run.question.time_horizon,
        },
        "species_ids": sorted(s.species_id for s in comparative_run.species),
        "species_versions": {
            s.species_id: s.version for s in comparative_run.species
        },
        "shared_inputs": comparative_run.shared_inputs,
        "parameters": {
            "runs_per_species": comparative_run.parameters.runs_per_species,
            "seed": comparative_run.parameters.seed,
            "isolation": comparative_run.parameters.isolation,
        },
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _hash_artifact(
    species: Species,
    question: Question,
    shared_inputs: Dict[str, Any],
    seed: int,
    runs_per_species: int,
) -> str:
    payload = {
        "species_id": species.species_id,
        "species_version": species.version,
        "question_text": question.text,
        "question_framing": question.framing,
        "question_time_horizon": question.time_horizon,
        "shared_inputs": shared_inputs,
        "seed": seed,
        "runs_per_species": runs_per_species,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
