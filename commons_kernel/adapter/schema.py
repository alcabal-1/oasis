"""Commons Kernel — Model-Species Adapter schema.

Per SPEC-v0.1 §3.1. Each species is a YAML file conforming to this schema;
this module validates species files and exposes them to the Harness.

Grammar (context / roles / scripts / objectives / constraints) is adopted
from Ruskar's Playtime language with attribution.

License: AGPL-3.0
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class Role:
    name: str
    archetype: str
    agency: str
    incentives: str


@dataclass
class Script:
    trigger: str
    actors: List[str]
    arc: str
    consequence: str


@dataclass
class Objective:
    label: str
    metric: Optional[str] = None


@dataclass
class Constraint:
    label: str
    rationale: str


@dataclass
class DmrvHooks:
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)


@dataclass
class Species:
    species_id: str
    version: str
    author: str
    authorship_signature: str
    license: str
    context: Dict
    roles: List[Role]
    scripts: List[Script]
    objectives: List[Objective]
    constraints: List[Constraint]
    dmrv_hooks: DmrvHooks
    lineage: Optional[str] = None
    # L2: optional pointer to a directory of canonical framework documents.
    # Stored as declared (relative to YAML or absolute); the loader populates
    # `corpus` lazily with the resolved content.
    corpus_dir: Optional[str] = None
    corpus: Optional[object] = None  # commons_kernel.adapter.corpus.Corpus

    FORBIDDEN_OBJECTIVES = {
        "prediction accuracy",
        "forecast precision",
        "win rate",
        "confidence score",
    }

    def validate(self) -> List[str]:
        """Return list of validation errors; empty list means species is valid."""
        errors: List[str] = []

        if not self.authorship_signature:
            errors.append("unsigned species cannot run (SPEC §3.1)")

        for obj in self.objectives:
            if obj.label.lower() in self.FORBIDDEN_OBJECTIVES:
                errors.append(
                    f"forbidden objective: '{obj.label}' — species model the "
                    f"world, they do not claim to forecast it (SPEC §3.1)"
                )

        if not self.constraints:
            errors.append(
                "constraints must be declared explicitly; implicit constraints "
                "leak assumptions (SPEC §3.1)"
            )

        if not self.context:
            errors.append("context (domain, scale, parameters) is required")

        if not self.roles:
            errors.append("at least one role is required")

        return errors
