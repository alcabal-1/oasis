"""Commons Kernel — Deliberation Report renderer (SPEC §3.3).

Takes a ComparativeRun + RunResult from the Harness and produces a
DeliberationReport: the 6-section artifact residents / organizers /
framework authors read together after a run.

  1. Question (verbatim, with framing flag = "deliberation")
  2. Species lineup (id, author, version, license, summary)
  3. Per-species output (assumptions / tradeoffs / moves / variance)
  4. Cross-species layer (agreement / divergence / hidden-assumption
     tensions — synthesis, NOT ranking)
  5. Deliberation prompts (for the human reading)
  6. Provenance appendix (hashes, seeds, versions, re-run instructions)

Cross-species synthesis here is STRUCTURAL and NEUTRAL — it surfaces
where species share constraint labels (agreement), where their
objectives diverge (divergence), and where one declares a constraint
another lacks (hidden-assumption tension). No species is named "better"
or "worse" at anything. Output is self-policed against SPEC §3.3
forbidden shapes before being returned to a caller.

License: AGPL-3.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

from commons_kernel.adapter.schema import Species
from commons_kernel.harness import (
    ComparativeRun,
    Provenance,
    Question,
    RunResult,
    SpeciesOutput,
)
from commons_kernel.report.forbidden_shapes import assert_no_forbidden_shapes


DELIBERATION_PROMPTS: List[str] = [
    "What do these surfaced assumptions tell you about the question itself?",
    "Which tradeoffs are acceptable to this community? Which are not?",
    "Where species agree, what makes the agreement load-bearing?",
    "Where species diverge, which worldview difference is doing the work?",
    "What would you want a v0.2 species to model that wasn't modeled here?",
]


@dataclass
class SpeciesLineupEntry:
    species_id: str
    version: str
    author: str
    license: str
    summary: str


@dataclass
class PerSpeciesSection:
    species_id: str
    version: str
    assumptions_surfaced: List[str]
    tradeoffs_seen: List[str]
    recommended_moves: List[str]
    variance_note: str
    artifact_hash: str


@dataclass
class CrossSpeciesLayer:
    points_of_agreement: List[str] = field(default_factory=list)
    points_of_divergence: List[str] = field(default_factory=list)
    hidden_assumption_tensions: List[str] = field(default_factory=list)


@dataclass
class DeliberationReport:
    question: Question
    species_lineup: List[SpeciesLineupEntry]
    per_species_sections: List[PerSpeciesSection]
    cross_species: CrossSpeciesLayer
    deliberation_prompts: List[str]
    provenance: Provenance


def render_report(
    comparative_run: ComparativeRun, run_result: RunResult
) -> DeliberationReport:
    """Build a DeliberationReport from a ComparativeRun + its RunResult.

    The species lineup is taken from comparative_run; per-species sections
    are taken from run_result.species_outputs; the cross-species layer is
    derived structurally from species declarations (constraint labels and
    objective labels). The result is NOT a string yet — call render_markdown()
    for the human-facing artifact, which self-checks against forbidden shapes.
    """
    species_by_id: Dict[str, Species] = {
        s.species_id: s for s in comparative_run.species
    }
    output_by_id: Dict[str, SpeciesOutput] = {
        o.species_id: o for o in run_result.species_outputs
    }

    lineup = [
        SpeciesLineupEntry(
            species_id=s.species_id,
            version=s.version,
            author=s.author,
            license=s.license,
            summary=_one_paragraph_summary(s),
        )
        for s in comparative_run.species
    ]

    per_species = [
        PerSpeciesSection(
            species_id=o.species_id,
            version=o.species_version,
            assumptions_surfaced=o.assumptions_surfaced,
            tradeoffs_seen=o.tradeoffs_seen,
            recommended_moves=o.recommended_moves,
            variance_note=o.variance_note,
            artifact_hash=o.artifact_hash,
        )
        for o in run_result.species_outputs
    ]

    cross_species = _build_cross_species_layer(species_by_id)

    return DeliberationReport(
        question=run_result.question,
        species_lineup=lineup,
        per_species_sections=per_species,
        cross_species=cross_species,
        deliberation_prompts=list(DELIBERATION_PROMPTS),
        provenance=run_result.provenance,
    )


def render_markdown(report: DeliberationReport) -> str:
    """Render a DeliberationReport as Markdown.

    Self-policed: the rendered text is passed through
    assert_no_forbidden_shapes() before returning. If any SPEC §3.3
    forbidden shape leaks in, this raises ForbiddenShapeError rather
    than handing the violation to a human reader.
    """
    parts: List[str] = []
    parts.append(_render_question(report.question))
    parts.append(_render_lineup(report.species_lineup))
    parts.append(_render_per_species(report.per_species_sections))
    parts.append(_render_cross_species(report.cross_species))
    parts.append(_render_deliberation_prompts(report.deliberation_prompts))
    parts.append(_render_provenance(report.provenance))

    text = "\n\n".join(parts).rstrip() + "\n"
    assert_no_forbidden_shapes(text)
    return text


# ---------- structural cross-species synthesis -------------------------------


def _build_cross_species_layer(
    species_by_id: Dict[str, Species],
) -> CrossSpeciesLayer:
    if len(species_by_id) < 2:
        return CrossSpeciesLayer()

    constraints_by_id: Dict[str, Set[str]] = {
        sid: {c.label for c in s.constraints}
        for sid, s in species_by_id.items()
    }
    objectives_by_id: Dict[str, Set[str]] = {
        sid: {o.label for o in s.objectives}
        for sid, s in species_by_id.items()
    }

    shared_constraints = set.intersection(*constraints_by_id.values())
    points_of_agreement = sorted(
        f"all species declared the constraint {label!r}"
        for label in shared_constraints
    )

    all_objectives = set.union(*objectives_by_id.values())
    points_of_divergence: List[str] = []
    for obj_label in sorted(all_objectives):
        holders = sorted(
            sid for sid, labels in objectives_by_id.items() if obj_label in labels
        )
        if len(holders) < len(objectives_by_id):
            absent = sorted(
                sid for sid in objectives_by_id if sid not in holders
            )
            points_of_divergence.append(
                f"objective {obj_label!r} is held by "
                f"{', '.join(holders)} but not by {', '.join(absent)}"
            )

    hidden_assumption_tensions: List[str] = []
    for sid, constraints in constraints_by_id.items():
        unique = sorted(constraints - shared_constraints)
        for label in unique:
            others = sorted(o for o in constraints_by_id if o != sid)
            hidden_assumption_tensions.append(
                f"{sid} declares constraint {label!r}; "
                f"{', '.join(others)} does not declare it explicitly"
            )

    return CrossSpeciesLayer(
        points_of_agreement=points_of_agreement,
        points_of_divergence=points_of_divergence,
        hidden_assumption_tensions=hidden_assumption_tensions,
    )


def _one_paragraph_summary(species: Species) -> str:
    objective_labels = ", ".join(o.label for o in species.objectives)
    constraint_labels = ", ".join(c.label for c in species.constraints)
    return (
        f"{species.species_id} ({species.author}) — context "
        f"{species.context.get('domain', 'unspecified')} at scale "
        f"{species.context.get('scale', 'unspecified')}; "
        f"declared objectives: {objective_labels}; "
        f"declared constraints: {constraint_labels}."
    )


# ---------- markdown rendering helpers ---------------------------------------


def _render_question(question: Question) -> str:
    return (
        "# Deliberation Report\n\n"
        "## 1. Question\n\n"
        f"> {question.text}\n\n"
        f"- Framing: `{question.framing}`\n"
        f"- Time horizon: {question.time_horizon or 'unspecified'}\n"
        "- This report is deliberation material, not a forecast or a ranking."
    )


def _render_lineup(lineup: List[SpeciesLineupEntry]) -> str:
    rows = ["## 2. Species lineup", ""]
    for entry in lineup:
        rows.append(
            f"### {entry.species_id} `v{entry.version}`\n"
            f"- Author: {entry.author}\n"
            f"- License: {entry.license}\n"
            f"- Summary: {entry.summary}"
        )
    return "\n\n".join(rows)


def _render_per_species(sections: List[PerSpeciesSection]) -> str:
    rows = ["## 3. Per-species output (isolated)", ""]
    for sec in sections:
        rows.append(f"### {sec.species_id} `v{sec.version}`")
        rows.append("**Assumptions surfaced**")
        for a in sec.assumptions_surfaced:
            rows.append(f"- {a}")
        rows.append("\n**Tradeoffs seen**")
        for t in sec.tradeoffs_seen:
            rows.append(f"- {t}")
        rows.append("\n**Recommended moves**")
        for m in sec.recommended_moves:
            rows.append(f"- {m}")
        rows.append("\n**Variance note**")
        rows.append(sec.variance_note)
        rows.append(f"\n**Artifact hash:** `{sec.artifact_hash}`")
    return "\n".join(rows)


def _render_cross_species(cross: CrossSpeciesLayer) -> str:
    rows = [
        "## 4. Cross-species layer (synthesis, NOT ranking)",
        "",
        "This section surfaces where species converge, where they diverge, "
        "and where one species's hidden assumptions would be rejected by "
        "another. It does not produce a ranked outcome and does not "
        "aggregate across species — those shapes are forbidden by the "
        "protocol (SPEC §3.3).",
        "",
        "### Points of agreement",
    ]
    rows.extend(_bulleted(cross.points_of_agreement))
    rows.append("\n### Points of divergence")
    rows.extend(_bulleted(cross.points_of_divergence))
    rows.append("\n### Hidden-assumption tensions")
    rows.extend(_bulleted(cross.hidden_assumption_tensions))
    return "\n".join(rows)


def _render_deliberation_prompts(prompts: List[str]) -> str:
    rows = [
        "## 5. Deliberation prompts (for the human reading)",
        "",
    ]
    for p in prompts:
        rows.append(f"- {p}")
    return "\n".join(rows)


def _render_provenance(prov: Provenance) -> str:
    return (
        "## 6. Provenance appendix\n\n"
        f"- Kernel version: `{prov.kernel_version}`\n"
        f"- Substrate version: `{prov.substrate_version}`\n"
        f"- Timestamp: {prov.timestamp}\n"
        f"- Seed: {prov.seed}\n"
        f"- Inputs hash: `{prov.inputs_hash}`\n"
        "- Re-run: this report is reproducible from the inputs hash + "
        "seed against the same kernel and substrate versions."
    )


def _bulleted(items: List[str]) -> List[str]:
    if not items:
        return ["- (none surfaced at this run)"]
    return [f"- {item}" for item in items]
