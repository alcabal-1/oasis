"""Tests for the Deliberation Report renderer (SPEC §3.3).

End-to-end: load 2 committed species → run the Harness → render the
report → assert structure AND assert the markdown output passes the
forbidden-shape guards by construction. The guards' own tests live in
test_report_forbidden_shapes.py; this file proves the renderer doesn't
trip them when fed real Kernel inputs.
"""

from pathlib import Path

import pytest

from commons_kernel.adapter import load_species
from commons_kernel.adapter.schema import Constraint, Objective, Role, Script
from commons_kernel.harness import (
    ComparativeRun,
    Question,
    RunParameters,
    run_comparative,
)
from commons_kernel.report import (
    DELIBERATION_PROMPTS,
    CrossSpeciesLayer,
    DeliberationReport,
    ForbiddenShapeError,
    PerSpeciesSection,
    render_markdown,
    render_report,
)


SPECIES_DIR = Path(__file__).resolve().parent.parent / "species"
BAYVIEW_QUESTION = (
    "What patterns most sustain 3rd Street small businesses, resident "
    "participation, and housing stability over the next five years?"
)


@pytest.fixture
def bayview_connect():
    return load_species(SPECIES_DIR / "bayview-connect-v0.species.yaml")


@pytest.fixture
def tenant_organizing():
    return load_species(SPECIES_DIR / "tenant-organizing-v0.species.yaml")


@pytest.fixture
def comparative_run(bayview_connect, tenant_organizing):
    return ComparativeRun(
        question=Question(text=BAYVIEW_QUESTION, time_horizon="5 years"),
        species=[bayview_connect, tenant_organizing],
        shared_inputs={"corridor": "3rd-street-bayview-sf"},
        parameters=RunParameters(runs_per_species=3, seed=42),
    )


@pytest.fixture
def report(comparative_run):
    result = run_comparative(comparative_run)
    return render_report(comparative_run, result)


# ---------- structural shape (SPEC §3.3 six sections) ------------------------


def test_report_is_a_deliberation_report(report) -> None:
    assert isinstance(report, DeliberationReport)


def test_report_carries_six_sections(report) -> None:
    assert report.question is not None
    assert report.species_lineup
    assert report.per_species_sections
    assert isinstance(report.cross_species, CrossSpeciesLayer)
    assert report.deliberation_prompts
    assert report.provenance is not None


def test_lineup_matches_input_species(report, comparative_run) -> None:
    lineup_ids = [e.species_id for e in report.species_lineup]
    species_ids = [s.species_id for s in comparative_run.species]
    assert lineup_ids == species_ids


def test_per_species_section_per_species(report, comparative_run) -> None:
    assert len(report.per_species_sections) == len(comparative_run.species)
    for sec in report.per_species_sections:
        assert isinstance(sec, PerSpeciesSection)
        assert sec.assumptions_surfaced
        assert sec.tradeoffs_seen
        assert sec.recommended_moves
        assert sec.variance_note
        assert len(sec.artifact_hash) == 64


def test_deliberation_prompts_present(report) -> None:
    assert report.deliberation_prompts == list(DELIBERATION_PROMPTS)
    assert len(report.deliberation_prompts) >= 3


def test_provenance_appendix_carries_fields(report) -> None:
    prov = report.provenance
    assert prov.kernel_version
    assert prov.timestamp
    assert len(prov.inputs_hash) == 64


# ---------- cross-species layer (synthesis, NOT ranking) ---------------------


def test_cross_species_surfaces_no_displacement_agreement(report) -> None:
    """Both committed species declare a no-displacement constraint, so the
    structural agreement layer should surface that label."""
    agreement_text = " ".join(report.cross_species.points_of_agreement)
    assert "no-displacement" in agreement_text


def test_cross_species_surfaces_objective_divergence(report) -> None:
    """The two species have different optimization targets — the divergence
    layer must surface that without naming a winner."""
    div = report.cross_species.points_of_divergence
    assert div, "expected at least one point of divergence"
    text = " ".join(div).lower()
    # bayview-connect-v0's objectives don't appear in tenant-organizing-v0
    assert any(
        bayview_only in text
        for bayview_only in [
            "small-business-anchor-retention",
            "resident-participation",
            "housing-stability",
            "trust-density",
        ]
    )


def test_cross_species_surfaces_hidden_assumption_tensions(report) -> None:
    tensions = report.cross_species.hidden_assumption_tensions
    assert tensions, "expected at least one hidden-assumption tension"
    text = " ".join(tensions).lower()
    # tenant-organizing-v0 makes power-analysis-explicit; bayview-connect-v0 does not
    assert "power-analysis-explicit" in text or "handshake" in text


def test_cross_species_layer_does_not_name_a_winner(report) -> None:
    """The cross-species layer's content must already be guard-clean."""
    layer_text = "\n".join(
        report.cross_species.points_of_agreement
        + report.cross_species.points_of_divergence
        + report.cross_species.hidden_assumption_tensions
    )
    from commons_kernel.report.forbidden_shapes import check_forbidden_shapes

    assert check_forbidden_shapes(layer_text) == []


# ---------- render_markdown: end-to-end, self-policed ------------------------


def test_render_markdown_returns_string(report) -> None:
    md = render_markdown(report)
    assert isinstance(md, str)
    assert md.endswith("\n")


def test_render_markdown_contains_all_six_section_headings(report) -> None:
    md = render_markdown(report)
    for heading in [
        "## 1. Question",
        "## 2. Species lineup",
        "## 3. Per-species output",
        "## 4. Cross-species layer",
        "## 5. Deliberation prompts",
        "## 6. Provenance appendix",
    ]:
        assert heading in md, f"missing section heading: {heading}"


def test_render_markdown_passes_forbidden_shape_guards(report) -> None:
    """The whole point of guards-first: the renderer's actual output on
    real Kernel inputs must not trip any SPEC §3.3 forbidden shape."""
    md = render_markdown(report)
    from commons_kernel.report.forbidden_shapes import check_forbidden_shapes

    violations = check_forbidden_shapes(md)
    assert violations == [], (
        "renderer output tripped forbidden-shape guards: " + "\n  ".join(violations)
    )


def test_render_markdown_quotes_question_verbatim(report) -> None:
    md = render_markdown(report)
    assert BAYVIEW_QUESTION in md


def test_render_markdown_includes_provenance_hashes(report) -> None:
    md = render_markdown(report)
    assert report.provenance.inputs_hash in md
    for sec in report.per_species_sections:
        assert sec.artifact_hash in md


def test_render_markdown_declares_no_ranking(report) -> None:
    md = render_markdown(report)
    assert "NOT ranking" in md or "not a forecast or a ranking" in md


# ---------- renderer self-policing: ForbiddenShapeError on trip --------------


def test_render_markdown_raises_if_output_contains_forbidden_shape(report) -> None:
    """Inject a forbidden phrase into the report's content and confirm
    render_markdown refuses to emit it — self-policing is non-negotiable."""
    report.cross_species.points_of_agreement.append(
        "The winner is bayview-connect-v0."
    )
    with pytest.raises(ForbiddenShapeError):
        render_markdown(report)


# ---------- N>2 species --------------------------------------------------------


def test_renderer_handles_three_species(bayview_connect, tenant_organizing):
    """Doctrine must hold for N=3 too — make a synthetic third species and
    confirm shape + guard-cleanliness."""
    from dataclasses import replace

    from commons_kernel.adapter.schema import (
        DmrvHooks,
        Species,
    )

    third = Species(
        species_id="synthetic-third-v0",
        version="0.0.1",
        author="test",
        authorship_signature="csos-draft:pending-codesign",
        license="AGPL-3.0",
        context={
            "domain": "test-domain",
            "scale": "test-scale",
            "parameters": {},
        },
        roles=[Role(name="r", archetype="a", agency="g", incentives="i")],
        scripts=[
            Script(
                trigger="t",
                actors=["r"],
                arc="a-rises",
                consequence="c-follows",
            )
        ],
        objectives=[Objective(label="some-unique-objective")],
        constraints=[
            Constraint(label="no-displacement", rationale="shared"),
            Constraint(label="some-unique-constraint", rationale="unique"),
        ],
        dmrv_hooks=DmrvHooks(),
    )

    run = ComparativeRun(
        question=Question(text="test question?", time_horizon="1 year"),
        species=[bayview_connect, tenant_organizing, third],
        shared_inputs={},
        parameters=RunParameters(seed=1),
    )
    result = run_comparative(run)
    report = render_report(run, result)

    assert len(report.species_lineup) == 3
    assert len(report.per_species_sections) == 3
    md = render_markdown(report)
    assert "synthetic-third-v0" in md
