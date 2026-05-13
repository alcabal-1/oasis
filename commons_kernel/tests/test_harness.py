"""Tests for the Comparative Harness (SPEC §3.2).

Locks the hard contract rules:
  - prediction framing is rejected at construction
  - minimum 2 species per run
  - duplicate species_ids rejected
  - invalid species rejected (must validate() clean before they can run)
  - isolation: one species mutating shared_inputs cannot affect another
  - reproducibility: same inputs + seed → same inputs_hash and same
    per-species artifact_hash
  - cross-species synthesis does NOT appear in RunResult (that belongs
    to the Report layer)
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pytest

from commons_kernel.adapter import load_species
from commons_kernel.adapter.schema import (
    Constraint,
    DmrvHooks,
    Objective,
    Role,
    Script,
    Species,
)
from commons_kernel.harness import (
    FRAMING_DELIBERATION,
    ISOLATION_STRICT,
    ComparativeRun,
    HarnessContractError,
    Question,
    RunParameters,
    RunResult,
    SpeciesOutput,
    SpeciesRunner,
    StubRunner,
    run_comparative,
)


SPECIES_DIR = Path(__file__).resolve().parent.parent / "species"
BAYVIEW_QUESTION = (
    "What patterns most sustain 3rd Street small businesses, resident "
    "participation, and housing stability over the next five years?"
)


# ---------- fixtures ---------------------------------------------------------


@pytest.fixture
def bayview_connect() -> Species:
    return load_species(SPECIES_DIR / "bayview-connect-v0.species.yaml")


@pytest.fixture
def tenant_organizing() -> Species:
    return load_species(SPECIES_DIR / "tenant-organizing-v0.species.yaml")


@pytest.fixture
def question() -> Question:
    return Question(text=BAYVIEW_QUESTION, time_horizon="5 years")


@pytest.fixture
def two_species_run(bayview_connect, tenant_organizing, question) -> ComparativeRun:
    return ComparativeRun(
        question=question,
        species=[bayview_connect, tenant_organizing],
        shared_inputs={"corridor": "3rd-street-bayview-sf"},
        parameters=RunParameters(runs_per_species=3, seed=42),
    )


# ---------- Question contract ------------------------------------------------


def test_question_default_framing_is_deliberation() -> None:
    q = Question(text="any question")
    assert q.framing == FRAMING_DELIBERATION


def test_question_rejects_prediction_framing() -> None:
    with pytest.raises(HarnessContractError, match="framing"):
        Question(text="any question", framing="prediction")


def test_question_rejects_forecast_framing() -> None:
    with pytest.raises(HarnessContractError, match="framing"):
        Question(text="any question", framing="forecast")


def test_question_rejects_empty_text() -> None:
    with pytest.raises(HarnessContractError, match="cannot be empty"):
        Question(text="   ")


# ---------- RunParameters contract -------------------------------------------


def test_run_parameters_isolation_must_be_strict() -> None:
    with pytest.raises(HarnessContractError, match="isolation"):
        RunParameters(isolation="loose")


def test_run_parameters_runs_per_species_at_least_one() -> None:
    with pytest.raises(HarnessContractError, match="runs_per_species"):
        RunParameters(runs_per_species=0)


# ---------- ComparativeRun contract ------------------------------------------


def test_comparative_run_requires_min_two_species(bayview_connect, question) -> None:
    with pytest.raises(HarnessContractError, match=">= 2 species"):
        ComparativeRun(question=question, species=[bayview_connect])


def test_comparative_run_rejects_duplicate_species_ids(
    bayview_connect, question
) -> None:
    with pytest.raises(HarnessContractError, match="unique"):
        ComparativeRun(
            question=question,
            species=[bayview_connect, bayview_connect],
        )


def test_comparative_run_rejects_invalid_species(question, bayview_connect) -> None:
    bad = Species(
        species_id="bad-v0",
        version="0.0.1",
        author="x",
        authorship_signature="",  # unsigned → fails validate()
        license="AGPL-3.0",
        context={"domain": "x", "scale": "y", "parameters": {}},
        roles=[Role(name="r", archetype="a", agency="g", incentives="i")],
        scripts=[],
        objectives=[Objective(label="some-good-label")],
        constraints=[Constraint(label="c", rationale="r")],
        dmrv_hooks=DmrvHooks(),
    )
    with pytest.raises(HarnessContractError, match="failed validate"):
        ComparativeRun(question=question, species=[bayview_connect, bad])


# ---------- run_comparative — happy path -------------------------------------


def test_run_comparative_emits_one_output_per_species(two_species_run) -> None:
    result = run_comparative(two_species_run)
    assert isinstance(result, RunResult)
    assert len(result.species_outputs) == 2
    out_ids = {o.species_id for o in result.species_outputs}
    assert out_ids == {"bayview-connect-v0", "tenant-organizing-v0"}


def test_run_comparative_output_shape(two_species_run) -> None:
    result = run_comparative(two_species_run)
    for out in result.species_outputs:
        assert isinstance(out, SpeciesOutput)
        assert out.assumptions_surfaced, "every species must surface assumptions"
        assert out.tradeoffs_seen, "every species must surface tradeoffs"
        assert out.recommended_moves, "every species must surface moves"
        assert out.variance_note, "every species must report variance"
        assert len(out.artifact_hash) == 64  # sha256 hex


def test_run_result_carries_no_cross_species_synthesis(two_species_run) -> None:
    """SPEC §3.2: cross-species synthesis is the Report layer's job, NOT the
    Harness layer's. RunResult exposes per-species outputs + provenance only.
    """
    result = run_comparative(two_species_run)
    public_attrs = {f for f in result.__dataclass_fields__}
    assert public_attrs == {"question", "species_outputs", "provenance"}, (
        f"RunResult must not introduce cross-species synthesis fields; "
        f"got {public_attrs}"
    )


# ---------- isolation guarantee ----------------------------------------------


class _MutatingRunner:
    """Test runner that mutates the shared_inputs dict it receives. If the
    harness isn't isolating properly, the second species will see the
    mutation from the first species's run."""

    def __init__(self) -> None:
        self.observed_inputs: list[Dict[str, Any]] = []

    def run(
        self, species, question, shared_inputs, seed, runs_per_species,
        evidence_packet=None,
    ):
        self.observed_inputs.append({k: v for k, v in shared_inputs.items()})
        shared_inputs["polluted_by"] = species.species_id
        return StubRunner().run(
            species, question, shared_inputs, seed, runs_per_species,
            evidence_packet=evidence_packet,
        )


def test_species_cannot_pollute_another_species_shared_inputs(
    two_species_run,
) -> None:
    runner = _MutatingRunner()
    run_comparative(two_species_run, runner=runner)

    assert len(runner.observed_inputs) == 2
    for observed in runner.observed_inputs:
        assert "polluted_by" not in observed, (
            "isolation violated: one species saw another's intermediate "
            "state (SPEC §3.2)"
        )
    # And the original input dict on the ComparativeRun is also untouched
    assert "polluted_by" not in two_species_run.shared_inputs


def test_isolation_default_is_strict() -> None:
    params = RunParameters()
    assert params.isolation == ISOLATION_STRICT


# ---------- reproducibility --------------------------------------------------


def test_same_inputs_same_seed_produce_identical_inputs_hash(
    two_species_run,
) -> None:
    r1 = run_comparative(two_species_run)
    r2 = run_comparative(two_species_run)
    assert r1.provenance.inputs_hash == r2.provenance.inputs_hash


def test_same_inputs_same_seed_produce_identical_artifact_hashes(
    two_species_run,
) -> None:
    r1 = run_comparative(two_species_run)
    r2 = run_comparative(two_species_run)
    hashes_1 = {o.species_id: o.artifact_hash for o in r1.species_outputs}
    hashes_2 = {o.species_id: o.artifact_hash for o in r2.species_outputs}
    assert hashes_1 == hashes_2


def test_different_seed_produces_different_artifact_hashes(
    bayview_connect, tenant_organizing, question
) -> None:
    run_a = ComparativeRun(
        question=question,
        species=[bayview_connect, tenant_organizing],
        shared_inputs={"k": "v"},
        parameters=RunParameters(seed=1),
    )
    run_b = ComparativeRun(
        question=question,
        species=[bayview_connect, tenant_organizing],
        shared_inputs={"k": "v"},
        parameters=RunParameters(seed=999),
    )
    hashes_a = {o.species_id: o.artifact_hash for o in run_comparative(run_a).species_outputs}
    hashes_b = {o.species_id: o.artifact_hash for o in run_comparative(run_b).species_outputs}
    for sid in hashes_a:
        assert hashes_a[sid] != hashes_b[sid]


def test_different_shared_inputs_produce_different_inputs_hash(
    bayview_connect, tenant_organizing, question
) -> None:
    base = ComparativeRun(
        question=question,
        species=[bayview_connect, tenant_organizing],
        shared_inputs={"k": "v1"},
    )
    other = ComparativeRun(
        question=question,
        species=[bayview_connect, tenant_organizing],
        shared_inputs={"k": "v2"},
    )
    assert (
        run_comparative(base).provenance.inputs_hash
        != run_comparative(other).provenance.inputs_hash
    )


# ---------- provenance -------------------------------------------------------


def test_provenance_carries_required_fields(two_species_run) -> None:
    fixed_now = datetime(2026, 5, 12, 12, 0, 0, tzinfo=timezone.utc)
    result = run_comparative(
        two_species_run, substrate_version="oasis@abc1234", now=fixed_now
    )
    prov = result.provenance
    assert prov.kernel_version  # non-empty
    assert prov.substrate_version == "oasis@abc1234"
    assert prov.timestamp == fixed_now.isoformat()
    assert len(prov.inputs_hash) == 64
    assert prov.seed == two_species_run.parameters.seed


# ---------- pluggable runner -------------------------------------------------


class _CountingRunner:
    def __init__(self) -> None:
        self.call_count = 0

    def run(
        self, species, question, shared_inputs, seed, runs_per_species,
        evidence_packet=None,
    ):
        self.call_count += 1
        return StubRunner().run(
            species, question, shared_inputs, seed, runs_per_species,
            evidence_packet=evidence_packet,
        )


def test_custom_runner_called_once_per_species(two_species_run) -> None:
    runner = _CountingRunner()
    run_comparative(two_species_run, runner=runner)
    assert runner.call_count == 2


def test_species_runner_is_a_protocol() -> None:
    """StubRunner satisfies the SpeciesRunner Protocol without explicit
    inheritance — structural typing keeps the contract minimal."""
    runner: SpeciesRunner = StubRunner()  # type-check at runtime
    assert hasattr(runner, "run")
