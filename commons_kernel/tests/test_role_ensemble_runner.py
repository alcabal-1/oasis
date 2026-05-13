"""Tests for the RoleEnsembleRunner (L4 multi-perspective species reasoning).

This runner elicits one perspective per role within a species, then
aggregates with role attribution. It demonstrates the multi-agent path
without OASIS's REDDIT/TWITTER-specific shell (the L4-as-originally-
framed architectural mismatch is documented in
role_ensemble_runner.py's module docstring).
"""

import json
from pathlib import Path
from typing import Any

import pytest

from commons_kernel.adapter import load_species
from commons_kernel.harness import (
    ComparativeRun,
    MockModelClient,
    ModelClientError,
    Question,
    RoleEnsembleRunner,
    RunParameters,
    SpeciesOutput,
    mock_json_response,
    run_comparative,
)
from commons_kernel.harness.role_ensemble_runner import (
    MODE_CONVERSATIONAL,
    build_role_system_prompt,
    build_role_user_prompt,
)
from commons_kernel.report import render_markdown, render_report


SPECIES_DIR = Path(__file__).resolve().parent.parent / "species"


@pytest.fixture
def bayview_connect():
    return load_species(SPECIES_DIR / "bayview-connect-v0.species.yaml")


@pytest.fixture
def tenant_organizing():
    return load_species(SPECIES_DIR / "tenant-organizing-v0.species.yaml")


@pytest.fixture
def question():
    return Question(text="Test question?", time_horizon="5 years")


# ---------- mode validation -------------------------------------------------


def test_independent_mode_is_default() -> None:
    runner = RoleEnsembleRunner(client=MockModelClient())
    assert runner.mode == "independent"


def test_conversational_mode_not_yet_implemented() -> None:
    with pytest.raises(NotImplementedError, match="not yet implemented"):
        RoleEnsembleRunner(client=MockModelClient(), mode=MODE_CONVERSATIONAL)


# ---------- role-scoped prompt construction ---------------------------------


def test_role_system_prompt_names_the_specific_role(bayview_connect) -> None:
    role = bayview_connect.roles[0]
    prompt = build_role_system_prompt(bayview_connect, role)
    assert f'IN-CHARACTER as the role "{role.name}"' in prompt
    assert role.archetype in prompt
    assert role.agency in prompt
    assert role.incentives in prompt


def test_role_system_prompt_lists_other_roles_as_counterparts(
    bayview_connect,
) -> None:
    role = bayview_connect.roles[0]
    prompt = build_role_system_prompt(bayview_connect, role)
    # Other roles appear as counterparts but not as the speaker
    for other in bayview_connect.roles[1:]:
        assert other.name in prompt
    # The role-specific line ("YOUR ROLE: ... Name: <role.name>") appears
    assert f"Name: {role.name}" in prompt


def test_role_system_prompt_includes_species_constraints(bayview_connect) -> None:
    role = bayview_connect.roles[0]
    prompt = build_role_system_prompt(bayview_connect, role)
    for c in bayview_connect.constraints:
        assert c.label in prompt


def test_role_system_prompt_forbids_prediction_language(bayview_connect) -> None:
    role = bayview_connect.roles[0]
    prompt = build_role_system_prompt(bayview_connect, role)
    assert "FORBIDDEN" in prompt.upper()
    assert "% chance" in prompt


def test_role_system_prompt_includes_corpus_when_present(bayview_connect) -> None:
    """bayview-connect-v0 has a corpus from L2; it should appear in role prompts too."""
    role = bayview_connect.roles[0]
    prompt = build_role_system_prompt(bayview_connect, role, corpus=bayview_connect.corpus)
    assert "BEGIN REFERENCE CORPUS" in prompt


def test_role_user_prompt_quotes_question(question) -> None:
    prompt = build_role_user_prompt(
        question=question,
        shared_inputs={},
        run_index=1,
        runs_total=1,
    )
    assert question.text in prompt
    assert "5 years" in prompt


# ---------- happy path: one call per role -----------------------------------


def test_ensemble_runner_calls_llm_once_per_role(bayview_connect, question) -> None:
    n_roles = len(bayview_connect.roles)
    client = MockModelClient(
        responses=[
            mock_json_response([f"a{i}"], [f"t{i}"], [f"m{i}"], f"sig{i}")
            for i in range(n_roles)
        ]
    )
    runner = RoleEnsembleRunner(client=client)
    output = runner.run(
        species=bayview_connect,
        question=question,
        shared_inputs={},
        seed=1,
        runs_per_species=1,
    )
    assert isinstance(output, SpeciesOutput)
    assert len(client.calls) == n_roles
    # Each call's system prompt names a distinct role
    role_names_in_calls = []
    for call in client.calls:
        for r in bayview_connect.roles:
            if f'IN-CHARACTER as the role "{r.name}"' in call.system:
                role_names_in_calls.append(r.name)
                break
    assert sorted(role_names_in_calls) == sorted(
        r.name for r in bayview_connect.roles
    )


def test_ensemble_output_carries_role_attribution(
    bayview_connect, question
) -> None:
    """Each aggregated item is prefixed with [role_name] so the report
    layer can surface intra-species role tensions."""
    n_roles = len(bayview_connect.roles)
    client = MockModelClient(
        responses=[
            mock_json_response([f"role-{i}-assumption"], [f"role-{i}-tradeoff"], [f"role-{i}-move"])
            for i in range(n_roles)
        ]
    )
    runner = RoleEnsembleRunner(client=client)
    output = runner.run(
        species=bayview_connect,
        question=question,
        shared_inputs={},
        seed=1,
        runs_per_species=1,
    )
    # Every item is role-attributed
    for a in output.assumptions_surfaced:
        assert a.startswith("[") and "]" in a
    for r in bayview_connect.roles:
        assert any(f"[{r.name}]" in a for a in output.assumptions_surfaced)


def test_ensemble_runner_uses_corpus(bayview_connect, question) -> None:
    client = MockModelClient(
        responses=[mock_json_response(["a"], ["t"], ["m"])] * 10
    )
    runner = RoleEnsembleRunner(client=client)
    runner.run(
        species=bayview_connect,
        question=question,
        shared_inputs={},
        seed=1,
        runs_per_species=1,
    )
    # Bayview-connect has a corpus (handshake-grammar.md etc) — it should
    # appear in every role's system prompt
    for call in client.calls:
        assert "BEGIN REFERENCE CORPUS" in call.system


def test_ensemble_runner_renders_evidence_in_user_prompt(
    bayview_connect, question, tmp_path
) -> None:
    from commons_kernel.evidence import load_evidence_packet

    yaml_text = """\
evidence:
  question_id: q-1
  question_text: "Test question?"
  time_horizon: "5 years"
  last_updated: "2026-05-12"
  curator: test
  items:
    - id: e1
      claim: "An evidence claim about the corridor."
      citation: "Source"
      source_type: community
      date: "2026-05-12"
      provenance_note: "test"
"""
    p = tmp_path / "q-1.evidence.yaml"
    p.write_text(yaml_text)
    packet = load_evidence_packet(p)

    n_roles = len(bayview_connect.roles)
    client = MockModelClient(
        responses=[mock_json_response(["a"], ["t"], ["m"])] * n_roles
    )
    runner = RoleEnsembleRunner(client=client)
    runner.run(
        species=bayview_connect,
        question=question,
        shared_inputs={},
        seed=1,
        runs_per_species=1,
        evidence_packet=packet,
    )
    for call in client.calls:
        assert "SHARED EVIDENCE PACKET" in call.user


# ---------- per-role seed differentiation -----------------------------------


def test_per_role_seeds_differ_across_roles(bayview_connect, question) -> None:
    n_roles = len(bayview_connect.roles)
    client = MockModelClient(
        responses=[mock_json_response(["a"], ["t"], ["m"])] * n_roles
    )
    runner = RoleEnsembleRunner(client=client)
    runner.run(
        species=bayview_connect,
        question=question,
        shared_inputs={},
        seed=42,
        runs_per_species=1,
    )
    seeds = [c.seed for c in client.calls]
    assert len(set(seeds)) == n_roles, (
        "each role must get a distinct per-role seed"
    )


# ---------- forbidden-shape guards stay in force ----------------------------


def test_forbidden_role_output_triggers_retry(bayview_connect, question) -> None:
    """If a role's first response trips guards, runner retries; second
    clean response is accepted."""
    n_roles = len(bayview_connect.roles)
    # First role will trip then recover; remaining roles produce clean output
    bad = mock_json_response(["I assume 47% chance of vacancy."], ["t"], ["m"])
    good = mock_json_response(["clean assumption"], ["t"], ["m"])
    responses = [bad, good] + [
        mock_json_response(["clean"], ["t"], ["m"]) for _ in range(n_roles - 1)
    ]
    client = MockModelClient(responses=responses)
    runner = RoleEnsembleRunner(client=client)
    output = runner.run(
        species=bayview_connect,
        question=question,
        shared_inputs={},
        seed=1,
        runs_per_species=1,
    )
    # The forbidden "47% chance" did not make it into the output
    full_text = " ".join(output.assumptions_surfaced)
    assert "47%" not in full_text
    # First role consumed 2 responses (one rejected, one accepted)
    assert len(client.calls) == n_roles + 1


def test_unrecoverable_forbidden_output_raises(bayview_connect, question) -> None:
    bad = mock_json_response(["I assume 70% chance of X."], ["t"], ["m"])
    client = MockModelClient(responses=[bad, bad])
    runner = RoleEnsembleRunner(client=client, max_retries=1)
    with pytest.raises(ModelClientError, match="elicitation failed"):
        runner.run(
            species=bayview_connect,
            question=question,
            shared_inputs={},
            seed=1,
            runs_per_species=1,
        )


# ---------- empty species ---------------------------------------------------


def test_species_with_no_roles_raises() -> None:
    """A real species must have >= 1 role per Species.validate(), but if
    one is passed with empty roles (e.g., constructed for a test), the
    ensemble runner refuses to run."""
    from commons_kernel.adapter.schema import (
        Constraint,
        DmrvHooks,
        Objective,
        Species,
    )

    s = Species(
        species_id="no-roles-v0",
        version="0.0.1",
        author="t",
        authorship_signature="sig",
        license="AGPL-3.0",
        context={"domain": "x", "scale": "y", "parameters": {}},
        roles=[],  # empty
        scripts=[],
        objectives=[Objective(label="o")],
        constraints=[Constraint(label="c", rationale="r")],
        dmrv_hooks=DmrvHooks(),
    )
    runner = RoleEnsembleRunner(client=MockModelClient())
    with pytest.raises(ValueError, match="at least one role"):
        runner.run(
            species=s,
            question=Question(text="q?"),
            shared_inputs={},
            seed=1,
            runs_per_species=1,
        )


# ---------- end-to-end with the harness -------------------------------------


def test_end_to_end_with_role_ensemble_runner(
    bayview_connect, tenant_organizing, question
) -> None:
    """Full pipeline: ComparativeRun → run_comparative(runner=
    RoleEnsembleRunner) → render_report → render_markdown. Output is
    role-attributed and stays guard-clean."""
    def handler(*, system: str, user: str, **_: Any) -> str:
        # Make the response varied but bounded — extract a role name
        # from the system prompt and echo it.
        marker = 'IN-CHARACTER as the role "'
        idx = system.find(marker)
        role_name = "unknown"
        if idx != -1:
            start = idx + len(marker)
            end = system.find('"', start)
            role_name = system[start:end]
        return mock_json_response(
            [f"As a {role_name}, I assume corridor trust is load-bearing."],
            [f"As a {role_name}, the tradeoff is between visibility and overreach."],
            [f"As a {role_name}, I would propose a small concrete convening."],
            f"{role_name}-voice",
        )

    client = MockModelClient(handler=handler)
    runner = RoleEnsembleRunner(client=client)
    run = ComparativeRun(
        question=question,
        species=[bayview_connect, tenant_organizing],
        shared_inputs={"corridor": "3rd-street-bayview-sf"},
        parameters=RunParameters(runs_per_species=1, seed=42),
    )
    result = run_comparative(run, runner=runner)
    # Two species outputs
    assert len(result.species_outputs) == 2
    for out in result.species_outputs:
        # Per-species output carries role attributions
        joined = " ".join(out.assumptions_surfaced)
        assert "[" in joined and "]" in joined

    report = render_report(run, result)
    md = render_markdown(report)
    # The rendered report contains role-attributed content and stays guard-clean
    assert "small-business-owner" in md or "tenant" in md
