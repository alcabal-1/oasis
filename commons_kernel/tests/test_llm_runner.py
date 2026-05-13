"""Tests for LLMRunner (SPEC §3.2 reasoning layer, L1).

Uses MockModelClient — no real API calls, deterministic outputs. The L1
contract: ModelClient Protocol is provider-agnostic; LLMRunner builds
in-character prompts from species declarations; output is JSON-parsed,
guard-checked per run, aggregated across runs with a variance note.

Real-provider integration (CAMEL / Anthropic / OpenAI / local) is a
separate concern and lives behind the same Protocol — those tests live
in their own files when those adapters land.
"""

from pathlib import Path
from typing import Any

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
    ComparativeRun,
    LLMRunner,
    MockModelClient,
    ModelClientError,
    Question,
    RunParameters,
    SpeciesOutput,
    build_system_prompt,
    build_user_prompt,
    mock_json_response,
    run_comparative,
)
from commons_kernel.report import render_markdown, render_report


SPECIES_DIR = Path(__file__).resolve().parent.parent / "species"
BAYVIEW_QUESTION = (
    "What patterns most sustain 3rd Street small businesses, resident "
    "participation, and housing stability over the next five years?"
)


@pytest.fixture
def bayview_connect() -> Species:
    return load_species(SPECIES_DIR / "bayview-connect-v0.species.yaml")


@pytest.fixture
def tenant_organizing() -> Species:
    return load_species(SPECIES_DIR / "tenant-organizing-v0.species.yaml")


@pytest.fixture
def question() -> Question:
    return Question(text=BAYVIEW_QUESTION, time_horizon="5 years")


# ---------- prompt construction ---------------------------------------------


def test_system_prompt_declares_species_identity(bayview_connect) -> None:
    prompt = build_system_prompt(bayview_connect)
    assert bayview_connect.species_id in prompt
    assert bayview_connect.version in prompt
    assert bayview_connect.author in prompt


def test_system_prompt_includes_all_declared_roles(bayview_connect) -> None:
    prompt = build_system_prompt(bayview_connect)
    for role in bayview_connect.roles:
        assert role.name in prompt
        assert role.agency in prompt


def test_system_prompt_includes_all_constraints(bayview_connect) -> None:
    prompt = build_system_prompt(bayview_connect)
    for c in bayview_connect.constraints:
        assert c.label in prompt
        assert c.rationale in prompt


def test_system_prompt_forbids_prediction_language(bayview_connect) -> None:
    prompt = build_system_prompt(bayview_connect)
    # Instructions name the forbidden patterns explicitly
    assert "FORBIDDEN" in prompt.upper()
    assert "% chance" in prompt or "X% chance" in prompt
    assert "deliberation" in prompt.lower()


def test_system_prompt_specifies_json_schema(bayview_connect) -> None:
    prompt = build_system_prompt(bayview_connect)
    assert "assumptions_surfaced" in prompt
    assert "tradeoffs_seen" in prompt
    assert "recommended_moves" in prompt


def test_user_prompt_quotes_question_verbatim(question) -> None:
    prompt = build_user_prompt(
        question=question,
        shared_inputs={"corridor": "3rd-street-bayview-sf"},
        run_index=1,
        runs_total=3,
    )
    assert BAYVIEW_QUESTION in prompt
    assert "5 years" in prompt
    assert "3rd-street-bayview-sf" in prompt
    assert "run 1 of 3" in prompt


# ---------- happy path: single run ------------------------------------------


def test_single_run_parses_canned_response(bayview_connect, question) -> None:
    client = MockModelClient(
        responses=[
            mock_json_response(
                assumptions=["I assume foot-traffic is the leading indicator."],
                tradeoffs=["Anchor retention may trade against affordability."],
                moves=["I would recommend a corridor-wide foot-traffic pact."],
                run_signature="emphasis: anchor-retention",
            ),
        ]
    )
    runner = LLMRunner(client=client)
    output = runner.run(
        species=bayview_connect,
        question=question,
        shared_inputs={"corridor": "3rd-street-bayview-sf"},
        seed=42,
        runs_per_species=1,
    )
    assert isinstance(output, SpeciesOutput)
    assert output.species_id == bayview_connect.species_id
    assert "foot-traffic" in " ".join(output.assumptions_surfaced)
    assert "anchor retention" in " ".join(output.tradeoffs_seen).lower()
    assert "foot-traffic pact" in " ".join(output.recommended_moves)
    assert len(output.artifact_hash) == 64
    assert "aggregated across 1 runs" in output.variance_note


def test_client_receives_in_character_system_prompt(bayview_connect, question) -> None:
    client = MockModelClient(
        responses=[mock_json_response(["a1"], ["t1"], ["m1"])],
    )
    runner = LLMRunner(client=client)
    runner.run(
        species=bayview_connect,
        question=question,
        shared_inputs={},
        seed=1,
        runs_per_species=1,
    )
    assert len(client.calls) == 1
    call = client.calls[0]
    assert bayview_connect.species_id in call.system
    assert BAYVIEW_QUESTION in call.user


# ---------- variance across N runs ------------------------------------------


def test_multi_run_aggregates_outputs(bayview_connect, question) -> None:
    client = MockModelClient(
        responses=[
            mock_json_response(
                assumptions=["A1 stable", "A2 run-1-only"],
                tradeoffs=["T1 stable"],
                moves=["M1 stable"],
                run_signature="r1",
            ),
            mock_json_response(
                assumptions=["A1 stable", "A3 run-2-only"],
                tradeoffs=["T1 stable"],
                moves=["M1 stable"],
                run_signature="r2",
            ),
            mock_json_response(
                assumptions=["A1 stable"],
                tradeoffs=["T1 stable", "T2 run-3-only"],
                moves=["M1 stable", "M2 run-3-only"],
                run_signature="r3",
            ),
        ]
    )
    runner = LLMRunner(client=client)
    output = runner.run(
        species=bayview_connect,
        question=question,
        shared_inputs={},
        seed=42,
        runs_per_species=3,
    )
    # The stable items appear in all 3 runs; variants in 1
    assert "A1 stable" in output.assumptions_surfaced
    assert "A2 run-1-only" in output.assumptions_surfaced
    assert "T1 stable" in output.tradeoffs_seen
    assert "M2 run-3-only" in output.recommended_moves

    # Variance note describes the spread
    note = output.variance_note
    assert "aggregated across 3 runs" in note
    assert "Stable across runs" in note
    assert "Variant" in note
    # Run signatures surface in the note
    assert "r1" in note and "r2" in note and "r3" in note


def test_per_run_seed_differs_across_runs(bayview_connect, question) -> None:
    client = MockModelClient(
        responses=[mock_json_response(["a"], ["t"], ["m"]) for _ in range(3)]
    )
    runner = LLMRunner(client=client)
    runner.run(
        species=bayview_connect,
        question=question,
        shared_inputs={},
        seed=10,
        runs_per_species=3,
    )
    seeds = [c.seed for c in client.calls]
    assert len(set(seeds)) == 3
    assert seeds == [10001, 10002, 10003]  # base * 1000 + index


# ---------- forbidden-shape guards in the loop ------------------------------


def test_forbidden_output_triggers_retry(bayview_connect, question) -> None:
    """A run that emits "47% chance" is rejected and retried with a
    corrective prompt; the second attempt's clean output is accepted."""
    forbidden = mock_json_response(
        assumptions=["I assume 47% chance of displacement."],
        tradeoffs=["t"],
        moves=["m"],
    )
    clean = mock_json_response(
        assumptions=["I assume displacement risk is structurally elevated."],
        tradeoffs=["t"],
        moves=["m"],
    )
    client = MockModelClient(responses=[forbidden, clean])
    runner = LLMRunner(client=client)
    output = runner.run(
        species=bayview_connect,
        question=question,
        shared_inputs={},
        seed=1,
        runs_per_species=1,
    )
    assert "47%" not in " ".join(output.assumptions_surfaced)
    assert len(client.calls) == 2  # one rejected, one accepted


def test_two_forbidden_outputs_in_a_row_raise(bayview_connect, question) -> None:
    """If retries are exhausted on forbidden shapes, raise loudly rather
    than silently emit forbidden text."""
    forbidden = mock_json_response(
        assumptions=["I assume there's a 70% chance of vacancy."],
        tradeoffs=["t"],
        moves=["m"],
    )
    client = MockModelClient(responses=[forbidden, forbidden])
    runner = LLMRunner(client=client, max_retries=1)
    with pytest.raises(ModelClientError, match="forbidden shapes"):
        runner.run(
            species=bayview_connect,
            question=question,
            shared_inputs={},
            seed=1,
            runs_per_species=1,
        )


# ---------- JSON parsing robustness -----------------------------------------


def test_code_fenced_json_is_accepted(bayview_connect, question) -> None:
    fenced = "```json\n" + mock_json_response(["a"], ["t"], ["m"]) + "\n```"
    client = MockModelClient(responses=[fenced])
    runner = LLMRunner(client=client)
    output = runner.run(
        species=bayview_connect,
        question=question,
        shared_inputs={},
        seed=1,
        runs_per_species=1,
    )
    assert output.assumptions_surfaced == ["a"]


def test_malformed_json_triggers_retry(bayview_connect, question) -> None:
    bad = "this is not json at all"
    good = mock_json_response(["a"], ["t"], ["m"])
    client = MockModelClient(responses=[bad, good])
    runner = LLMRunner(client=client)
    output = runner.run(
        species=bayview_connect,
        question=question,
        shared_inputs={},
        seed=1,
        runs_per_species=1,
    )
    assert output.assumptions_surfaced == ["a"]
    assert len(client.calls) == 2


def test_missing_required_key_triggers_retry(bayview_connect, question) -> None:
    import json as _json

    bad = _json.dumps({"assumptions_surfaced": ["a"], "tradeoffs_seen": ["t"]})
    good = mock_json_response(["a"], ["t"], ["m"])
    client = MockModelClient(responses=[bad, good])
    runner = LLMRunner(client=client)
    output = runner.run(
        species=bayview_connect,
        question=question,
        shared_inputs={},
        seed=1,
        runs_per_species=1,
    )
    assert output.recommended_moves == ["m"]
    assert len(client.calls) == 2


def test_unparseable_after_retries_raises(bayview_connect, question) -> None:
    client = MockModelClient(responses=["nope nope", "also nope"])
    runner = LLMRunner(client=client, max_retries=1)
    with pytest.raises(ModelClientError, match="LLM run failed"):
        runner.run(
            species=bayview_connect,
            question=question,
            shared_inputs={},
            seed=1,
            runs_per_species=1,
        )


# ---------- artifact_hash reflects content ----------------------------------


def test_artifact_hash_differs_when_content_differs(bayview_connect, question) -> None:
    """Two runs with the same inputs but different LLM-output content
    should produce different artifact hashes — the hash receipts what was
    actually produced, not just the input envelope."""
    client_a = MockModelClient(responses=[mock_json_response(["a1"], ["t"], ["m"])])
    client_b = MockModelClient(responses=[mock_json_response(["a2"], ["t"], ["m"])])
    out_a = LLMRunner(client=client_a).run(
        species=bayview_connect,
        question=question,
        shared_inputs={"k": "v"},
        seed=1,
        runs_per_species=1,
    )
    out_b = LLMRunner(client=client_b).run(
        species=bayview_connect,
        question=question,
        shared_inputs={"k": "v"},
        seed=1,
        runs_per_species=1,
    )
    assert out_a.artifact_hash != out_b.artifact_hash


# ---------- end-to-end: harness + report with LLMRunner ---------------------


def test_end_to_end_with_llm_runner(bayview_connect, tenant_organizing, question) -> None:
    """The whole pipeline: ComparativeRun → run_comparative(runner=LLMRunner)
    → render_report → render_markdown — passes forbidden-shape guards on
    real Kernel inputs with LLM-mocked content."""

    def per_species_handler(*, system: str, user: str, **_: Any) -> str:
        # Match on the unique "IN-CHARACTER as the model-species \"...\"" line
        # — substring checks fail because species can cite each other by name
        if 'IN-CHARACTER as the model-species "bayview-connect-v0"' in system:
            return mock_json_response(
                assumptions=[
                    "I assume foot-traffic is the corridor's leading indicator.",
                    "I assume civic partners broker most cross-role asks.",
                ],
                tradeoffs=[
                    "Anchor retention may trade against affordability for new tenants.",
                ],
                moves=[
                    "I would recommend a corridor-wide quarterly co-host ceremony.",
                ],
                run_signature="emphasis: neighborhood-activation",
            )
        return mock_json_response(
            assumptions=[
                "I assume landlord-tenant asymmetry is the load-bearing force.",
                "I assume isolation is what breaks collective bargaining.",
            ],
            tradeoffs=[
                "Building organized power may trade against short-term comity.",
            ],
            moves=[
                "I would recommend mapping the corridor's tenant-association density.",
            ],
            run_signature="emphasis: power-analysis",
        )

    client = MockModelClient(handler=per_species_handler)
    runner = LLMRunner(client=client)

    comparative_run = ComparativeRun(
        question=question,
        species=[bayview_connect, tenant_organizing],
        shared_inputs={"corridor": "3rd-street-bayview-sf"},
        parameters=RunParameters(runs_per_species=2, seed=42),
    )
    result = run_comparative(comparative_run, runner=runner)

    # Exactly one output per species
    assert {o.species_id for o in result.species_outputs} == {
        "bayview-connect-v0",
        "tenant-organizing-v0",
    }
    # The two species saw different system prompts (in-character isolation)
    systems = [c.system for c in client.calls]
    assert any("bayview-connect-v0" in s for s in systems)
    assert any("tenant-organizing-v0" in s for s in systems)

    # Report renders end-to-end and stays guard-clean
    report = render_report(comparative_run, result)
    md = render_markdown(report)
    assert "foot-traffic" in md
    assert "landlord-tenant asymmetry" in md
