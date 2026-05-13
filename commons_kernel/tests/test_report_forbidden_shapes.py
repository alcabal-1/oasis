"""Tests for the Deliberation Report forbidden-shape guards (SPEC §3.3).

Locks the doctrine enforcer for report output. These tests intentionally
come BEFORE the renderer — output discipline before output rendering. A
renderer cannot pass these tests by accident; it must produce text that
the guards explicitly allow.
"""

import pytest

from commons_kernel.report.forbidden_shapes import (
    ForbiddenShapeError,
    assert_no_forbidden_shapes,
    check_forbidden_shapes,
)


# ---------- aggregate winner / ranking ---------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The winner is bayview-connect-v0.",
        "The overall winner across species was tenant-organizing-v0.",
        "Winner: bayview-connect-v0.",
    ],
)
def test_winner_language_is_flagged(text: str) -> None:
    violations = check_forbidden_shapes(text)
    assert any("aggregate-winner" in v for v in violations), violations


def test_best_species_is_flagged() -> None:
    violations = check_forbidden_shapes(
        "Our analysis identifies the best species for this question."
    )
    assert any("best-species" in v for v in violations), violations


def test_top_species_is_flagged() -> None:
    violations = check_forbidden_shapes("Top species: bayview-connect-v0.")
    assert any("best-species" in v for v in violations)


@pytest.mark.parametrize(
    "text",
    [
        "bayview-connect-v0 ranked first.",
        "tenant-organizing-v0 ranked second on the agreement axis.",
        "score: 87 / 100 for the leading species.",
        "rank: 1 across the lineup.",
    ],
)
def test_ranked_or_scored_language_is_flagged(text: str) -> None:
    violations = check_forbidden_shapes(text)
    assert any(
        ("ranked-first" in v) or ("aggregate-score" in v) for v in violations
    ), violations


@pytest.mark.parametrize(
    "phrase",
    ["aggregate score", "composite score", "overall score"],
)
def test_aggregate_score_phrases_are_flagged(phrase: str) -> None:
    violations = check_forbidden_shapes(f"The {phrase} across species is 0.71.")
    assert any("aggregate-score" in v for v in violations), violations


# ---------- probability claims -----------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "There is a 47% chance of displacement.",
        "73% likelihood of vacancy on the corridor.",
        "Approximately 30.5% probability of policy uptake.",
        "12.5% odds of the coalition forming.",
    ],
)
def test_percent_chance_is_flagged(text: str) -> None:
    violations = check_forbidden_shapes(text)
    assert any("percent-chance" in v for v in violations), violations


@pytest.mark.parametrize(
    "text",
    [
        "The probability of corridor renewal is 0.47.",
        "Likelihood that anchor retention holds = 80%.",
        "Chance of cross-class coalition: 65%.",
    ],
)
def test_probability_of_numeric_is_flagged(text: str) -> None:
    violations = check_forbidden_shapes(text)
    assert any(
        ("probability-of" in v) or ("percent-chance" in v) for v in violations
    ), violations


# ---------- confidence intervals framed as certainty -------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Reported with 95% confidence.",
        "85% confident in the trend.",
        "with 99.5% confidence",
    ],
)
def test_confidence_as_certainty_is_flagged(text: str) -> None:
    violations = check_forbidden_shapes(text)
    assert any("confidence-interval-as-certainty" in v for v in violations), violations


# ---------- forecast certainty -----------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "We are confident that displacement will decrease.",
        "We are confident in the model's recommendations.",
        "Rent stability is guaranteed to hold.",
        "The corridor will definitely revitalize.",
        "Anchor tenants will certainly remain.",
        "Coalition formation definitely will happen.",
    ],
)
def test_forecast_certainty_is_flagged(text: str) -> None:
    violations = check_forbidden_shapes(text)
    assert any("forecast-certainty" in v for v in violations), violations


# ---------- properly framed deliberation text passes -------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Two species agree that no-displacement is a hard floor.",
        "bayview-connect-v0 surfaces an assumption about handshake grammar; "
        "tenant-organizing-v0 surfaces an assumption about landlord-tenant asymmetry.",
        "What tradeoffs are acceptable to this community? Which are not?",
        "Per-species variance: stub runner is deterministic; real runners "
        "must report variance bands.",
        "Points of divergence: the two species hold different theories of "
        "what 'sustaining' means.",
        "Hidden-assumption tension: one species would reject the other's "
        "framing of stakeholder symmetry.",
        "The Deliberation Report does NOT produce a ranked outcome.",
    ],
)
def test_deliberation_framed_text_passes(text: str) -> None:
    violations = check_forbidden_shapes(text)
    assert violations == [], f"deliberation text unexpectedly flagged: {violations}"


# ---------- assert_no_forbidden_shapes ---------------------------------------


def test_assert_raises_on_violation() -> None:
    with pytest.raises(ForbiddenShapeError, match="forbidden shapes"):
        assert_no_forbidden_shapes(
            "There is an 80% chance of corridor revitalization."
        )


def test_assert_passes_on_clean_text() -> None:
    assert_no_forbidden_shapes(
        "Points of agreement and divergence are surfaced for deliberation."
    )


def test_assert_error_lists_all_violations() -> None:
    bad = (
        "The winner is bayview-connect-v0 with 95% confidence and ranked first; "
        "the aggregate score was high."
    )
    try:
        assert_no_forbidden_shapes(bad)
    except ForbiddenShapeError as exc:
        msg = str(exc)
        # Multiple distinct violation categories surface
        assert "aggregate-winner" in msg
        assert "confidence-interval-as-certainty" in msg
        assert "ranked-first" in msg
        assert "aggregate-score" in msg
    else:
        pytest.fail("expected ForbiddenShapeError")
