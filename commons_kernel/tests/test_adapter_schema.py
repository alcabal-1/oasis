"""Tests for the Model-Species Adapter schema (SPEC §3.1).

Locks the four hard validation rules:
  - unsigned species cannot run
  - objectives may NOT include prediction-style labels (FORBIDDEN_OBJECTIVES)
  - constraints must be declared explicitly (no empty list)
  - context must be declared (no empty dict)
"""

import pytest

from commons_kernel.adapter.schema import (
    Constraint,
    DmrvHooks,
    Objective,
    Role,
    Script,
    Species,
)


def make_valid_species(**overrides) -> Species:
    """Factory: a minimally valid species. Tests mutate one field per case."""
    defaults = dict(
        species_id="bayview-connect-v0",
        version="0.1.0",
        author="Div / Bayview 3rd",
        authorship_signature="gpg:0xDEADBEEF",
        license="AGPL-3.0",
        context={
            "domain": "urban-neighborhood / housing + small-business",
            "scale": "3rd-street-bayview-sf / 5-year-horizon",
            "parameters": {},
        },
        roles=[
            Role(
                name="small-business-owner",
                archetype="anchor",
                agency="sets-prices, hires-locally",
                incentives="foot-traffic, rent-stability",
            ),
        ],
        scripts=[
            Script(
                trigger="rent-spike",
                actors=["small-business-owner"],
                arc="displacement-risk-rises",
                consequence="vacancy-or-relocation",
            ),
        ],
        objectives=[
            Objective(label="resident participation", metric="weekly-attendance"),
        ],
        constraints=[
            Constraint(
                label="no-displacement",
                rationale="any pattern that displaces current residents is disqualified",
            ),
        ],
        dmrv_hooks=DmrvHooks(inputs=[], outputs=[]),
    )
    defaults.update(overrides)
    return Species(**defaults)


def test_valid_species_passes() -> None:
    species = make_valid_species()
    assert species.validate() == []


def test_unsigned_species_fails() -> None:
    species = make_valid_species(authorship_signature="")
    errors = species.validate()
    assert any("unsigned species" in e for e in errors)


def test_forbidden_objective_prediction_accuracy_fails() -> None:
    species = make_valid_species(
        objectives=[Objective(label="prediction accuracy", metric="top-1")],
    )
    errors = species.validate()
    assert any("forbidden objective" in e for e in errors)


@pytest.mark.parametrize(
    "label",
    ["prediction accuracy", "forecast precision", "win rate", "confidence score"],
)
def test_all_forbidden_objectives_rejected(label: str) -> None:
    species = make_valid_species(objectives=[Objective(label=label)])
    errors = species.validate()
    assert any("forbidden objective" in e for e in errors), (
        f"expected '{label}' to be rejected"
    )


def test_forbidden_objective_is_case_insensitive() -> None:
    species = make_valid_species(
        objectives=[Objective(label="Prediction Accuracy")],
    )
    errors = species.validate()
    assert any("forbidden objective" in e for e in errors)


def test_empty_constraints_fails() -> None:
    species = make_valid_species(constraints=[])
    errors = species.validate()
    assert any("constraints must be declared" in e for e in errors)


def test_empty_context_fails() -> None:
    species = make_valid_species(context={})
    errors = species.validate()
    assert any("context" in e for e in errors)


def test_empty_roles_fails() -> None:
    species = make_valid_species(roles=[])
    errors = species.validate()
    assert any("role" in e for e in errors)


def test_multiple_violations_all_reported() -> None:
    species = make_valid_species(
        authorship_signature="",
        constraints=[],
        context={},
        roles=[],
    )
    errors = species.validate()
    assert len(errors) >= 4, f"expected ≥4 errors, got {errors}"
