"""Tests for the YAML loader for .species.yaml files (SPEC §3.1).

The loader is structural — it parses YAML into a Species dataclass and
raises on malformed shape (missing required keys, unknown keys, bad YAML).
Semantic checks (unsigned / forbidden objectives / empty constraints) live
in Species.validate() and are exercised in test_adapter_schema.py.
"""

from pathlib import Path

import pytest

from commons_kernel.adapter import (
    Species,
    SpeciesLoadError,
    load_species,
)


VALID_SPECIES_YAML = """\
species:
  species_id: bayview-connect-v0
  version: 0.1.0
  author: Div / Bayview 3rd
  authorship_signature: gpg:0xDEADBEEF
  license: AGPL-3.0
  context:
    domain: urban-neighborhood / housing + small-business
    scale: 3rd-street-bayview-sf / 5-year-horizon
    parameters: {}
  roles:
    - name: small-business-owner
      archetype: anchor
      agency: sets-prices, hires-locally
      incentives: foot-traffic, rent-stability
  scripts:
    - trigger: rent-spike
      actors: [small-business-owner]
      arc: displacement-risk-rises
      consequence: vacancy-or-relocation
  objectives:
    - label: resident participation
      metric: weekly-attendance
  constraints:
    - label: no-displacement
      rationale: any pattern that displaces current residents is disqualified
  dmrv_hooks:
    inputs: []
    outputs: []
"""


def _write(tmp_path: Path, text: str, name: str = "s.species.yaml") -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_round_trip_valid_species(tmp_path: Path) -> None:
    path = _write(tmp_path, VALID_SPECIES_YAML)
    species = load_species(path)

    assert isinstance(species, Species)
    assert species.species_id == "bayview-connect-v0"
    assert species.version == "0.1.0"
    assert species.author == "Div / Bayview 3rd"
    assert species.license == "AGPL-3.0"
    assert species.context["domain"].startswith("urban-neighborhood")
    assert len(species.roles) == 1
    assert species.roles[0].name == "small-business-owner"
    assert len(species.scripts) == 1
    assert species.scripts[0].actors == ["small-business-owner"]
    assert species.objectives[0].label == "resident participation"
    assert species.constraints[0].label == "no-displacement"
    assert species.dmrv_hooks.inputs == []
    assert species.lineage is None

    assert species.validate() == []


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_species(tmp_path / "nope.species.yaml")


def test_malformed_yaml_raises_load_error(tmp_path: Path) -> None:
    path = _write(tmp_path, "species: : : bad\n  - {oops")
    with pytest.raises(SpeciesLoadError, match="malformed YAML"):
        load_species(path)


def test_missing_top_level_species_key_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "not_species:\n  species_id: x\n")
    with pytest.raises(SpeciesLoadError, match="top-level `species:` key"):
        load_species(path)


def test_missing_required_field_raises(tmp_path: Path) -> None:
    body = VALID_SPECIES_YAML.replace("  authorship_signature: gpg:0xDEADBEEF\n", "")
    path = _write(tmp_path, body)
    with pytest.raises(SpeciesLoadError, match="missing required species keys"):
        load_species(path)


def test_unknown_field_raises(tmp_path: Path) -> None:
    body = VALID_SPECIES_YAML + "  prediction_horizon: 5y\n"
    path = _write(tmp_path, body)
    with pytest.raises(SpeciesLoadError, match="unknown species keys"):
        load_species(path)


def test_unsigned_species_loads_but_fails_validate(tmp_path: Path) -> None:
    body = VALID_SPECIES_YAML.replace(
        "authorship_signature: gpg:0xDEADBEEF",
        'authorship_signature: ""',
    )
    path = _write(tmp_path, body)
    species = load_species(path)
    errors = species.validate()
    assert any("unsigned species" in e for e in errors)


def test_forbidden_objective_loads_but_fails_validate(tmp_path: Path) -> None:
    body = VALID_SPECIES_YAML.replace(
        "label: resident participation",
        "label: prediction accuracy",
    )
    path = _write(tmp_path, body)
    species = load_species(path)
    errors = species.validate()
    assert any("forbidden objective" in e for e in errors)


def test_lineage_field_loads_when_present(tmp_path: Path) -> None:
    body = VALID_SPECIES_YAML + "  lineage: bayview-connect-v0.0.1\n"
    path = _write(tmp_path, body)
    species = load_species(path)
    assert species.lineage == "bayview-connect-v0.0.1"
