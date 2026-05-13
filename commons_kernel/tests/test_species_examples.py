"""Smoke tests for committed example species files in commons_kernel/species/.

Each example must load via load_species() and validate cleanly — drift in
the example surfaces here before the Harness picks it up.
"""

from pathlib import Path

import pytest

from commons_kernel.adapter import load_species

SPECIES_DIR = Path(__file__).resolve().parent.parent / "species"


def _committed_species_files() -> list[Path]:
    return sorted(SPECIES_DIR.glob("*.species.yaml"))


@pytest.mark.parametrize(
    "path",
    _committed_species_files(),
    ids=lambda p: p.name,
)
def test_example_species_loads_and_validates(path: Path) -> None:
    species = load_species(path)
    errors = species.validate()
    assert errors == [], f"{path.name} failed validate(): {errors}"


def test_at_least_one_example_committed() -> None:
    files = _committed_species_files()
    assert files, "commons_kernel/species/ should contain ≥1 .species.yaml file"
