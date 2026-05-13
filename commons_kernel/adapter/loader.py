"""Commons Kernel — YAML loader for .species.yaml files.

Reads a YAML file laid out per SPEC §3.1 and returns a Species dataclass.
The loader does not validate the species — call Species.validate() on the
result. Unknown top-level keys under `species:` raise a SpeciesLoadError so
typos surface loudly instead of silently dropping fields.

License: AGPL-3.0
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import yaml

from commons_kernel.adapter.corpus import (
    CorpusLoadError,
    DEFAULT_MAX_CORPUS_CHARS,
    load_corpus,
)
from commons_kernel.adapter.schema import (
    Constraint,
    DmrvHooks,
    Objective,
    Role,
    Script,
    Species,
)


class SpeciesLoadError(ValueError):
    """Raised when a .species.yaml file is structurally malformed."""


_REQUIRED_KEYS = {
    "species_id",
    "version",
    "author",
    "authorship_signature",
    "license",
    "context",
    "roles",
    "scripts",
    "objectives",
    "constraints",
}

_OPTIONAL_KEYS = {"lineage", "dmrv_hooks", "corpus_dir"}

_ALLOWED_KEYS = _REQUIRED_KEYS | _OPTIONAL_KEYS


def load_species(
    path: Union[str, Path],
    *,
    load_corpus_files: bool = True,
    max_corpus_chars: int = DEFAULT_MAX_CORPUS_CHARS,
) -> Species:
    """Load a .species.yaml file and return a Species dataclass.

    If the species declares `corpus_dir:` and `load_corpus_files=True`
    (default), the loader resolves the corpus path relative to the YAML
    file and reads its contents into `species.corpus`. Pass
    `load_corpus_files=False` to skip corpus loading (faster startup
    for tests or non-LLM workflows).

    Raises:
        FileNotFoundError: if the path does not exist.
        SpeciesLoadError: if the YAML is malformed, missing the top-level
            `species:` key, missing required fields, or contains unknown keys.
        CorpusLoadError: if corpus_dir is declared but cannot be loaded.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")

    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SpeciesLoadError(f"{path}: malformed YAML — {exc}") from exc

    if not isinstance(raw, dict) or "species" not in raw:
        raise SpeciesLoadError(
            f"{path}: top-level `species:` key is required (SPEC §3.1)"
        )

    body = raw["species"]
    if not isinstance(body, dict):
        raise SpeciesLoadError(f"{path}: `species:` must be a mapping")

    unknown = set(body.keys()) - _ALLOWED_KEYS
    if unknown:
        raise SpeciesLoadError(
            f"{path}: unknown species keys: {sorted(unknown)}"
        )

    missing = _REQUIRED_KEYS - set(body.keys())
    if missing:
        raise SpeciesLoadError(
            f"{path}: missing required species keys: {sorted(missing)}"
        )

    species = Species(
        species_id=body["species_id"],
        version=body["version"],
        author=body["author"],
        authorship_signature=body["authorship_signature"],
        license=body["license"],
        context=body["context"] or {},
        roles=[Role(**r) for r in body["roles"] or []],
        scripts=[_script_from_dict(s) for s in body["scripts"] or []],
        objectives=[Objective(**o) for o in body["objectives"] or []],
        constraints=[Constraint(**c) for c in body["constraints"] or []],
        dmrv_hooks=_dmrv_from_dict(body.get("dmrv_hooks")),
        lineage=body.get("lineage"),
        corpus_dir=body.get("corpus_dir"),
    )

    if species.corpus_dir and load_corpus_files:
        corpus_path = _resolve_corpus_dir(path, species.corpus_dir)
        species.corpus = load_corpus(
            corpus_path,
            species_id=species.species_id,
            max_chars=max_corpus_chars,
        )

    return species


def _resolve_corpus_dir(species_yaml_path: Path, corpus_dir: str) -> Path:
    """Resolve corpus_dir relative to the species YAML file's directory,
    unless it's an absolute path."""
    p = Path(corpus_dir)
    if p.is_absolute():
        return p
    return (species_yaml_path.parent / p).resolve()


def _script_from_dict(d: Dict[str, Any]) -> Script:
    return Script(
        trigger=d["trigger"],
        actors=list(d.get("actors") or []),
        arc=d["arc"],
        consequence=d["consequence"],
    )


def _dmrv_from_dict(d: Union[Dict[str, Any], None]) -> DmrvHooks:
    if not d:
        return DmrvHooks()
    return DmrvHooks(
        inputs=list(d.get("inputs") or []),
        outputs=list(d.get("outputs") or []),
    )
