"""Commons Kernel — Model-Species Adapter (SPEC §3.1)."""

from commons_kernel.adapter.corpus import (
    DEFAULT_MAX_CORPUS_CHARS,
    Corpus,
    CorpusDocument,
    CorpusLoadError,
    load_corpus,
    render_corpus_block,
)
from commons_kernel.adapter.loader import SpeciesLoadError, load_species
from commons_kernel.adapter.schema import (
    Constraint,
    DmrvHooks,
    Objective,
    Role,
    Script,
    Species,
)

__all__ = [
    "Constraint",
    "Corpus",
    "CorpusDocument",
    "CorpusLoadError",
    "DEFAULT_MAX_CORPUS_CHARS",
    "DmrvHooks",
    "Objective",
    "Role",
    "Script",
    "Species",
    "SpeciesLoadError",
    "load_corpus",
    "load_species",
    "render_corpus_block",
]
