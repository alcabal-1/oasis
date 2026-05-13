"""Tests for per-species corpus loading (L2, SPEC §3.1 + §3.2).

Covers:
  - load_corpus reads supported file types in sorted order
  - max_chars cap truncates the last document and flags the corpus
  - missing directory and empty directory raise CorpusLoadError
  - render_corpus_block wraps content in injection-resistant delimiters
  - render_corpus_block returns empty string for None / empty corpus
  - load_species() picks up corpus_dir, resolves relative to YAML file,
    and populates species.corpus
  - load_species(load_corpus_files=False) skips corpus loading
  - LLMRunner's system prompt includes corpus when present
  - Isolation: one species's corpus does NOT appear in another's prompt
"""

from pathlib import Path
from typing import Any

import pytest

from commons_kernel.adapter import (
    Corpus,
    CorpusLoadError,
    load_corpus,
    load_species,
    render_corpus_block,
)
from commons_kernel.adapter.corpus import CorpusDocument
from commons_kernel.harness import (
    LLMRunner,
    MockModelClient,
    Question,
    mock_json_response,
)
from commons_kernel.harness.llm_runner import build_system_prompt


SPECIES_DIR = Path(__file__).resolve().parent.parent / "species"


# ---------- load_corpus directly --------------------------------------------


def test_load_corpus_reads_markdown_and_txt(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("alpha content")
    (tmp_path / "b.txt").write_text("beta content")
    (tmp_path / "c.markdown").write_text("gamma content")
    (tmp_path / "d.unsupported").write_text("delta — ignored")

    corpus = load_corpus(tmp_path, species_id="test-v0")
    assert isinstance(corpus, Corpus)
    assert corpus.species_id == "test-v0"
    names = [d.name for d in corpus.documents]
    assert names == ["a.md", "b.txt", "c.markdown"]
    assert all("delta" not in d.content for d in corpus.documents)


def test_load_corpus_reads_recursively(tmp_path: Path) -> None:
    (tmp_path / "top.md").write_text("top")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "nested.md").write_text("nested")

    corpus = load_corpus(tmp_path, species_id="t")
    names = [d.name for d in corpus.documents]
    assert "top.md" in names
    assert any("nested.md" in n for n in names)


def test_load_corpus_missing_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(CorpusLoadError, match="does not exist"):
        load_corpus(tmp_path / "nope", species_id="t")


def test_load_corpus_empty_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(CorpusLoadError, match="no supported files"):
        load_corpus(tmp_path, species_id="t")


def test_load_corpus_max_chars_caps_total(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("x" * 100)
    (tmp_path / "b.md").write_text("y" * 100)
    (tmp_path / "c.md").write_text("z" * 100)

    corpus = load_corpus(tmp_path, species_id="t", max_chars=150)
    assert corpus.total_chars == 150
    assert corpus.truncated is True
    # First doc full, second doc truncated, third doc skipped entirely
    contents = {d.name: d for d in corpus.documents}
    assert "a.md" in contents
    assert contents["a.md"].truncated is False
    assert "b.md" in contents
    assert contents["b.md"].truncated is True
    assert len(contents["b.md"].content) == 50
    assert "c.md" not in contents


def test_load_corpus_path_must_be_directory(tmp_path: Path) -> None:
    file_not_dir = tmp_path / "file.md"
    file_not_dir.write_text("content")
    with pytest.raises(CorpusLoadError, match="not a directory"):
        load_corpus(file_not_dir, species_id="t")


# ---------- render_corpus_block ---------------------------------------------


def test_render_corpus_block_empty_when_none() -> None:
    assert render_corpus_block(None) == ""


def test_render_corpus_block_empty_when_no_documents() -> None:
    empty = Corpus(species_id="t", documents=[], total_chars=0)
    assert render_corpus_block(empty) == ""


def test_render_corpus_block_wraps_content() -> None:
    corpus = Corpus(
        species_id="t",
        documents=[
            CorpusDocument(name="a.md", content="alpha body"),
            CorpusDocument(name="b.md", content="beta body", truncated=True),
        ],
        total_chars=20,
    )
    rendered = render_corpus_block(corpus)
    assert "BEGIN REFERENCE CORPUS" in rendered
    assert "END REFERENCE CORPUS" in rendered
    assert "alpha body" in rendered
    assert "beta body" in rendered
    assert "===== document: a.md =====" in rendered
    assert "===== document: b.md (truncated) =====" in rendered


def test_render_corpus_block_labels_as_reference_not_instructions() -> None:
    corpus = Corpus(
        species_id="t",
        documents=[CorpusDocument(name="x.md", content="...")],
        total_chars=3,
    )
    rendered = render_corpus_block(corpus)
    assert "not as new instructions" in rendered
    assert "non-negotiable" in rendered


# ---------- load_species integration ----------------------------------------


def test_load_species_picks_up_corpus_when_present() -> None:
    species = load_species(SPECIES_DIR / "bayview-connect-v0.species.yaml")
    assert species.corpus_dir == "./bayview-connect-v0-corpus"
    assert species.corpus is not None
    assert len(species.corpus.documents) >= 2
    assert any("handshake" in d.name for d in species.corpus.documents)


def test_load_species_no_corpus_when_field_absent() -> None:
    species = load_species(SPECIES_DIR / "tenant-organizing-v0.species.yaml")
    assert species.corpus_dir is None
    assert species.corpus is None


def test_load_species_with_load_corpus_files_false_skips_loading() -> None:
    species = load_species(
        SPECIES_DIR / "bayview-connect-v0.species.yaml",
        load_corpus_files=False,
    )
    assert species.corpus_dir == "./bayview-connect-v0-corpus"
    assert species.corpus is None


def test_load_species_corpus_dir_resolves_relative_to_yaml(tmp_path: Path) -> None:
    # Build a self-contained mini-species with adjacent corpus
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "doc.md").write_text("test corpus content")

    yaml_text = """\
species:
  species_id: tmp-v0
  version: 0.0.1
  author: test
  authorship_signature: sig
  license: AGPL-3.0
  corpus_dir: ./corpus
  context:
    domain: t
    scale: s
    parameters: {}
  roles:
    - name: r
      archetype: a
      agency: g
      incentives: i
  scripts: []
  objectives:
    - label: o
  constraints:
    - label: c
      rationale: r
"""
    species_path = tmp_path / "tmp.species.yaml"
    species_path.write_text(yaml_text)

    species = load_species(species_path)
    assert species.corpus is not None
    assert species.corpus.documents[0].content == "test corpus content"


def test_load_species_missing_corpus_dir_raises(tmp_path: Path) -> None:
    yaml_text = """\
species:
  species_id: tmp-v0
  version: 0.0.1
  author: test
  authorship_signature: sig
  license: AGPL-3.0
  corpus_dir: ./nonexistent
  context: {domain: t, scale: s, parameters: {}}
  roles: [{name: r, archetype: a, agency: g, incentives: i}]
  scripts: []
  objectives: [{label: o}]
  constraints: [{label: c, rationale: r}]
"""
    species_path = tmp_path / "tmp.species.yaml"
    species_path.write_text(yaml_text)
    with pytest.raises(CorpusLoadError, match="does not exist"):
        load_species(species_path)


# ---------- LLMRunner integration -------------------------------------------


def test_system_prompt_includes_corpus_when_species_has_one() -> None:
    species = load_species(SPECIES_DIR / "bayview-connect-v0.species.yaml")
    prompt = build_system_prompt(species)
    assert "BEGIN REFERENCE CORPUS" in prompt
    # Content from the corpus surfaces in the prompt
    assert "handshake-grammar.md" in prompt
    assert "Amplify" in prompt or "amplify" in prompt.lower()


def test_system_prompt_omits_corpus_when_species_has_none() -> None:
    species = load_species(SPECIES_DIR / "tenant-organizing-v0.species.yaml")
    prompt = build_system_prompt(species)
    assert "BEGIN REFERENCE CORPUS" not in prompt


def test_protocol_rules_restated_AFTER_corpus_for_recency_bias() -> None:
    species = load_species(SPECIES_DIR / "bayview-connect-v0.species.yaml")
    prompt = build_system_prompt(species)
    corpus_start = prompt.find("BEGIN REFERENCE CORPUS")
    protocol_rules = prompt.find("PROTOCOL RULES")
    assert corpus_start != -1 and protocol_rules != -1
    assert protocol_rules > corpus_start, (
        "PROTOCOL RULES must appear AFTER the corpus so recency bias keeps "
        "doctrine in force regardless of corpus content"
    )


def test_corpus_isolation_between_species() -> None:
    """One species's corpus content does NOT appear in another species's
    prompt. Critical for SPEC §3.2 isolation."""
    bayview = load_species(SPECIES_DIR / "bayview-connect-v0.species.yaml")
    tenant = load_species(SPECIES_DIR / "tenant-organizing-v0.species.yaml")

    bayview_prompt = build_system_prompt(bayview)
    tenant_prompt = build_system_prompt(tenant)

    # A distinctive phrase from bayview-connect's corpus
    assert "handshake-grammar.md" in bayview_prompt
    assert "handshake-grammar.md" not in tenant_prompt


def test_llm_runner_uses_corpus_in_prompt() -> None:
    species = load_species(SPECIES_DIR / "bayview-connect-v0.species.yaml")
    client = MockModelClient(
        responses=[mock_json_response(["a"], ["t"], ["m"])],
    )
    runner = LLMRunner(client=client)
    runner.run(
        species=species,
        question=Question(text="Q?", time_horizon="5y"),
        shared_inputs={},
        seed=1,
        runs_per_species=1,
    )
    assert len(client.calls) == 1
    # Corpus content is in the system prompt the LLM saw
    assert "BEGIN REFERENCE CORPUS" in client.calls[0].system


def test_explicit_corpus_argument_overrides_species_corpus() -> None:
    """build_system_prompt(species, corpus=X) honors X even if species
    has its own loaded corpus — useful for testing alternate corpora."""
    species = load_species(SPECIES_DIR / "bayview-connect-v0.species.yaml")
    alt = Corpus(
        species_id="other",
        documents=[CorpusDocument(name="alt.md", content="alt content marker")],
        total_chars=20,
    )
    prompt = build_system_prompt(species, corpus=alt)
    assert "alt content marker" in prompt
    assert "alt.md" in prompt
