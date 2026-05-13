"""Tests for the shared evidence-base layer (L3, SPEC §3.2).

Covers:
  - EvidencePacket schema loading from YAML (well-formed + invalid)
  - source_type allowlist enforcement
  - duplicate item-id rejection
  - load_evidence_packet_by_id resolves a directory by question_id
  - render_evidence_block formats every item with citation + provenance
  - ComparativeRun validates packet.question_text matches Question.text
  - run_comparative passes evidence_packet through to runner
  - LLMRunner injects evidence into the user prompt (shared, not per-species)
  - The shipped Bayview packet loads, validates, and matches the locked
    question text
"""

from pathlib import Path

import pytest

from commons_kernel.adapter import load_species
from commons_kernel.evidence import (
    EvidenceItem,
    EvidenceLoadError,
    EvidencePacket,
    load_evidence_packet,
    load_evidence_packet_by_id,
    render_evidence_block,
)
from commons_kernel.harness import (
    ComparativeRun,
    HarnessContractError,
    LLMRunner,
    MockModelClient,
    Question,
    RunParameters,
    mock_json_response,
    run_comparative,
)


SPECIES_DIR = Path(__file__).resolve().parent.parent / "species"
EVIDENCE_DIR = Path(__file__).resolve().parent.parent / "evidence"
BAYVIEW_QUESTION = (
    "What patterns most sustain 3rd Street small businesses, resident "
    "participation, and housing stability over the next five years?"
)


# ---------- EvidenceItem -----------------------------------------------------


def test_evidence_item_accepts_valid_source_types() -> None:
    for source in [
        "public_record",
        "academic",
        "news",
        "community",
        "operator_note",
    ]:
        item = EvidenceItem(
            id="x",
            claim="c",
            citation="cite",
            source_type=source,
            date="2026-05-12",
            provenance_note="p",
        )
        assert item.source_type == source


def test_evidence_item_rejects_invalid_source_type() -> None:
    with pytest.raises(EvidenceLoadError, match="source_type must be"):
        EvidenceItem(
            id="x",
            claim="c",
            citation="cite",
            source_type="forecast",
            date="2026-05-12",
            provenance_note="p",
        )


# ---------- load_evidence_packet --------------------------------------------


VALID_PACKET = """\
evidence:
  question_id: q-1
  question_text: "Does X sustain Y?"
  time_horizon: "5 years"
  last_updated: "2026-05-12"
  curator: "test curator"
  items:
    - id: item-1
      claim: "Some fact"
      citation: "Source URL"
      source_type: public_record
      date: "2026-05-10"
      provenance_note: "How we got it"
    - id: item-2
      claim: "Another fact"
      citation: "Other source"
      source_type: community
      date: "2026-05-11"
      provenance_note: "Community partner"
      value: "120 households"
"""


def _write(tmp_path: Path, text: str, name: str = "p.evidence.yaml") -> Path:
    p = tmp_path / name
    p.write_text(text)
    return p


def test_load_valid_packet(tmp_path: Path) -> None:
    packet = load_evidence_packet(_write(tmp_path, VALID_PACKET))
    assert isinstance(packet, EvidencePacket)
    assert packet.question_id == "q-1"
    assert packet.time_horizon == "5 years"
    assert len(packet.items) == 2
    assert packet.items[0].id == "item-1"
    assert packet.items[1].value == "120 households"


def test_load_packet_missing_required_keys(tmp_path: Path) -> None:
    bad = VALID_PACKET.replace('  curator: "test curator"\n', "")
    with pytest.raises(EvidenceLoadError, match="missing required"):
        load_evidence_packet(_write(tmp_path, bad))


def test_load_packet_duplicate_item_ids(tmp_path: Path) -> None:
    dupe = VALID_PACKET.replace("id: item-2", "id: item-1")
    with pytest.raises(EvidenceLoadError, match="duplicate item id"):
        load_evidence_packet(_write(tmp_path, dupe))


def test_load_packet_unknown_item_keys(tmp_path: Path) -> None:
    extra = VALID_PACKET.replace(
        '      provenance_note: "How we got it"\n',
        '      provenance_note: "How we got it"\n      probability: 0.7\n',
    )
    with pytest.raises(EvidenceLoadError, match="unknown keys"):
        load_evidence_packet(_write(tmp_path, extra))


def test_load_packet_invalid_source_type(tmp_path: Path) -> None:
    bad = VALID_PACKET.replace("source_type: public_record", "source_type: forecast")
    with pytest.raises(EvidenceLoadError, match="source_type must be"):
        load_evidence_packet(_write(tmp_path, bad))


def test_load_packet_missing_top_level_key(tmp_path: Path) -> None:
    bad = "not_evidence:\n  question_id: x\n"
    with pytest.raises(EvidenceLoadError, match="top-level `evidence:`"):
        load_evidence_packet(_write(tmp_path, bad))


# ---------- load_evidence_packet_by_id --------------------------------------


def test_load_by_id_finds_packet(tmp_path: Path) -> None:
    _write(tmp_path, VALID_PACKET, name="q-1.evidence.yaml")
    packet = load_evidence_packet_by_id("q-1", tmp_path)
    assert packet.question_id == "q-1"


def test_load_by_id_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(EvidenceLoadError, match="no evidence packet"):
        load_evidence_packet_by_id("nope", tmp_path)


# ---------- matches_question --------------------------------------------------


def test_packet_matches_question_strict(tmp_path: Path) -> None:
    packet = load_evidence_packet(_write(tmp_path, VALID_PACKET))
    assert packet.matches_question("Does X sustain Y?")
    assert not packet.matches_question("Does X sustain Z?")


def test_packet_matches_question_strips_whitespace(tmp_path: Path) -> None:
    packet = load_evidence_packet(_write(tmp_path, VALID_PACKET))
    assert packet.matches_question("  Does X sustain Y?  ")


# ---------- render_evidence_block --------------------------------------------


def test_render_empty_block_for_none() -> None:
    assert render_evidence_block(None) == ""


def test_render_block_includes_all_items(tmp_path: Path) -> None:
    packet = load_evidence_packet(_write(tmp_path, VALID_PACKET))
    rendered = render_evidence_block(packet)
    assert "Some fact" in rendered
    assert "Another fact" in rendered
    assert "Source URL" in rendered
    assert "Other source" in rendered
    assert "120 households" in rendered
    assert "test curator" in rendered
    assert "do NOT extrapolate" in rendered  # the anti-prediction instruction


# ---------- ComparativeRun integration --------------------------------------


def _two_species_and_packet(tmp_path: Path):
    bayview = load_species(SPECIES_DIR / "bayview-connect-v0.species.yaml")
    tenant = load_species(SPECIES_DIR / "tenant-organizing-v0.species.yaml")
    packet = load_evidence_packet(_write(tmp_path, VALID_PACKET))
    question = Question(text=packet.question_text, time_horizon="5 years")
    return bayview, tenant, packet, question


def test_comparative_run_accepts_matching_packet(tmp_path: Path) -> None:
    bayview, tenant, packet, question = _two_species_and_packet(tmp_path)
    run = ComparativeRun(
        question=question,
        species=[bayview, tenant],
        evidence_packet=packet,
    )
    assert run.evidence_packet is packet


def test_comparative_run_rejects_packet_with_mismatched_question(
    tmp_path: Path,
) -> None:
    bayview, tenant, packet, _ = _two_species_and_packet(tmp_path)
    mismatched_question = Question(
        text="A different question entirely?",
        time_horizon="5 years",
    )
    with pytest.raises(
        HarnessContractError, match="must match Question.text"
    ):
        ComparativeRun(
            question=mismatched_question,
            species=[bayview, tenant],
            evidence_packet=packet,
        )


# ---------- LLMRunner integration -------------------------------------------


def test_llm_runner_renders_evidence_in_user_prompt(tmp_path: Path) -> None:
    bayview, tenant, packet, question = _two_species_and_packet(tmp_path)
    client = MockModelClient(
        responses=[
            mock_json_response(["a"], ["t"], ["m"]),
            mock_json_response(["a"], ["t"], ["m"]),
        ]
    )
    runner = LLMRunner(client=client)
    run = ComparativeRun(
        question=question,
        species=[bayview, tenant],
        evidence_packet=packet,
        parameters=RunParameters(runs_per_species=1, seed=1),
    )
    run_comparative(run, runner=runner)

    assert len(client.calls) == 2  # 2 species × 1 run
    # Every species saw the same evidence packet in its user prompt
    for call in client.calls:
        assert "SHARED EVIDENCE PACKET" in call.user
        assert "Some fact" in call.user
        assert "Another fact" in call.user
    # And the system prompts were per-species (corpus stays isolated)
    assert any(
        'IN-CHARACTER as the model-species "bayview-connect-v0"' in c.system
        for c in client.calls
    )
    assert any(
        'IN-CHARACTER as the model-species "tenant-organizing-v0"' in c.system
        for c in client.calls
    )


def test_run_without_evidence_packet_omits_block(tmp_path: Path) -> None:
    bayview, tenant, _, _ = _two_species_and_packet(tmp_path)
    question = Question(text="Q?", time_horizon="5y")
    client = MockModelClient(responses=[mock_json_response(["a"], ["t"], ["m"])] * 2)
    runner = LLMRunner(client=client)
    run = ComparativeRun(
        question=question,
        species=[bayview, tenant],
        parameters=RunParameters(runs_per_species=1, seed=1),
    )
    run_comparative(run, runner=runner)
    for call in client.calls:
        assert "SHARED EVIDENCE PACKET" not in call.user


# ---------- shipped Bayview packet ------------------------------------------


def test_shipped_bayview_packet_loads_cleanly() -> None:
    packet = load_evidence_packet_by_id(
        "bayview-3rd-street-5yr", EVIDENCE_DIR
    )
    assert packet.question_id == "bayview-3rd-street-5yr"
    assert packet.time_horizon == "5 years"
    assert len(packet.items) >= 3, "packet should have multiple items"


def test_shipped_bayview_packet_matches_locked_question() -> None:
    packet = load_evidence_packet_by_id(
        "bayview-3rd-street-5yr", EVIDENCE_DIR
    )
    assert packet.matches_question(BAYVIEW_QUESTION), (
        "shipped packet's question_text must match the locked Bayview "
        "question verbatim — drift between gathered-for and asked is "
        "what we're explicitly preventing"
    )


def test_shipped_bayview_packet_renders_clean() -> None:
    """Render the shipped packet and confirm it doesn't trip forbidden
    shape guards by accident. Items can legitimately contain percentages
    if cited from public-records — those should not trip the guards
    (which require chance/probability/likelihood keywords)."""
    from commons_kernel.report.forbidden_shapes import check_forbidden_shapes

    packet = load_evidence_packet_by_id(
        "bayview-3rd-street-5yr", EVIDENCE_DIR
    )
    rendered = render_evidence_block(packet)
    violations = check_forbidden_shapes(rendered)
    assert violations == [], (
        f"shipped Bayview packet tripped forbidden-shape guards: {violations}"
    )
