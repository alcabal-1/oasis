"""Commons Kernel — shared evidence-base (L3, SPEC §3.2).

Evidence packets are question-keyed — each community question has its own
packet that every species in a Comparative Run sees. Items have explicit
citation, source_type, date, and provenance_note so the deliberation
material is auditable.

This layer's job is the schema + loader + integration. Populating the
packets with comprehensive ground-truth requires fieldwork (public-records
requests, citation pipeline) and lives outside the code layer.
"""

from commons_kernel.evidence.evidence import (
    EvidenceLoadError,
    EvidenceItem,
    EvidencePacket,
    load_evidence_packet,
    load_evidence_packet_by_id,
    render_evidence_block,
)

__all__ = [
    "EvidenceItem",
    "EvidenceLoadError",
    "EvidencePacket",
    "load_evidence_packet",
    "load_evidence_packet_by_id",
    "render_evidence_block",
]
