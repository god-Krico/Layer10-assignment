from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List

from .graph import MemoryGraph
from .ontology import Claim, SourceMetadata


@dataclass
class RedactionResult:
    """
    Everything that changed when a source was redacted, kept in enough detail
    to audit the redaction or undo it later (see `undo_payload`).
    """

    source_id: str
    redacted_at: datetime
    dropped_claim_ids: List[str] = field(default_factory=list)
    trimmed_claim_ids: List[str] = field(default_factory=list)
    undo_payload: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "redacted_at": self.redacted_at.isoformat(),
            "dropped_claim_ids": self.dropped_claim_ids,
            "trimmed_claim_ids": self.trimmed_claim_ids,
            "undo_payload": self.undo_payload,
        }


def redact_source(mg: MemoryGraph, source_id: str, now: datetime) -> RedactionResult:
    """
    Tombstone a source (e.g. GDPR-style deletion / redaction request) and
    cascade the removal to dependent claims.

    Rules:
    - The SourceMetadata node is kept (so ids/edges elsewhere don't dangle)
      but its content (title/body/raw) is scrubbed and `is_redacted` is set.
    - Any claim that had *only* this source as evidence loses its sole
      grounding and is no longer defensible as memory, so it is removed from
      the graph.
    - Any claim with other surviving groundings just has the redacted
      source's groundings stripped out; it stays in the graph.

    Nothing is deleted irreversibly in-process: the original SourceMetadata
    and any dropped Claim objects are captured in `undo_payload` so the
    redaction can be replayed backwards from the returned RedactionResult.
    """
    node = mg.get_node(source_id)
    if node is None or node.kind != "source":
        raise KeyError(f"No source node with id {source_id!r}")

    source: SourceMetadata = node.payload  # type: ignore[assignment]
    original_source_json = source.model_dump(mode="json")

    g = mg.to_networkx()

    affected_claim_ids: List[str] = [
        v for u, v, data in g.out_edges(source_id, data=True) if data.get("edge_type") == "supports"
    ]

    dropped_claim_ids: List[str] = []
    trimmed_claim_ids: List[str] = []
    dropped_claims_json: Dict[str, Any] = {}
    trimmed_groundings_json: Dict[str, Any] = {}

    for claim_id in affected_claim_ids:
        claim_node = mg.get_node(claim_id)
        if claim_node is None:
            continue
        claim: Claim = claim_node.payload  # type: ignore[assignment]

        remaining = [gr for gr in claim.groundings if gr.source_id != source_id]
        removed = [gr for gr in claim.groundings if gr.source_id == source_id]

        if not remaining:
            dropped_claim_ids.append(claim_id)
            dropped_claims_json[claim_id] = claim.model_dump(mode="json")
            if g.has_node(claim_id):
                g.remove_node(claim_id)
        else:
            trimmed_claim_ids.append(claim_id)
            trimmed_groundings_json[claim_id] = [gr.model_dump(mode="json") for gr in removed]
            claim.groundings = remaining
            for u, v, key, data in list(g.in_edges(claim_id, keys=True, data=True)):
                if u == source_id and data.get("edge_type") == "supports":
                    g.remove_edge(u, v, key)

    # Scrub the source content in place but keep the node so ids stay stable.
    source.title = None
    source.body = None
    source.raw = {}
    source.is_redacted = True
    source.redacted_at = now

    return RedactionResult(
        source_id=source_id,
        redacted_at=now,
        dropped_claim_ids=dropped_claim_ids,
        trimmed_claim_ids=trimmed_claim_ids,
        undo_payload={
            "original_source": original_source_json,
            "dropped_claims": dropped_claims_json,
            "trimmed_groundings": trimmed_groundings_json,
        },
    )
