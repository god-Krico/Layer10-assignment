from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

import networkx as nx

from ai_memory.dedup import canonicalize_entities, dedup_claims, dedup_sources
from ai_memory.graph import GraphNode, MemoryGraph
from ai_memory.ontology import Claim, Entity, SourceMetadata
from ai_memory.extraction import ExtractionOutput
from ai_memory.quality import apply_quality_gate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a deduplicated MemoryGraph from extracted entities/claims."
    )
    parser.add_argument(
        "--extracted",
        type=Path,
        default=Path("data/extracted.json"),
        help="Path to the JSON written by run_extraction.py",
    )
    parser.add_argument(
        "--graph-output",
        type=Path,
        default=Path("data/memory_graph.gpickle"),
        help="Path to write the NetworkX gpickle graph",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("data/memory_graph_summary.json"),
        help="Path to write a small JSON summary of the graph",
    )
    parser.add_argument(
        "--merge-log-output",
        type=Path,
        default=Path("data/merge_log.json"),
        help="Path to write the dedup/canonicalization merge audit log",
    )
    parser.add_argument(
        "--quality-report-output",
        type=Path,
        default=Path("data/quality_gate_report.json"),
        help="Path to write a report of claims dropped by the quality gate",
    )
    parser.add_argument(
        "--skip-quality-gate",
        action="store_true",
        help="If set, keep all deduplicated claims regardless of confidence",
    )

    args = parser.parse_args()

    records: List[Dict[str, Any]] = json.loads(
        args.extracted.read_text(encoding="utf-8")
    )

    sources: List[SourceMetadata] = []
    all_entities: List[Entity] = []
    all_claims: List[Claim] = []

    for rec in records:
        src = SourceMetadata.model_validate(rec["source"])
        extraction = ExtractionOutput.model_validate(rec["extraction"])
        sources.append(src)
        all_entities.extend(extraction.entities)
        all_claims.extend(extraction.claims)

    merge_log: List[Dict[str, Any]] = []

    # --- Artifact dedup ---------------------------------------------------

    canonical_sources, source_id_map, source_merge_log = dedup_sources(sources)
    merge_log.extend(source_merge_log)

    # Update groundings and entity.source_ids to point at canonical source ids.
    for claim in all_claims:
        for g in claim.groundings:
            g.source_id = source_id_map.get(g.source_id, g.source_id)

    for ent in all_entities:
        ent.source_ids = [
            source_id_map.get(sid, sid) for sid in (ent.source_ids or [])
        ]

    # --- Entity canonicalization -----------------------------------------

    canonical_entities, entity_id_map, entity_merge_log = canonicalize_entities(all_entities)
    merge_log.extend(entity_merge_log)

    # Re-point claims at canonical entity ids.
    for claim in all_claims:
        if claim.subject_entity_id:
            claim.subject_entity_id = entity_id_map.get(
                claim.subject_entity_id, claim.subject_entity_id
            )
        if claim.object_entity_id:
            claim.object_entity_id = entity_id_map.get(
                claim.object_entity_id, claim.object_entity_id
            )

    # --- Claim dedup ------------------------------------------------------

    canonical_claims, claim_merge_log = dedup_claims(all_claims)
    merge_log.extend(claim_merge_log)

    args.merge_log_output.parent.mkdir(parents=True, exist_ok=True)
    args.merge_log_output.write_text(json.dumps(merge_log, indent=2), encoding="utf-8")

    # --- Quality gate -------------------------------------------------
    # Keep noisy/low-confidence extractions from becoming durable memory.
    if args.skip_quality_gate:
        kept_claims, dropped_claims = canonical_claims, []
    else:
        kept_claims, dropped_claims = apply_quality_gate(canonical_claims)

    args.quality_report_output.parent.mkdir(parents=True, exist_ok=True)
    args.quality_report_output.write_text(
        json.dumps(
            {
                "total_claims_before_gate": len(canonical_claims),
                "kept": len(kept_claims),
                "dropped": len(dropped_claims),
                "dropped_claim_ids": [
                    {"id": c.id, "predicate": c.predicate, "confidence": c.confidence}
                    for c in dropped_claims
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    canonical_claims = kept_claims

    # --- Build MemoryGraph -----------------------------------------------

    mg = MemoryGraph()

    # Add source nodes.
    for src in canonical_sources:
        mg.upsert_node(GraphNode(id=src.id, kind="source", payload=src))

    # Add entity nodes.
    for ent in canonical_entities:
        mg.upsert_node(GraphNode(id=ent.id, kind="entity", payload=ent))

    # Add claim nodes.
    for cl in canonical_claims:
        mg.upsert_node(GraphNode(id=cl.id, kind="claim", payload=cl))

    # Edges: sources -> claims (supports), claims -> entities (subject/object).
    for cl in canonical_claims:
        # Evidence edges.
        for g in cl.groundings:
            if mg.get_node(g.source_id) is not None:
                try:
                    mg.add_edge(g.source_id, cl.id, edge_type="supports")
                except KeyError:
                    # In case of any dangling ids, skip safely.
                    continue

        # Subject/object edges.
        if cl.subject_entity_id and mg.get_node(cl.subject_entity_id):
            try:
                mg.add_edge(cl.id, cl.subject_entity_id, edge_type="subject")
            except KeyError:
                pass
        if cl.object_entity_id and mg.get_node(cl.object_entity_id):
            try:
                mg.add_edge(cl.id, cl.object_entity_id, edge_type="object")
            except KeyError:
                pass

    # --- Persist ----------------------------------------------------------

    nx_g = mg.to_networkx()
    args.graph_output.parent.mkdir(parents=True, exist_ok=True)
    with args.graph_output.open("wb") as f:
        pickle.dump(nx_g, f)

    summary = mg.summary()
    args.summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Built MemoryGraph with {summary['num_nodes']} nodes and "
        f"{summary['num_edges']} edges. Saved to {args.graph_output}."
    )
    print(
        f"Quality gate: kept {len(kept_claims)}, dropped {len(dropped_claims)} "
        f"low-confidence claims (see {args.quality_report_output})."
    )
    print(f"Merge audit log ({len(merge_log)} entries) written to {args.merge_log_output}.")


if __name__ == "__main__":
    main()

