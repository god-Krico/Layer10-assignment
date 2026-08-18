from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx

from .graph import GraphNode, MemoryGraph
from .ontology import Claim, ContextPack, Entity, SourceMetadata


def _lower_tokens(text: str) -> List[str]:
    return [t for t in text.lower().split() if t]


def _score_text(query_tokens: List[str], text: str) -> int:
    text_l = text.lower()
    score = 0
    for qt in query_tokens:
        if qt in text_l:
            score += 1
    return score


def search_memory(
    graph: MemoryGraph,
    query: str,
    top_k: int = 5,
) -> ContextPack:
    """
    Simple hybrid-ish retrieval over the MemoryGraph.

    We score claims primarily using keyword overlap between the query and:
    - claim predicate
    - textual value
    - evidence excerpts
    - subject/object entity names

    Returns a ContextPack with the top-k scored claims, plus linked entities and
    supporting sources.
    """
    q_tokens = _lower_tokens(query)

    # Index for convenience.
    node_map: Dict[str, GraphNode] = {n.id: n for n in graph.iter_nodes()}

    scored: List[Tuple[int, Claim]] = []

    for node in graph.iter_nodes(kind="claim"):
        claim: Claim = node.payload  # type: ignore[assignment]
        score = 0

        # Predicate + value.
        score += _score_text(q_tokens, claim.predicate or "")
        if isinstance(claim.value, str):
            score += _score_text(q_tokens, claim.value)
        else:
            score += _score_text(q_tokens, str(claim.value))

        # Evidence excerpts.
        for g in claim.groundings:
            score += _score_text(q_tokens, g.text_excerpt)

        # Subject/object entity names.
        if claim.subject_entity_id and claim.subject_entity_id in node_map:
            ent: Entity = node_map[claim.subject_entity_id].payload  # type: ignore[assignment]
            score += _score_text(q_tokens, ent.name)
        if claim.object_entity_id and claim.object_entity_id in node_map:
            ent: Entity = node_map[claim.object_entity_id].payload  # type: ignore[assignment]
            score += _score_text(q_tokens, ent.name)

        if score > 0:
            scored.append((score, claim))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_claims = [c for _, c in scored[:top_k]]

    # Collect linked entities and sources.
    entity_ids: set[str] = set()
    source_ids: set[str] = set()

    for cl in top_claims:
        if cl.subject_entity_id:
            entity_ids.add(cl.subject_entity_id)
        if cl.object_entity_id:
            entity_ids.add(cl.object_entity_id)
        for g in cl.groundings:
            source_ids.add(g.source_id)

    entities: List[Entity] = []
    for eid in entity_ids:
        node = node_map.get(eid)
        if node and isinstance(node.payload, Entity):
            entities.append(node.payload)

    sources: List[SourceMetadata] = []
    for sid in source_ids:
        node = node_map.get(sid)
        if node and isinstance(node.payload, SourceMetadata):
            sources.append(node.payload)

    return ContextPack(query=query, entities=entities, claims=top_claims, supporting_sources=sources)


def cli() -> None:
    # Evidence excerpts come from arbitrary GitHub text (em dashes, curly
    # quotes, emoji); on Windows the console default codepage can't encode
    # them, so make stdout tolerant instead of crashing mid-print.
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(
        description="Query the MemoryGraph and return a grounded ContextPack."
    )
    parser.add_argument(
        "--graph",
        type=Path,
        default=Path("data/memory_graph.gpickle"),
        help="Path to the gpickle file written by build_graph.py",
    )
    parser.add_argument(
        "--query",
        required=True,
        help="Natural language question to ask about the GitHub issues",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Maximum number of claims to return",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="If set, write the ContextPack as JSON to this path",
    )

    args = parser.parse_args()

    with args.graph.open("rb") as f:
        nx_g = pickle.load(f)
    mg = MemoryGraph.from_networkx(nx_g)

    pack = search_memory(mg, args.query, top_k=args.top_k)

    if args.json_output is not None:
        import json

        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(pack.model_dump(mode="json"), indent=2), encoding="utf-8"
        )

    print(f"Query: {pack.query}")
    print(f"Claims: {len(pack.claims)}, Entities: {len(pack.entities)}, Sources: {len(pack.supporting_sources)}")
    print("\nTop claims:")
    for i, cl in enumerate(pack.claims, start=1):
        print(f"{i}. [{cl.kind}] {cl.predicate} -> {cl.value or ''}")
        for g in cl.groundings[:2]:
            print(f"   - evidence from {g.source_id}: {g.text_excerpt[:160].replace('\\n', ' ')}")


if __name__ == "__main__":
    cli()

