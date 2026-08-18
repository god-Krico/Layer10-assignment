from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Literal, Optional, Tuple, Union

import networkx as nx

from .ontology import Claim, Entity, SourceMetadata


NodePayload = Union[Entity, Claim, SourceMetadata]
NodeKind = Literal["entity", "claim", "source"]


@dataclass
class GraphNode:
    """
    Thin wrapper for a node in the memory graph.

    The underlying graph is a NetworkX MultiDiGraph; nodes are identified by a
    string id and have a 'kind' plus a typed payload attached.
    """

    id: str
    kind: NodeKind
    payload: NodePayload


class MemoryGraph:
    """
    NetworkX-backed graph for entities, claims, and sources.

    Edges are typed via the 'edge_type' attribute, e.g.:
    - 'supports' (source -> claim)
    - 'about' (claim -> entity)
    - 'relates' (entity -> entity)
    """

    def __init__(self) -> None:
        self._g: nx.MultiDiGraph = nx.MultiDiGraph()

    # --- Node management -------------------------------------------------

    def upsert_node(self, node: GraphNode) -> None:
        """Insert or update a node in the underlying graph."""
        self._g.add_node(
            node.id,
            kind=node.kind,
            payload=node.payload,
        )

    def get_node(self, node_id: str) -> Optional[GraphNode]:
        if node_id not in self._g:
            return None
        data = self._g.nodes[node_id]
        return GraphNode(id=node_id, kind=data["kind"], payload=data["payload"])

    def iter_nodes(self, kind: Optional[NodeKind] = None) -> Iterable[GraphNode]:
        for node_id, data in self._g.nodes(data=True):
            if kind is not None and data.get("kind") != kind:
                continue
            yield GraphNode(id=node_id, kind=data["kind"], payload=data["payload"])

    # --- Edge management -------------------------------------------------

    def add_edge(
        self,
        src_id: str,
        dst_id: str,
        edge_type: str,
        **attrs: Any,
    ) -> None:
        """
        Add a typed edge between two existing nodes.

        Common edge types:
        - 'supports': source -> claim
        - 'about': claim -> entity
        - 'relates': entity -> entity
        """
        if src_id not in self._g or dst_id not in self._g:
            raise KeyError("Both src_id and dst_id must exist in the graph")
        self._g.add_edge(src_id, dst_id, edge_type=edge_type, **attrs)

    def iter_edges(
        self,
        edge_type: Optional[str] = None,
    ) -> Iterable[Tuple[str, str, Dict[str, Any]]]:
        for u, v, data in self._g.edges(data=True):
            if edge_type is not None and data.get("edge_type") != edge_type:
                continue
            yield u, v, data

    # --- Export helpers --------------------------------------------------

    def to_networkx(self) -> nx.MultiDiGraph:
        """Expose the underlying graph for advanced analytics / visualization."""
        return self._g

    @classmethod
    def from_networkx(cls, g: nx.MultiDiGraph) -> "MemoryGraph":
        """Recreate a MemoryGraph from an existing NetworkX MultiDiGraph."""
        inst = cls()
        inst._g = g
        return inst

    def summary(self) -> Dict[str, Any]:
        """Lightweight summary useful for debugging and tests."""
        counts: Dict[str, int] = {"entity": 0, "claim": 0, "source": 0}
        for _, data in self._g.nodes(data=True):
            kind = data.get("kind")
            if kind in counts:
                counts[kind] += 1
        return {
            "num_nodes": self._g.number_of_nodes(),
            "num_edges": self._g.number_of_edges(),
            "by_kind": counts,
        }

