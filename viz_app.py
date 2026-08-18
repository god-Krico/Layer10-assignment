from __future__ import annotations

import pickle
from pathlib import Path
from typing import List

import streamlit as st

from ai_memory.graph import MemoryGraph
from ai_memory.ontology import Claim, Entity, SourceMetadata
from ai_memory.retrieval import search_memory


def _default_graph_path() -> str:
    """
    Prefer a locally-built graph if present; otherwise fall back to the
    checked-in example graph in examples/, so a fresh clone (or a Streamlit
    Community Cloud deploy, where data/ is gitignored and never regenerated)
    still has something to show without manual setup.
    """
    local = Path("data/memory_graph.gpickle")
    if local.exists():
        return str(local)
    return "examples/memory_graph.gpickle"


@st.cache_resource
def load_graph(path: Path) -> MemoryGraph:
    with path.open("rb") as f:
        nx_g = pickle.load(f)
    return MemoryGraph.from_networkx(nx_g)


def build_dot_for_claims(
    mg: MemoryGraph,
    claims: List[Claim],
) -> str:
    """Build a small Graphviz DOT subgraph for the given claims."""
    node_lines: List[str] = ["digraph G {", '  rankdir=LR;']

    # Map ids to labels and types for display.
    entity_nodes = {}
    source_nodes = {}

    for cl in claims:
        # Claim node
        label = f"{cl.kind.value}\\n{cl.predicate}"
        node_lines.append(
            f'  "{cl.id}" [shape=ellipse, style=filled, fillcolor="#ffe0b2", label="{label}"];'
        )

        # Subject/object entities
        if cl.subject_entity_id:
            entity_nodes[cl.subject_entity_id] = True
            node_lines.append(
                f'  "{cl.id}" -> "{cl.subject_entity_id}" [label="subject"];'
            )
        if cl.object_entity_id:
            entity_nodes[cl.object_entity_id] = True
            node_lines.append(
                f'  "{cl.id}" -> "{cl.object_entity_id}" [label="object"];'
            )

        # Evidence sources
        for g in cl.groundings:
            source_nodes[g.source_id] = True
            node_lines.append(
                f'  "{g.source_id}" -> "{cl.id}" [label="supports"];'
            )

    # Add entity/source node definitions with truncated labels.
    for node in mg.iter_nodes():
        if node.id in entity_nodes and isinstance(node.payload, Entity):
            name = node.payload.name.replace('"', '\\"')
            node_lines.append(
                f'  "{node.id}" [shape=box, style=filled, fillcolor="#c5e1a5", label="{name}"];'
            )
        if node.id in source_nodes and isinstance(node.payload, SourceMetadata):
            title = (node.payload.title or str(node.payload.url)).replace('"', '\\"')
            node_lines.append(
                f'  "{node.id}" [shape=note, style=filled, fillcolor="#bbdefb", label="{title}"];'
            )

    node_lines.append("}")
    return "\n".join(node_lines)


def main() -> None:
    st.set_page_config(page_title="AI Memory Layer (GitHub Issues)", layout="wide")
    st.title("GitHub Issues Memory Graph")

    st.sidebar.header("Data")
    graph_path_str = st.sidebar.text_input(
        "Graph file",
        value=_default_graph_path(),
        help="Path to the graph file produced by build_graph.py",
    )
    graph_path = Path(graph_path_str)

    if not graph_path.exists():
        st.error(f"Graph file not found at {graph_path}. Run build_graph.py first.")
        return

    mg = load_graph(graph_path)
    summary = mg.summary()

    st.sidebar.markdown("**Graph summary**")
    st.sidebar.json(summary)

    st.subheader("Query")
    query = st.text_input(
        "Ask a question about the ingested GitHub issues",
        value="NaN gradients varlen_attn",
    )
    top_k = st.slider("Top-k claims", min_value=1, max_value=20, value=5, step=1)

    if query.strip():
        pack = search_memory(mg, query.strip(), top_k=top_k)

        st.markdown(f"**Claims:** {len(pack.claims)}  |  **Entities:** {len(pack.entities)}  |  **Sources:** {len(pack.supporting_sources)}")

        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("### Top Claims")
            rows = []
            for cl in pack.claims:
                subject = next(
                    (e.name for e in pack.entities if e.id == cl.subject_entity_id),
                    "",
                )
                obj = next(
                    (e.name for e in pack.entities if e.id == cl.object_entity_id),
                    "",
                )
                evidence = cl.groundings[0].text_excerpt.replace("\n", " ")[:160] if cl.groundings else ""
                rows.append(
                    {
                        "kind": cl.kind.value,
                        "predicate": cl.predicate,
                        "subject": subject,
                        "object": obj,
                        "value": (cl.value if isinstance(cl.value, str) else str(cl.value)),
                        "evidence": evidence,
                    }
                )
            if rows:
                st.dataframe(rows, use_container_width=True)
            else:
                st.info("No claims matched this query.")

        with col2:
            st.markdown("### Sources")
            for src in pack.supporting_sources:
                st.markdown(f"- [{src.title or src.url}]({src.url})")

        # Graph view for current claims.
        if pack.claims:
            st.subheader("Graph View (claims + entities + sources)")
            dot = build_dot_for_claims(mg, pack.claims)
            st.graphviz_chart(dot)


if __name__ == "__main__":
    main()

