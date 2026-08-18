from __future__ import annotations

import argparse
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

from ai_memory.graph import MemoryGraph
from ai_memory.redaction import redact_source


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Tombstone a source (e.g. a deleted/redacted GitHub issue or comment) "
            "and cascade the removal to any claims that depended solely on it. "
            "Writes a new graph file plus a redaction log with enough detail to "
            "audit or reverse the change."
        )
    )
    parser.add_argument("--graph", type=Path, default=Path("data/memory_graph.gpickle"))
    parser.add_argument(
        "--source-id",
        required=True,
        help="Internal source id to redact (see memory_graph_summary.json / retrieval output)",
    )
    parser.add_argument(
        "--graph-output",
        type=Path,
        default=Path("data/memory_graph_redacted.gpickle"),
        help="Where to write the graph after redaction (original file is left untouched)",
    )
    parser.add_argument(
        "--log-output",
        type=Path,
        default=Path("data/redaction_log.json"),
        help="Where to write the audit/undo log for this redaction",
    )

    args = parser.parse_args()

    with args.graph.open("rb") as f:
        nx_g = pickle.load(f)
    mg = MemoryGraph.from_networkx(nx_g)

    result = redact_source(mg, args.source_id, now=datetime.now(timezone.utc))

    args.graph_output.parent.mkdir(parents=True, exist_ok=True)
    with args.graph_output.open("wb") as f:
        pickle.dump(mg.to_networkx(), f)

    args.log_output.parent.mkdir(parents=True, exist_ok=True)
    args.log_output.write_text(json.dumps(result.to_json(), indent=2), encoding="utf-8")

    print(f"Redacted source {args.source_id}.")
    print(f"  Dropped {len(result.dropped_claim_ids)} claim(s) that had no other evidence.")
    print(f"  Trimmed {len(result.trimmed_claim_ids)} claim(s) that still have other groundings.")
    print(f"  New graph written to {args.graph_output} (original graph left untouched).")
    print(f"  Undo log written to {args.log_output}.")


if __name__ == "__main__":
    main()
