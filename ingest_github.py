from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from layer10_memory.source_manager import SourceManager


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest GitHub issues (and comments) into normalized SourceMetadata JSON."
    )
    parser.add_argument(
        "--repo",
        required=True,
        help="GitHub repository in the form owner/repo",
    )
    parser.add_argument(
        "--state",
        default="all",
        choices=["open", "closed", "all"],
        help="Issue state to fetch (default: all)",
    )
    parser.add_argument(
        "--per-page",
        type=int,
        default=50,
        help="Page size for GitHub API (default: 50)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=2,
        help="Maximum number of pages to fetch (default: 2)",
    )
    parser.add_argument(
        "--no-comments",
        action="store_true",
        help="If set, do not fetch issue comments",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/github_sources.json"),
        help="Path to write normalized sources JSON (default: data/github_sources.json)",
    )

    args = parser.parse_args()

    manager = SourceManager()
    sources = manager.ingest_github_issues(
        repo=args.repo,
        state=args.state,
        per_page=args.per_page,
        max_pages=args.max_pages,
        include_comments=not args.no_comments,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Serialize using standard json; Pydantic models provide .model_dump()
    payload: list[dict[str, Any]] = [s.model_dump(mode="json") for s in sources]
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Wrote {len(sources)} sources to {args.output}")


if __name__ == "__main__":
    main()

