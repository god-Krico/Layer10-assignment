from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, List

from layer10_memory.extraction import (
    ExtractionOutput,
    extract_from_source,
    extract_from_source_rule_based,
)
from layer10_memory.llm_client import OllamaLLMClient, get_default_llm
from layer10_memory.ontology import SourceMetadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run structured extraction over normalized GitHub sources."
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=Path("data/github_sources.json"),
        help="Path to the normalized SourceMetadata JSON produced by ingest_github.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/extracted.json"),
        help="Path to write extraction outputs (default: data/extracted.json)",
    )
    parser.add_argument(
        "--max-sources",
        type=int,
        default=10,
        help="Maximum number of sources to process (for quick experiments)",
    )
    parser.add_argument(
        "--mode",
        choices=["rule_based", "ollama", "llm"],
        default="rule_based",
        help=(
            "rule_based: no API key, heuristic extraction (default). "
            "ollama: local Ollama (no key). llm: OpenAI/Anthropic (needs API key)."
        ),
    )

    args = parser.parse_args()

    sources_data: List[dict[str, Any]] = json.loads(args.sources.read_text(encoding="utf-8"))
    sources = [SourceMetadata.model_validate(s) for s in sources_data][: args.max_sources]

    results: List[dict[str, Any]] = []
    if args.mode == "rule_based":
        for src in sources:
            extraction = extract_from_source_rule_based(src)
            results.append(
                {
                    "source_id": src.id,
                    "source": src.model_dump(mode="json"),
                    "extraction": extraction.model_dump(mode="json"),
                }
            )
    else:
        llm = OllamaLLMClient() if args.mode == "ollama" else get_default_llm()
        for src in sources:
            extraction = extract_from_source(src, llm)
            results.append(
                {
                    "source_id": src.id,
                    "source": src.model_dump(mode="json"),
                    "extraction": extraction.model_dump(mode="json"),
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Processed {len(sources)} sources ({args.mode}), wrote {len(results)} extractions to {args.output}")


if __name__ == "__main__":
    main()

