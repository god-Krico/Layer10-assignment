# Example Outputs

Curated, checked-in outputs from one full run of the pipeline against
`huggingface/transformers` GitHub issues (23 sources: issues + comments),
using the no-API-key `rule_based` extractor. These are committed so the
graph/context-pack/audit outputs required by the take-home are reviewable
without re-running anything.

- `github_sources.json` — normalized `SourceMetadata` from `ingest_github.py`.
- `extracted.json` — per-source `Entity`/`Claim` extraction from `run_extraction.py`.
- `memory_graph.gpickle` / `memory_graph_summary.json` — the deduplicated
  `MemoryGraph` from `build_graph.py` (135 nodes / 191 edges).
- `merge_log.json` — every source/entity/claim merge made during dedup, with
  the reason and similarity score behind it (see "Reversibility" in the
  root README).
- `quality_gate_report.json` — how many claims were dropped for being
  low-confidence with no cross-evidence support (0 in this run — the
  rule-based extractor only ever emits confidence >= 0.9).
- `contextpacks/*.json` — example `ContextPack` results from
  `python -m ai_memory.retrieval`, for three representative queries:
  - `closed_status_bug.json` — "closed status bug" (exercises `STATUS_CHANGE`
    claims and "current vs historical" via `valid_from`/`valid_to`).
  - `assigned_issue.json` — "who is assigned to this issue" (exercises
    `mentions`/`authored_by` relationship claims).
  - `labels.json` — "labels bug enhancement" (exercises `has_label`
    membership claims).
- `redaction_demo/` — output of `redact_source.py` run against one source in
  `memory_graph.gpickle`: the resulting graph plus `redaction_log.json`,
  which records exactly what was dropped/trimmed and the original content
  (so the redaction can be audited or replayed backwards).

To regenerate all of this from scratch, see the root `README.md`.
