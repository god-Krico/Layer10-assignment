# AI Memory Layer — Grounded Long-Term Memory (GitHub Issues)

## Overview

This repo implements a grounded long-term memory system on top of GitHub
Issues as the public corpus. The system turns unstructured GitHub issues and
comments into:

- A **normalized source layer** (`SourceMetadata`).
- A **Pydantic-based ontology** (entities + claims with evidence/grounding).
- A **NetworkX-backed memory graph** (for entities, claims, and sources).
- An **LLM-based extraction pipeline** with validation/repair.

## Project Structure

- `ai_memory/ontology.py` – Pydantic models for:
  - `SourceMetadata` / `SourceType` (normalized artifacts from GitHub).
  - `Grounding` (mandatory evidence object for claims).
  - `Entity` / `EntityType` (canonical graph entities).
  - `Claim` / `ClaimKind` (claims about entities, with event/validity time).
  - `ContextPack` (container for retrieval responses).
- `ai_memory/graph.py` – `MemoryGraph` wrapper around a NetworkX
  `MultiDiGraph`, plus a typed `GraphNode` abstraction.
- `ai_memory/source_manager.py` – `SourceManager` that ingests GitHub Issues
  and comments into `SourceMetadata` objects using the public GitHub REST API.
- `ingest_github.py` – CLI script that runs the `SourceManager` and writes
  normalized sources to JSON.
- `ai_memory/dedup.py` – artifact/entity/claim dedup and canonicalization.
- `ai_memory/llm_client.py` – pluggable `LLMClient` abstractions for OpenAI
  and Anthropic, plus helpers for extracting JSON from model responses.
- `ai_memory/extraction.py` – extraction pipeline that:
  - Prompts an LLM to emit `ExtractionOutput` (entities + claims with groundings).
  - Validates and repairs malformed JSON using Pydantic and a repair loop.
  - Normalizes all `Grounding` objects (source ids and character offsets).
- `run_extraction.py` – CLI script that runs the extraction pipeline over the
  normalized sources and writes per-source extraction outputs.
- `build_graph.py` – builds a deduplicated `MemoryGraph` from the extraction
  outputs and writes both a gpickle and a JSON summary.
- `ai_memory/retrieval.py` – retrieval utilities and a CLI that loads the
  graph and returns a grounded `ContextPack` for a query.
- `ai_memory/quality.py` – confidence-based quality gate deciding which
  deduplicated claims become durable memory.
- `ai_memory/redaction.py` – tombstones a source and cascades removal to
  claims that depended solely on it, with a full undo log.
- `redact_source.py` – CLI wrapper around `redaction.py` for an already-built
  graph.
- `examples/` – checked-in outputs (graph, merge log, quality report, example
  context packs, a redaction demo) from a real run against
  `huggingface/transformers` — see `examples/README.md`.

## Installation

```bash
git clone https://github.com/god-Krico/AI-Memory-Layer.git
cd AI-Memory-Layer
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

You will also likely want a GitHub personal access token (PAT) for higher rate limits:

```bash
export GITHUB_TOKEN=ghp_your_token_here  # On Windows use `$env:GITHUB_TOKEN="..."`.
```

**Extraction modes (no API key required for default):**

- **`rule_based`** (default): No API key, no local model. Uses heuristics to extract entities (author, repo, issue, labels, @mentions) and claims (title, authored_by, has_label, mentions, body excerpt) with proper groundings. Ideal for students and demos.
- **`ollama`**: Free, runs a model locally. Install [Ollama](https://ollama.com), run `ollama pull llama3.2`, then use `--mode ollama`. No API key.
- **`llm`**: Uses OpenAI or Anthropic (requires API key). Set `MEMORY_LLM_PROVIDER=openai` or `anthropic` and the corresponding API key.

## Ingesting GitHub Issues

Use the `ingest_github.py` script to pull a slice of issues and comments from a
public repository and write them as normalized `SourceMetadata` JSON.

Example:

```bash
python ingest_github.py --repo owner/repo --state all --max-pages 2 --per-page 50
```

This will write `data/github_sources.json` (by default), containing a list of
normalized sources like:

```json
[
  {
    "id": "e2f1c0c0d1a2b3c4",
    "source_type": "github_issue",
    "external_id": "123",
    "repo": "owner/repo",
    "url": "https://github.com/owner/repo/issues/123",
    "author": "octocat",
    "created_at": "2024-01-01T00:00:00Z",
    "updated_at": "2024-01-02T00:00:00Z",
    "title": "Bug: something is broken",
    "body": "...",
    "raw": { "...": "..." }
  }
]
```

These normalized sources are the input to the extraction layer, where an LLM will
produce `Entity` and `Claim` objects with `Grounding` that can then be loaded into
the `MemoryGraph`.

## Running the Extraction Pipeline

With **no API key** (default, rule-based extraction):

```bash
python run_extraction.py --sources data/github_sources.json --output data/extracted.json --max-sources 5
# or explicitly:
python run_extraction.py --mode rule_based --sources data/github_sources.json --output data/extracted.json
```

With **local Ollama** (free, no key):

```bash
ollama pull llama3.2   # one-time
python run_extraction.py --mode ollama --sources data/github_sources.json --output data/extracted.json
```

With **OpenAI/Anthropic** (requires API key):

```bash
$env:OPENAI_API_KEY = "sk-..."
python run_extraction.py --mode llm --sources data/github_sources.json --output data/extracted.json
```

The script loads normalized `SourceMetadata` records, runs the chosen extractor (rule-based, Ollama, or hosted LLM), and writes per-source extractions to JSON for dedup and graph-building.

## Building the Memory Graph

With `data/extracted.json` in place, build the deduplicated graph:

```bash
python build_graph.py --extracted data/extracted.json --graph-output data/memory_graph.gpickle --summary-output data/memory_graph_summary.json
```

This will:

- Deduplicate artifacts (near-identical issues/comments).
- Canonicalize entities (merge aliases like `Ashwin` and `ashwin-mankar`).
- Deduplicate claims while merging evidence (`Grounding` objects).
- Write `data/merge_log.json`: an audit trail of every source/entity/claim
  merge (which id was folded into which, and why), so a bad merge can be
  spotted and manually reversed.
- Run a quality gate over the deduplicated claims (see below) and write
  `data/quality_gate_report.json` showing what was dropped and why.
- Build a `MemoryGraph` (entities + claims + sources) and save it to disk.

Curated example outputs from a real run (23 GitHub sources from
`huggingface/transformers`) are checked into [`examples/`](examples/README.md),
including the graph, merge log, quality report, and a few example
`ContextPack`s — see that directory for details.

## Redacting / Deleting a Source

Sources sometimes need to be removed after the fact (a deleted GitHub
comment, a redaction request). `redact_source.py` tombstones a source in an
already-built graph and cascades the change to dependent claims, without
mutating the original graph file:

```bash
python redact_source.py --graph data/memory_graph.gpickle --source-id <source_id> \
  --graph-output data/memory_graph_redacted.gpickle --log-output data/redaction_log.json
```

- The source node is kept (so ids/edges elsewhere don't dangle) but its
  `title`/`body`/`raw` are scrubbed and `is_redacted`/`redacted_at` are set.
- Any claim whose *only* evidence came from that source is removed — it can
  no longer be defended as memory.
- Any claim with other surviving groundings just has that source's
  groundings stripped out and stays in the graph.
- `redaction_log.json` records the original source content and every dropped
  claim in full, so the redaction is auditable and can be replayed backwards
  if it turns out to have been a mistake.

## Querying the Memory Graph

To ask a question and get a grounded context pack:

```bash
python -m ai_memory.retrieval --graph data/memory_graph.gpickle --query "Which issues mention NaN gradients?"
```

You will see a list of top claims, with truncated evidence excerpts and implicit
links back to the originating sources (via their ids). To write an example
`ContextPack` to JSON for your submission, use:

```bash
python -m ai_memory.retrieval --graph data/memory_graph.gpickle --query "Which issues mention NaN gradients?" --json-output data/contextpack_nan_gradients.json
```

You can repeat this for a few representative queries to build a small library of
grounded context packs as required by the assignment.

## Streamlit Visualization

To explore the memory graph interactively in the browser:

```bash
streamlit run viz_app.py
```

This UI lets you:

- Run queries and see the resulting claims, entities, and sources.
- View a small graph visualization (claims, entities, sources) for the current query.
- Click through to the original GitHub issue URLs from the evidence panel.

## Design: Ontology & Extraction Contract

- **Entities** (`Entity` / `EntityType`):
  - `ISSUE`: One per GitHub issue (subject of most claims).
  - `PERSON`: GitHub users (issue authors, mentioned users).
  - `REPOSITORY`: The `owner/repo` each issue belongs to.
  - `LABEL`: GitHub labels applied to issues.
- **Sources** (`SourceMetadata` / `SourceType`):
  - `GITHUB_ISSUE`: Issue metadata and body.
  - `GITHUB_COMMENT`: Comments attached to issues.
  - Each source has a stable internal `id`, `external_id` (issue number or comment id),
    `repo`, `author`, timestamps, `title`, `body`, and a `raw` payload.
- **Claims** (`Claim` / `ClaimKind`):
  - `FACT` claims for scalar properties like `title`.
  - `RELATIONSHIP` claims for links like `authored_by` and `mentions`.
  - `MEMBERSHIP` claims for labels (`has_label`).
  - `COMMENT` claims capturing the main body text (`body`).
- **Grounding** (`Grounding`):
  - Every claim must have at least one `Grounding` with:
    - `source_id` (back to `SourceMetadata.id`),
    - `text_excerpt`,
    - `char_start` / `char_end` offsets into the concatenated `title + body`,
    - optional `timestamp`.
  - The extraction pipeline enforces and repairs groundings so they are always valid.

The **extraction contract** is: given a `SourceMetadata` and its text, produce a
set of `Entity` objects and `Claim` objects such that each claim is grounded by
one or more `Grounding` instances that can be traced back to the underlying
GitHub issue or comment.

## Design: Extraction, Validation & Versioning

- **Rule-based extractor** (`extract_from_source_rule_based`):
  - Uses only GitHub metadata and text:
    - Creates an `ISSUE` or `OTHER` (for comments) entity.
    - Creates a `PERSON` entity for the author and one for each `@mention`.
    - Creates `REPOSITORY` and `LABEL` entities as needed.
    - Emits:
      - `title` fact claims on the issue/comment.
      - `authored_by` relationships.
      - `has_label` membership claims.
      - `mentions` relationships for each `@username` in the body.
      - `body` comment claims with a truncated excerpt (first 500 chars).
      - `STATUS_CHANGE` claims for issues, derived from the GitHub `state`/
        `closed_at` fields rather than free text: an `open` claim with
        `valid_from=created_at` (and `valid_to=closed_at` if closed), plus a
        `closed` claim with `valid_from=closed_at` and `valid_to=None` if the
        issue is closed. This is what makes "is this issue currently closed"
        vs "was this issue open at some point" both answerable from the same
        claim history instead of only tracking the latest state.
- **LLM-based extractor** (`extract_from_source`):
  - Uses a Pydantic JSON schema (`ExtractionOutput.model_json_schema()`),
    instruction prompts, and a repair loop:
    - First call asks the LLM to produce JSON exactly matching the schema.
    - If parsing/validation fails, the repair loop sends structured validation
      errors back to the model and asks for a corrected JSON.
    - After a valid `ExtractionOutput` is obtained, a deterministic
      `_repair_groundings` pass normalizes all groundings.
- **Validation & repair**:
  - Pydantic validation enforces required fields and types.
  - Grounding repair:
    - Forces `grounding.source_id == SourceMetadata.id`.
    - Recomputes offsets from `text_excerpt` when they are out of bounds.
    - Synthesizes a fallback grounding if a claim has none (using the first
      200 characters of the text).
- **Versioning**:
  - Every `ExtractionOutput` carries a `schema_version` (bumped when
    `Entity`/`Claim`/`Grounding` fields change in a backfill-worthy way) and
    an `extractor_version` (e.g. `rule_based@1.1.0` or
    `llm_prompt@1.0.0:gpt-4.1-mini`) identifying exactly which extractor and,
    for LLM mode, which model produced it.
  - Because this is stored per-source-record in `data/extracted.json`, you can
    filter for records with a stale `extractor_version` and re-run just those
    through `run_extraction.py` when the ontology or prompt changes, instead
    of reprocessing the whole corpus.
  - Changes to the schema/prompts themselves are still tracked via git commits
    on top of this.
- **Quality gates** (`ai_memory/quality.py`):
  - `apply_quality_gate` decides which deduplicated claims become durable
    memory: claims backed by more than one distinct source (cross-evidence
    support) only need `confidence >= 0.5`; single-source claims need
    `confidence >= 0.7`.
  - `build_graph.py` runs this automatically and writes
    `data/quality_gate_report.json` listing what was dropped and why, so a
    human can review borderline cases before raising/lowering the bar.
  - This is deliberately simple (a threshold, not a classifier) but gives the
    pipeline an explicit seam to add more signals later — source trust,
    age-based decay, human-review flags — without touching extraction.

## Design: Deduplication & Canonicalization

- **Artifact deduplication** (`dedup_sources`):
  - Groups issues/comments by normalized `(title, first 500 chars of body)`.
  - Picks the first artifact as canonical and remaps all `source_id` references
    to this canonical id.
  - Prevents quoted/duplicated issues from polluting memory with redundant
    nearly-identical artifacts.
- **Entity canonicalization** (`canonicalize_entities`):
  - Clusters entities of the same `EntityType` based on normalized name
    similarity (configurable threshold).
  - Within each cluster:
    - The first entity becomes canonical.
    - Aliases, attributes, and `source_ids` are merged into the canonical
      entity (union, without overwriting existing attributes).
  - Handles cases like `Ashwin`, `ashwin-mankar`, and `ashwin_mankar` being
    treated as the same person.
- **Claim deduplication** (`dedup_claims`):
  - Uses a structural key `(kind, subject_entity_id, predicate, object_entity_id, value)`.
  - Merges duplicate claims by:
    - Unioning groundings (keeping all distinct evidence snippets).
    - Adjusting event/validity times (earliest start, latest end).
    - Taking the maximum confidence as a heuristic.
  - This maintains both a canonical claim and a full audit trail of supporting
    evidence across sources.
- **Reversibility & audit** (`merge_log.json`):
  - `dedup_sources`, `canonicalize_entities`, and `dedup_claims` each return a
    merge log entry per merge: the duplicate id, the canonical id it was
    folded into, and the reason (exact match, or a name-similarity score for
    entities).
  - `build_graph.py` concatenates these into `data/merge_log.json`. Because
    every entry names both ids and the reason, undoing a specific bad merge
    means re-running the graph build with that pair's similarity threshold
    excluded (or, for a store with real update history, replaying the log
    backwards) rather than rebuilding from scratch.

## Design: Memory Graph & Time Semantics

- **Graph structure** (`MemoryGraph`):
  - Backed by a NetworkX `MultiDiGraph`.
  - Node types (`GraphNode.kind`):
    - `source`: `SourceMetadata` artifacts (issues & comments).
    - `entity`: `Entity` objects.
    - `claim`: `Claim` objects.
  - Edge types:
    - `supports`: `source -> claim` (evidence edges).
    - `subject`: `claim -> entity` (subject entity).
    - `object`: `claim -> entity` (object entity).
- **Time semantics**:
  - `Claim.event_time`: when the underlying event happened (e.g., issue created,
    body written).
  - `Claim.valid_from` / `valid_to`:
    - Represent the period over which the claim is considered true.
    - For simple facts (`title`, `has_label`), `valid_from` is the issue
      creation/update; `valid_to` may be left `None` for “still true”.
  - This is implemented, not just described: the rule-based extractor emits
    `STATUS_CHANGE` claims for issue `open`/`closed` transitions (see
    "Design: Extraction" above), so `search_memory` can return "is this
    currently closed" as a distinct, separately-grounded claim from "was this
    ever open" rather than only ever seeing the latest state.
- **Deletions & redactions** (`ai_memory/redaction.py`, `redact_source.py`):
  - Redacting a source scrubs its content and marks `is_redacted=True` but
    keeps the node (so ids elsewhere don't dangle), then cascades: claims that
    depended *only* on that source are removed (no longer defensible as
    memory), while claims with other groundings just lose that one piece of
    evidence and stay.
  - The operation writes an undo log containing the original source content
    and every dropped claim in full, and never mutates the input graph file
    in place — it writes a new graph file — so a redaction can be reviewed,
    audited, or reversed before it's treated as final.

## Design: Retrieval & Grounding

- **Retrieval** (`search_memory`):
  - Implements a lightweight hybrid retrieval over the graph:
    - Scores each claim using query-token overlap against:
      - `predicate`,
      - `value`,
      - evidence `text_excerpt`,
      - subject/entity names.
    - Ranks and returns the top-k claims.
  - Collects linked entities and sources to form a `ContextPack`.
- **Grounding guarantees**:
  - Every returned claim has at least one `Grounding` that points back to an
    underlying GitHub issue or comment, including the exact supporting snippet
    and offsets.
  - The CLI and Streamlit UI display these snippets and provide URLs for
    human inspection.

## Design: Visualization Layer

- **Streamlit app** (`viz_app.py`):
  - Loads the serialized `MemoryGraph` and summary.
  - Provides:
    - A query box and top-k slider.
    - A table of claims with subjects, objects, values, and evidence snippets.
    - A list of supporting sources with clickable GitHub URLs.
    - A small graph visualization (Graphviz) connecting sources, claims, and
      entities for the current query.
  - This makes the memory graph explorable and auditable end-to-end.

## Adapting to a Team Knowledge Environment (Email, Slack, Jira/Linear)

Although this implementation targets GitHub Issues, the design generalizes to a
broader organizational memory system covering email, chat, docs, and
structured trackers:

- **Ontology changes**:
  - Add new `SourceType` values for `email`, `slack_message`, `jira_issue`,
    `linear_task`.
  - Add entity types like `TEAM`, `PROJECT`, `COMPONENT`, `CUSTOMER`.
  - Extend `Claim` predicates to capture:
    - Ownership (`owned_by`, `assigned_to`),
    - Decisions (`decides`, `blocks`, `depends_on`),
    - Status transitions (`status_changed_from`, `status_changed_to`).
- **Extraction contract**:
  - For chat/email:
    - Extract participants, topics, decisions, and references to tickets/docs.
  - For Jira/Linear:
    - Extract structured fields (status, assignee, labels) and link them to
      unstructured discussions via shared entities (ticket id, component, project).
  - The same Pydantic-based schema and repair loop can be reused with
    domain-specific prompts.
- **Dedup & long-term memory**:
  - Artifact dedup across channels:
    - Same announcement emailed, posted in Slack, and logged in Jira should
      converge to one canonical claim with multiple groundings.
  - Long-term memory rules:
    - Only stable, cross-supported claims (e.g., decisions, final statuses)
      become durable memory.
    - Ephemeral chatter can be decayed or excluded at the claim level based on
      confidence and type.
- **Permissions & safety**:
  - In a production system, `SourceMetadata` would carry access control
    metadata; retrieval would filter sources and claims by the querying user’s
    permissions.
  - Grounding via `Grounding` + `SourceMetadata` ensures every answer can be
    traced back to concrete, inspectable evidence, respecting deletions and
    redactions by removing or tombstoning affected sources.



