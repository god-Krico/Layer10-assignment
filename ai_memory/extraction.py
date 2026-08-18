from __future__ import annotations

import hashlib
import json
import re
from typing import Any, List, Tuple

from pydantic import BaseModel, Field, ValidationError

from .llm_client import LLMClient, extract_json_from_text
from .ontology import (
    Claim,
    ClaimKind,
    ContextPack,
    Entity,
    EntityType,
    Grounding,
    SourceMetadata,
    SourceType,
)


# Bump when Entity/Claim/Grounding fields or extraction prompts change in a way
# that would make old ExtractionOutput records stale and worth backfilling.
SCHEMA_VERSION = "1.0.0"
RULE_BASED_EXTRACTOR_VERSION = "rule_based@1.1.0"
LLM_PROMPT_VERSION = "llm_prompt@1.0.0"


class ExtractionOutput(BaseModel):
    """
    Structured extraction result for a single source artifact.

    This is the contract we expect the LLM to satisfy.
    """

    entities: List[Entity]
    claims: List[Claim]
    schema_version: str = Field(default=SCHEMA_VERSION)
    extractor_version: str = Field(
        default="unknown",
        description=(
            "Identifies which extractor/prompt produced this output, e.g. "
            "'rule_based@1.1.0' or 'llm_prompt@1.0.0:gpt-4.1-mini'. Used to "
            "decide what to backfill when the ontology or prompts change."
        ),
    )


def _build_system_prompt() -> str:
    return (
        "You are a precise information extraction system for GitHub Issues. "
        "Given an issue or comment, you must extract:\n"
        "- Canonical entities (people, issues, repositories, components/modules).\n"
        "- Claims about those entities (status, relationships, summaries, events).\n\n"
        "Every claim MUST be grounded in the source text via a Grounding object "
        "containing source_id, text_excerpt, and character offsets. "
        "Return ONLY valid JSON that conforms exactly to the provided schema. "
        "Do not include explanations, comments, or code fences."
    )


def _build_user_prompt(source: SourceMetadata, schema: dict[str, Any]) -> str:
    text_parts = []
    if source.title:
        text_parts.append(source.title)
    if source.body:
        text_parts.append(source.body)
    full_text = "\n\n".join(text_parts)

    return json.dumps(
        {
            "instructions": (
                "You are given a single GitHub issue or comment and must produce "
                "structured entities and claims. Use the 'schema' to understand "
                "the expected JSON structure. "
                "Use the provided 'source' metadata and 'text' fields to fill in "
                "entity attributes and claim groundings."
            ),
            "schema": schema,
            "source": source.model_dump(mode="json"),
            "text": full_text,
        },
        indent=2,
    )


def _repair_groundings(output: ExtractionOutput, source: SourceMetadata) -> ExtractionOutput:
    """
    Deterministic normalization pass over Grounding objects.

    - Ensure source_id is set to the current SourceMetadata.id.
    - Ensure character offsets are within bounds; if invalid, recompute using
      text_excerpt and the concatenated source text.
    - If a claim has no groundings, synthesize one using the first 200 chars.
    """
    text_parts = []
    if source.title:
        text_parts.append(source.title)
    if source.body:
        text_parts.append(source.body)
    full_text = "\n\n".join(text_parts)
    text_len = len(full_text)

    def clamp_grounding(g: Grounding) -> Grounding:
        # Always point to the current source.
        g.source_id = source.id

        if text_len == 0:
            g.char_start = 0
            g.char_end = 0
            return g

        # If offsets are clearly invalid, try to recompute from excerpt.
        if g.char_start < 0 or g.char_end <= g.char_start or g.char_end > text_len:
            if g.text_excerpt:
                idx = full_text.find(g.text_excerpt)
                if idx != -1:
                    g.char_start = idx
                    g.char_end = idx + len(g.text_excerpt)
                else:
                    g.char_start = 0
                    g.char_end = min(len(g.text_excerpt), text_len)
            else:
                g.char_start = 0
                g.char_end = min(200, text_len)

        return g

    for claim in output.claims:
        if not claim.groundings:
            # Synthesize a minimal grounding using the beginning of the text.
            excerpt = full_text[:200]
            claim.groundings = [
                Grounding(
                    source_id=source.id,
                    text_excerpt=excerpt,
                    char_start=0,
                    char_end=len(excerpt),
                    timestamp=source.created_at,
                )
            ]
        else:
            claim.groundings = [clamp_grounding(g) for g in claim.groundings]

    return output


def extract_from_source(source: SourceMetadata, llm: LLMClient, max_attempts: int = 3) -> ExtractionOutput:
    """
    Run the extraction pipeline for a single SourceMetadata object:

    1. Ask the LLM to produce JSON matching ExtractionOutput.
    2. Attempt to parse and validate with Pydantic.
    3. If parsing/validation fails, send a repair prompt with the error and
       ask the model to fix the JSON.
    4. Run deterministic normalization over groundings.
    """
    schema = ExtractionOutput.model_json_schema()
    system_prompt = _build_system_prompt()

    # First attempt: standard extraction prompt.
    user_prompt = _build_user_prompt(source, schema)

    last_error: str | None = None
    raw_response: str | None = None

    for attempt in range(1, max_attempts + 1):
        if attempt == 1:
            raw_response = llm.generate_json(system_prompt, user_prompt)
        else:
            repair_prompt = json.dumps(
                {
                    "instructions": (
                        "The previous JSON did not validate against the schema. "
                        "Here are the validation errors; return a corrected JSON "
                        "that fixes them and still matches the same intent. "
                        "Return ONLY the JSON object."
                    ),
                    "schema": schema,
                    "validation_error": last_error,
                    "previous_response": raw_response,
                },
                indent=2,
            )
            raw_response = llm.generate_json(system_prompt, repair_prompt)

        try:
            json_str = extract_json_from_text(raw_response)
            data = json.loads(json_str)
            output = ExtractionOutput.model_validate(data)
            output = _repair_groundings(output, source)
            output.extractor_version = f"{LLM_PROMPT_VERSION}:{getattr(llm, '_model', llm.__class__.__name__)}"
            return output
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)
            continue

    # As a safety net, if all repair attempts fail, return an empty extraction.
    return ExtractionOutput(
        entities=[],
        claims=[],
        extractor_version=f"{LLM_PROMPT_VERSION}:failed",
    )


def _stable_id(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]


def extract_from_source_rule_based(source: SourceMetadata) -> ExtractionOutput:
    """
    Extract entities and claims from a GitHub source using only heuristics – no LLM, no API key.

    Produces:
      - author (PERSON), repo (REPOSITORY), issue/comment artifact, labels (LABEL),
        @mentions (PERSON), and claims (title, authored_by, has_label, mentions, body).
    """
    text_parts = []
    if source.title:
        text_parts.append(source.title)
    if source.body:
        text_parts.append(source.body)
    full_text = "\n\n".join(text_parts)
    raw = source.raw or {}

    entities: List[Entity] = []
    claims: List[Claim] = []

    def grounding(excerpt: str) -> Grounding:
        if not full_text or not excerpt:
            return Grounding(
                source_id=source.id,
                text_excerpt=excerpt or "(no text)",
                char_start=0,
                char_end=0,
                timestamp=source.created_at,
            )
        start = full_text.find(excerpt)
        if start == -1:
            start, end = 0, min(len(excerpt), len(full_text))
        else:
            end = start + len(excerpt)
        return Grounding(
            source_id=source.id,
            text_excerpt=excerpt,
            char_start=start,
            char_end=end,
            timestamp=source.created_at,
        )

    # Author
    author_id = _stable_id(f"person:{source.author}")
    entities.append(
        Entity(
            id=author_id,
            entity_type=EntityType.PERSON,
            name=source.author,
            aliases=[],
            source_ids=[source.id],
            created_at=source.created_at,
            updated_at=source.updated_at,
        )
    )

    # Repository
    if source.repo:
        repo_id = _stable_id(f"repo:{source.repo}")
        entities.append(
            Entity(
                id=repo_id,
                entity_type=EntityType.REPOSITORY,
                name=source.repo,
                aliases=[],
                source_ids=[source.id],
                created_at=source.created_at,
                updated_at=source.updated_at,
            )
        )

    # Issue or comment artifact
    if source.source_type == SourceType.GITHUB_ISSUE:
        artifact_id = _stable_id(f"issue:{source.repo or 'unknown'}#{source.external_id}")
        artifact_type = EntityType.ISSUE
        artifact_name = source.title or f"Issue #{source.external_id}"
    else:
        artifact_id = _stable_id(f"comment:{source.id}")
        artifact_type = EntityType.OTHER
        artifact_name = f"Comment {source.external_id}"
    entities.append(
        Entity(
            id=artifact_id,
            entity_type=artifact_type,
            name=artifact_name,
            attributes={"external_id": source.external_id, "repo": source.repo},
            source_ids=[source.id],
            created_at=source.created_at,
            updated_at=source.updated_at,
        )
    )

    # Title claim
    if source.title:
        claims.append(
            Claim(
                id=_stable_id(f"claim:title:{source.id}"),
                kind=ClaimKind.FACT,
                subject_entity_id=artifact_id,
                predicate="title",
                value=source.title,
                groundings=[grounding(source.title)],
                event_time=source.created_at,
                valid_from=source.created_at,
                confidence=1.0,
            )
        )

    # Authored by
    claims.append(
        Claim(
            id=_stable_id(f"claim:authored:{source.id}"),
            kind=ClaimKind.RELATIONSHIP,
            subject_entity_id=artifact_id,
            predicate="authored_by",
            object_entity_id=author_id,
            groundings=[grounding(source.author)],
            event_time=source.created_at,
            confidence=1.0,
        )
    )

    # Labels (from raw GitHub payload)
    for lab in raw.get("labels", []):
        name = lab.get("name") or str(lab)
        label_id = _stable_id(f"label:{source.repo or 'unknown'}:{name}")
        if not any(e.id == label_id for e in entities):
            entities.append(
                Entity(
                    id=label_id,
                    entity_type=EntityType.LABEL,
                    name=name,
                    source_ids=[source.id],
                )
            )
        claims.append(
            Claim(
                id=_stable_id(f"claim:label:{source.id}:{name}"),
                kind=ClaimKind.MEMBERSHIP,
                subject_entity_id=artifact_id,
                predicate="has_label",
                object_entity_id=label_id,
                groundings=[grounding(name)],
                confidence=1.0,
            )
        )

    # @mentions in body
    body = source.body or ""
    for match in re.finditer(r"@([a-zA-Z0-9_-]+)", body):
        username = match.group(1)
        if username.lower() == source.author.lower():
            continue
        mention_id = _stable_id(f"person:{username}")
        if not any(e.id == mention_id for e in entities):
            entities.append(
                Entity(
                    id=mention_id,
                    entity_type=EntityType.PERSON,
                    name=username,
                    aliases=[],
                    source_ids=[source.id],
                )
            )
        excerpt = match.group(0)
        claims.append(
            Claim(
                id=_stable_id(f"claim:mention:{source.id}:{username}"),
                kind=ClaimKind.RELATIONSHIP,
                subject_entity_id=artifact_id,
                predicate="mentions",
                object_entity_id=mention_id,
                groundings=[grounding(excerpt)],
                confidence=0.9,
            )
        )

    # Body excerpt claim
    if full_text:
        excerpt = full_text[:500].rstrip()
        if excerpt:
            claims.append(
                Claim(
                    id=_stable_id(f"claim:body:{source.id}"),
                    kind=ClaimKind.COMMENT,
                    subject_entity_id=artifact_id,
                    predicate="body",
                    value=excerpt,
                    groundings=[grounding(excerpt)],
                    event_time=source.created_at,
                    confidence=0.95,
                )
            )

    # Status change claims (issues only): derived from structured GitHub
    # metadata rather than free text, so groundings anchor to the raw field
    # rather than a text offset. This is what lets retrieval distinguish
    # "was open" (historical) from "is closed" (current).
    if source.source_type == SourceType.GITHUB_ISSUE:
        state = raw.get("state")
        closed_at_raw = raw.get("closed_at")
        closed_at = None
        if closed_at_raw:
            try:
                from datetime import datetime as _dt

                closed_at = _dt.fromisoformat(str(closed_at_raw).replace("Z", "+00:00"))
            except ValueError:
                closed_at = None

        def status_grounding(value: str, ts) -> Grounding:
            return Grounding(
                source_id=source.id,
                text_excerpt=f"(structured field) state={value}",
                char_start=0,
                char_end=0,
                timestamp=ts,
            )

        if state:
            claims.append(
                Claim(
                    id=_stable_id(f"claim:status:open:{source.id}"),
                    kind=ClaimKind.STATUS_CHANGE,
                    subject_entity_id=artifact_id,
                    predicate="status",
                    value="open",
                    groundings=[status_grounding("open", source.created_at)],
                    event_time=source.created_at,
                    valid_from=source.created_at,
                    valid_to=closed_at,
                    confidence=1.0,
                )
            )
            if state == "closed":
                claims.append(
                    Claim(
                        id=_stable_id(f"claim:status:closed:{source.id}"),
                        kind=ClaimKind.STATUS_CHANGE,
                        subject_entity_id=artifact_id,
                        predicate="status",
                        value="closed",
                        groundings=[status_grounding("closed", closed_at)],
                        event_time=closed_at or source.updated_at,
                        valid_from=closed_at or source.updated_at,
                        valid_to=None,
                        confidence=1.0,
                    )
                )

    return ExtractionOutput(
        entities=entities, claims=claims, extractor_version=RULE_BASED_EXTRACTOR_VERSION
    )


def extraction_to_context_pack(
    query: str,
    source: SourceMetadata,
    extraction: ExtractionOutput,
) -> ContextPack:
    """
    Convenience helper: turn an ExtractionOutput into a ContextPack for a
    single source and query.
    """
    return ContextPack(
        query=query,
        entities=extraction.entities,
        claims=extraction.claims,
        supporting_sources=[source],
    )

