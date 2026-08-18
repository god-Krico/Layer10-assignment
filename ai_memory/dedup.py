from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Tuple

from .ontology import Claim, Entity, EntityType, Grounding, SourceMetadata

# A merge log entry records *why* a merge happened, so it can be audited or
# undone later: the losing id, the id it was folded into, the kind of merge,
# and a human-readable reason.
MergeLogEntry = Dict[str, Any]


def _normalize_name(name: str) -> str:
    return "".join(ch.lower() for ch in name.strip() if ch.isalnum() or ch.isspace())


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def dedup_sources(
    sources: List[SourceMetadata],
) -> Tuple[List[SourceMetadata], Dict[str, str], List[MergeLogEntry]]:
    """
    Artifact deduplication: collapse near-identical issues/comments.

    We identify duplicates by normalized (title, first 500 chars of body).
    Returns a list of canonical sources, a mapping from old_id -> canonical_id,
    and a merge log explaining every non-trivial merge (for audit/undo).
    """
    buckets: Dict[tuple[str, str], List[SourceMetadata]] = defaultdict(list)
    for s in sources:
        title = (s.title or "").strip().lower()
        body = (s.body or "")[:500].strip().lower()
        buckets[(title, body)].append(s)

    canonicals: List[SourceMetadata] = []
    id_map: Dict[str, str] = {}
    merge_log: List[MergeLogEntry] = []

    for (title, body), group in buckets.items():
        canonical = group[0]
        canonicals.append(canonical)
        for s in group:
            id_map[s.id] = canonical.id
            if s.id != canonical.id:
                merge_log.append(
                    {
                        "level": "source",
                        "duplicate_id": s.id,
                        "canonical_id": canonical.id,
                        "reason": "identical normalized (title, body[:500])",
                    }
                )

    return canonicals, id_map, merge_log


def canonicalize_entities(
    entities: List[Entity],
    similarity_threshold: float = 0.82,
) -> Tuple[List[Entity], Dict[str, str], List[MergeLogEntry]]:
    """
    Entity canonicalization: merge aliases like 'Ashwin' and 'ashwin-mankar'.

    We cluster entities by type and name similarity; within each cluster, the
    first entity becomes canonical, and others are merged into it (aliases,
    attributes, and source_ids are unioned). Returns the canonical entities,
    an id_map of old_id -> canonical_id, and a merge log recording the
    similarity score behind every merge (so a bad merge can be spotted and
    reversed by re-splitting on that entity pair).
    """
    by_type: Dict[EntityType, List[Entity]] = defaultdict(list)
    for e in entities:
        by_type[e.entity_type].append(e)

    canonical_entities: List[Entity] = []
    id_map: Dict[str, str] = {}
    merge_log: List[MergeLogEntry] = []

    for etype, group in by_type.items():
        for e in group:
            norm_name = _normalize_name(e.name)
            matched_canonical = None
            match_score = None

            for ce in canonical_entities:
                if ce.entity_type != etype:
                    continue
                if _normalize_name(ce.name) == norm_name:
                    matched_canonical = ce
                    match_score = 1.0
                    break
                score = _similar(_normalize_name(ce.name), norm_name)
                if score >= similarity_threshold:
                    matched_canonical = ce
                    match_score = score
                    break

            if matched_canonical is None:
                canonical_entities.append(e)
                id_map[e.id] = e.id
            else:
                # Merge aliases and sources into the canonical entity.
                alias_set = set(matched_canonical.aliases)
                alias_set.add(e.name)
                alias_set.update(e.aliases)
                matched_canonical.aliases = sorted(alias_set)

                src_ids = set(matched_canonical.source_ids)
                src_ids.update(e.source_ids)
                matched_canonical.source_ids = sorted(src_ids)

                # Attributes: later entities' attributes can fill gaps but do
                # not overwrite existing keys.
                for k, v in e.attributes.items():
                    if k not in matched_canonical.attributes:
                        matched_canonical.attributes[k] = v

                id_map[e.id] = matched_canonical.id
                merge_log.append(
                    {
                        "level": "entity",
                        "entity_type": etype.value,
                        "duplicate_id": e.id,
                        "duplicate_name": e.name,
                        "canonical_id": matched_canonical.id,
                        "canonical_name": matched_canonical.name,
                        "name_similarity": round(match_score, 3),
                        "reason": (
                            "exact normalized name match"
                            if match_score == 1.0
                            else f"name similarity {match_score:.2f} >= threshold {similarity_threshold}"
                        ),
                    }
                )

    return canonical_entities, id_map, merge_log


def dedup_claims(claims: List[Claim]) -> Tuple[List[Claim], List[MergeLogEntry]]:
    """
    Claim deduplication: merge repeated statements of the same fact while
    keeping a set of supporting evidence (Grounding objects).

    Two claims are considered the same if they have the same kind, subject,
    predicate, object, and value (stringified). Returns the deduplicated
    claims plus a merge log of which claim ids were folded into which.
    """
    buckets: Dict[tuple, Claim] = {}
    merge_log: List[MergeLogEntry] = []

    for c in claims:
        key = (
            c.kind,
            c.subject_entity_id,
            c.predicate,
            c.object_entity_id,
            str(c.value),
        )
        if key not in buckets:
            buckets[key] = c
            continue

        canonical = buckets[key]

        # Merge groundings, avoiding exact duplicates.
        seen_g: set[tuple[str, int, int]] = {
            (g.source_id, g.char_start, g.char_end) for g in canonical.groundings
        }
        for g in c.groundings:
            sig = (g.source_id, g.char_start, g.char_end)
            if sig not in seen_g:
                canonical.groundings.append(g)
                seen_g.add(sig)

        # Event/validity time: keep earliest start, latest end.
        if c.event_time and (
            canonical.event_time is None or c.event_time < canonical.event_time
        ):
            canonical.event_time = c.event_time
        if c.valid_from and (
            canonical.valid_from is None or c.valid_from < canonical.valid_from
        ):
            canonical.valid_from = c.valid_from
        if c.valid_to and (
            canonical.valid_to is None or c.valid_to > canonical.valid_to
        ):
            canonical.valid_to = c.valid_to

        # Confidence: keep the max as a simple heuristic.
        canonical.confidence = max(canonical.confidence, c.confidence)

        merge_log.append(
            {
                "level": "claim",
                "duplicate_id": c.id,
                "canonical_id": canonical.id,
                "key": [str(k) for k in key],
                "reason": "identical (kind, subject, predicate, object, value)",
            }
        )

    return list(buckets.values()), merge_log


