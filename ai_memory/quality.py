from __future__ import annotations

from typing import List, Tuple

from .ontology import Claim

# Claims backed by more than one independent Grounding have already survived
# cross-evidence support, so we hold them to a lower confidence bar than
# claims resting on a single source.
DEFAULT_MIN_CONFIDENCE_MULTI_EVIDENCE = 0.5
DEFAULT_MIN_CONFIDENCE_SINGLE_EVIDENCE = 0.7


def apply_quality_gate(
    claims: List[Claim],
    min_confidence_multi_evidence: float = DEFAULT_MIN_CONFIDENCE_MULTI_EVIDENCE,
    min_confidence_single_evidence: float = DEFAULT_MIN_CONFIDENCE_SINGLE_EVIDENCE,
) -> Tuple[List[Claim], List[Claim]]:
    """
    Decide which claims are trustworthy enough to become durable memory.

    This is intentionally simple (a confidence threshold, relaxed when a claim
    has cross-evidence support from more than one Grounding) but gives the
    pipeline an explicit place to add more signals later: human review flags,
    source trust scores, decay by age, etc.

    Returns (kept, dropped).
    """
    kept: List[Claim] = []
    dropped: List[Claim] = []

    for c in claims:
        distinct_sources = {g.source_id for g in c.groundings}
        threshold = (
            min_confidence_multi_evidence
            if len(distinct_sources) > 1
            else min_confidence_single_evidence
        )
        if c.confidence >= threshold:
            kept.append(c)
        else:
            dropped.append(c)

    return kept, dropped
