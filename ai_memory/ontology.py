from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, HttpUrl


class SourceType(str, Enum):
    """Types of raw artifacts ingested into the system."""

    GITHUB_ISSUE = "github_issue"
    GITHUB_COMMENT = "github_comment"


class SourceMetadata(BaseModel):
    """
    Canonical description of a raw artifact (GitHub issue or comment).

    This is what the SourceManager is responsible for producing and tracking.
    """

    id: str = Field(..., description="Stable internal source id")
    source_type: SourceType
    external_id: str = Field(
        ...,
        description="Upstream identifier (e.g., GitHub issue number or comment id)",
    )
    repo: Optional[str] = Field(
        default=None, description="For GitHub sources: owner/repo string"
    )
    url: HttpUrl
    author: str
    created_at: datetime
    updated_at: Optional[datetime] = None
    title: Optional[str] = None
    body: Optional[str] = None
    raw: Dict[str, Any] = Field(
        default_factory=dict,
        description="Lossy but useful copy of the upstream payload for debugging",
    )
    is_redacted: bool = Field(
        default=False,
        description="True once this source has been tombstoned (content removed)",
    )
    redacted_at: Optional[datetime] = Field(
        default=None, description="When this source was redacted, if applicable"
    )


class Grounding(BaseModel):
    """
    Evidence that a claim or entity attribute is grounded in a specific source.

    Every claim MUST include at least one Grounding instance.
    """

    source_id: str = Field(..., description="Internal source id (from SourceMetadata)")
    text_excerpt: str = Field(..., description="Exact excerpt from the source text")
    char_start: int = Field(..., ge=0, description="Start offset of excerpt in source")
    char_end: int = Field(..., ge=0, description="End offset (exclusive) of excerpt")
    timestamp: Optional[datetime] = Field(
        default=None,
        description="Event time associated with this evidence, if applicable",
    )


class EntityType(str, Enum):
    PERSON = "person"
    ISSUE = "issue"
    REPOSITORY = "repository"
    LABEL = "label"
    MILESTONE = "milestone"
    TEAM = "team"
    COMPONENT = "component"
    OTHER = "other"


class Entity(BaseModel):
    """
    Canonical entity in the memory graph (person, issue, repo, etc.).
    """

    id: str = Field(..., description="Stable entity id (UUID or deterministic hash)")
    entity_type: EntityType
    name: str = Field(..., description="Primary human-readable name")
    aliases: List[str] = Field(default_factory=list)
    attributes: Dict[str, Any] = Field(
        default_factory=dict,
        description="Flexible bag of typed attributes (status, labels, etc.)",
    )
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    source_ids: List[str] = Field(
        default_factory=list,
        description="Source ids that directly mention or define this entity",
    )


class ClaimKind(str, Enum):
    FACT = "fact"
    RELATIONSHIP = "relationship"
    STATUS_CHANGE = "status_change"
    MEMBERSHIP = "membership"
    COMMENT = "comment"
    OTHER = "other"


class Claim(BaseModel):
    """
    A claim about entities or scalar values, backed by one or more Grounding objects.
    """

    id: str = Field(..., description="Stable claim id (UUID or deterministic hash)")
    kind: ClaimKind

    subject_entity_id: Optional[str] = Field(
        default=None,
        description="Entity that this claim is about (e.g., an issue or person)",
    )
    predicate: str = Field(
        ...,
        description="Relation name or property (e.g., 'assigned_to', 'status', 'mentions')",
    )
    object_entity_id: Optional[str] = Field(
        default=None,
        description="Optional object entity id when this is a relation between entities",
    )
    value: Optional[Any] = Field(
        default=None,
        description="Literal value for data claims (e.g., status='closed', title='...')",
    )

    groundings: List[Grounding] = Field(
        ...,
        description="One or more evidence pointers grounding this claim in sources",
        min_length=1,
    )

    event_time: Optional[datetime] = Field(
        default=None,
        description="When the underlying event occurred (e.g., status_changed_at)",
    )
    valid_from: Optional[datetime] = Field(
        default=None,
        description="When this claim became true in the modeled world",
    )
    valid_to: Optional[datetime] = Field(
        default=None,
        description="When this claim stopped being true (if known)",
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Model/system confidence in this claim after validation",
    )


class ContextPack(BaseModel):
    """
    Response object returned by the retrieval API.

    Contains entities, claims, and evidence snippets relevant to a query.
    """

    query: str
    entities: List[Entity] = Field(default_factory=list)
    claims: List[Claim] = Field(default_factory=list)
    supporting_sources: List[SourceMetadata] = Field(default_factory=list)

