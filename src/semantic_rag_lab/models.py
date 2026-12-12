"""Typed schemas. Extra fields are forbidden everywhere: user text and
model output are untrusted data, parsed into these shapes or rejected."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Document(Strict):
    doc_id: str
    title: str
    body: str
    category: str
    product: str
    error_code: str

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.body}"


class Question(Strict):
    question_id: str
    text: str
    kind: str  # exact | natural | paraphrase | negation | multi | unanswerable
    gold_doc_ids: tuple[str, ...] = ()


class Constraints(Strict):
    """The parts of a question that augmentation must never lose."""

    identifiers: tuple[str, ...] = ()
    numbers: tuple[str, ...] = ()
    exclusions: tuple[str, ...] = ()
    quoted: tuple[str, ...] = ()


class Augmentation(Strict):
    """Inspectable augmentation record: raw proposal -> decision -> effective.

    ``augmented`` is the effective query actually searched. ``raw_proposal``
    is exactly what the model/stub proposed, before validation. ``decision``
    is accepted | repaired | fallback_original (unsupported proposal
    discarded, original query searched instead).
    """
    original: str
    augmented: str
    raw_proposal: str = ""
    decision: str = "accepted"
    expansion_terms: tuple[str, ...] = ()
    drifted: bool = False
    drift_reasons: tuple[str, ...] = ()
    repaired: bool = False
    fallback_reason: str = ""  # UNRESOLVED|INVALID_SCHEMA|IDENTIFIER_DRIFT|NUMERIC_DRIFT|EXCLUSION_DRIFT|ENTITY_ROLE_DRIFT

    @property
    def effective_query(self) -> str:
        return self.augmented


class SearchHit(Strict):
    doc_id: str
    score: float
    rank: int


class ConditionResult(Strict):
    condition: str
    question_id: str
    hits: tuple[SearchHit, ...] = ()
    latency_ms: float = 0.0
    drifted: bool = False
    proposed_drifted: bool = False
    constraint_violations: int = 0
    refused: bool = False
    refusal_reason: str = ""
    raw_proposal: str = ""
    augmentation_decision: str = ""
    effective_query: str = ""
    eligibility_counts: dict[str, int] = {}


class ScopeContext(Strict):
    """Frozen scope lock: fictional enterprise-IT help center only."""

    domain: str = "fictional enterprise IT support"
    allowed_categories: tuple[str, ...] = (
        "vpn", "network", "email", "account", "hardware", "software",
        "printer", "security", "storage", "meetings",
    )
    max_query_chars: int = Field(default=500, ge=1)
