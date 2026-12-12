"""Retrieval conditions A-E plus mandatory ablations, same index.

A keyword (BM25) · B dense · C hybrid (strong baseline to beat) ·
D unrestricted rewrite alone -> hybrid ·
E same proposal + original retained + validator + weighted RRF
  (0.6 original / 0.4 augmented, fixed before held-out results) +
  eligibility filtering.
Ablations isolate filtering vs retention vs validation:
  hybrid_eligibility, fusion_unrestricted, semantic_no_eligibility.
Runtime code never imports question labels/qrels.
"""

from __future__ import annotations

import re
import time

from .augment import StubAugmenter
from .bm25 import BM25Index
from .constraints import check_drift, extract_constraints, repair
from .embedders import cosine_scores
from .guardrails import GuardrailRefusal, screen_document, screen_query
from .models import ConditionResult, Document, Question, SearchHit

CONDITIONS = (
    "keyword", "dense", "hybrid", "rewrite_hybrid", "semantic_hybrid",
)
ABLATIONS = (
    "hybrid_eligibility", "fusion_unrestricted", "semantic_no_eligibility",
)

# Excluded topic -> categories that are ineligible for that question.
_EXCLUSION_CATEGORIES = [
    # Exclusion context required: merely mentioning Wi-Fi (e.g. an
    # exact WIFI-1021 error-code question) must not block network docs.
    (r"not[^.]*wi-?fi|not[^.]*wireless", {"network"}),
    (r"not a phone problem|not.*mobile", set()),
    (r"not the camera", set()),
]


def rrf(rankings: list[list[int]], k: int = 60,
        weights: list[float] | None = None) -> list[float]:
    n = max((max(r) + 1 for r in rankings if r), default=0)
    scores = [0.0] * n
    weights = weights or [1.0] * len(rankings)
    for ranking, weight in zip(rankings, weights):
        for rank, doc_idx in enumerate(ranking):
            scores[doc_idx] += weight / (k + rank + 1)
    return scores


def _ranking(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: -scores[i])


class Retriever:
    def __init__(self, docs: list[Document], embedder, augmenter=None):
        self.docs = [d for d in docs if screen_document(d.text)]
        self.embedder = embedder
        self.augmenter = augmenter or StubAugmenter()
        self.bm25 = BM25Index([d.text for d in self.docs])
        self.doc_vecs = embedder.embed([d.text for d in self.docs])

    def _dense_scores(self, query: str) -> list[float]:
        qvec = self.embedder.embed([query])[0]
        return cosine_scores(qvec, self.doc_vecs)

    def _hybrid_ranking(self, query: str) -> list[int]:
        # Strong baseline: top-20 BM25 + top-20 dense, RRF k=60.
        bm25_top = _ranking(self.bm25.scores(query))[:20]
        dense_top = _ranking(self._dense_scores(query))[:20]
        scores = rrf([bm25_top, dense_top], k=60)
        # rrf() sizes by max index; pad to corpus size.
        scores += [0.0] * (len(self.docs) - len(scores))
        return _ranking(scores)

    def _hybrid_scores(self, query: str) -> list[float]:
        ranking = self._hybrid_ranking(query)
        scores = [0.0] * len(self.docs)
        for rank, i in enumerate(ranking):
            scores[i] = 1.0 / (rank + 1)
        return scores

    def eligibility_status(self, doc: Document, query: str) -> str:
        """Tri-state eligibility: compatible | incompatible | unknown.

        Unknown is NOT compatible: a document is only "compatible" with
        positive evidence (its error code is named in the query, or its
        product is named in the query). It is "incompatible" only on a
        contradiction (excluded category, or a same-family error code
        that differs from the one asked about). Everything else is
        "unknown" -- retained at its retrieval score, never promoted
        or reported as eligible.
        """
        low = query.lower()
        blocked: set[str] = set()
        for pattern, categories in _EXCLUSION_CATEGORIES:
            if re.search(pattern, low):
                blocked |= categories
        identifiers = set(extract_constraints(query).identifiers)
        if doc.category in blocked:
            return "incompatible"
        if identifiers and doc.error_code.upper() not in identifiers \
                and any(doc.error_code.split("-")[0] == i.split("-")[0]
                        for i in identifiers):
            return "incompatible"
        if doc.error_code.upper() in identifiers:
            return "compatible"
        if doc.product.lower() in low:
            return "compatible"
        return "unknown"

    def _apply_eligibility(self, scores: list[float],
                           query: str) -> tuple[list[float], dict[str, int]]:
        counts = {"compatible": 0, "incompatible": 0, "unknown": 0}
        out = []
        for s, doc in zip(scores, self.docs):
            status = self.eligibility_status(doc, query)
            counts[status] += 1
            # Only incompatibility removes a document. Unknown keeps
            # its score unchanged -- it is not treated as compatible.
            out.append(-1.0 if status == "incompatible" else s)
        return out, counts

    def search(self, question: Question, condition: str,
               top_k: int = 10) -> ConditionResult:
        return self.search_with_proposal(question, condition, top_k=top_k)

    def search_with_proposal(self, question: Question, condition: str,
                             proposal: str | None = None,
                             top_k: int = 10) -> ConditionResult:
        """Search, optionally reusing one pre-generated proposal.

        rewrite_hybrid and semantic_hybrid consume the SAME proposal
        text: rewrite searches it alone and unvalidated; semantic
        validates/repairs/falls back and fuses it with the retained
        original. Live evaluation generates one proposal per question
        and passes it to both, so the comparison is not confounded by
        two different model calls.
        """
        start = time.perf_counter()
        try:
            query = screen_query(question.text)
        except GuardrailRefusal as exc:
            return ConditionResult(
                condition=condition, question_id=question.question_id,
                latency_ms=(time.perf_counter() - start) * 1000,
                refused=True, refusal_reason=str(exc))

        drifted = proposed_drifted = False
        violations = 0
        raw_proposal = decision = effective = ""
        eligibility_counts: dict[str, int] = {}

        def get_proposal() -> str:
            if proposal is not None:
                return proposal
            return self.augmenter.rewrite(query).augmented
        if condition == "keyword":
            scores = self.bm25.scores(query)
        elif condition == "dense":
            scores = self._dense_scores(query)
        elif condition == "hybrid":
            scores = self._hybrid_scores(query)
        elif condition == "hybrid_eligibility":
            scores, eligibility_counts = self._apply_eligibility(
                self._hybrid_scores(query), query)
        elif condition == "rewrite_hybrid":
            raw_proposal = get_proposal()
            drifted, reasons = check_drift(query, raw_proposal)
            proposed_drifted = drifted
            violations = len(reasons)
            decision, effective = "unvalidated", raw_proposal
            scores = self._hybrid_scores(raw_proposal)
        elif condition == "fusion_unrestricted":
            # Original + unrestricted rewrite fused, NO validator.
            raw_proposal = get_proposal()
            drifted, reasons = check_drift(query, raw_proposal)
            proposed_drifted = drifted
            violations = len(reasons)
            decision, effective = "unvalidated", raw_proposal
            scores = rrf([self._hybrid_ranking(query),
                          self._hybrid_ranking(raw_proposal)],
                         weights=[0.6, 0.4])
            scores += [0.0] * (len(self.docs) - len(scores))
        elif condition in ("semantic_hybrid", "semantic_no_eligibility"):
            # Same proposal as rewrite_hybrid. Validator decides:
            # accepted / repaired (revalidated) / fallback_original
            # (unsupported proposal discarded). Applied drift is what
            # remains in the effective query -- by construction zero
            # within supported patterns, and reported as observed.
            raw_proposal = get_proposal()
            proposed_drifted, _ = check_drift(query, raw_proposal)
            aug = repair(query, raw_proposal)
            decision, effective = aug.decision, aug.effective_query
            _, reasons = check_drift(query, effective)
            drifted = bool(reasons)
            violations = len(reasons)
            scores = rrf([self._hybrid_ranking(query),
                          self._hybrid_ranking(effective)],
                         weights=[0.6, 0.4])
            scores += [0.0] * (len(self.docs) - len(scores))
            if condition == "semantic_hybrid":
                scores, eligibility_counts = self._apply_eligibility(scores, query)
        else:
            raise ValueError(f"unknown condition {condition}")

        order = [i for i in _ranking(scores) if scores[i] > -1.0][:top_k]
        hits = tuple(
            SearchHit(doc_id=self.docs[i].doc_id, score=float(scores[i]),
                      rank=r + 1)
            for r, i in enumerate(order))
        return ConditionResult(
            condition=condition, question_id=question.question_id, hits=hits,
            latency_ms=(time.perf_counter() - start) * 1000,
            drifted=drifted, proposed_drifted=proposed_drifted,
            constraint_violations=violations, raw_proposal=raw_proposal,
            augmentation_decision=decision, effective_query=effective,
            eligibility_counts=eligibility_counts)
