"""Preselected stratified live-model evaluation (12 questions).

Selection was frozen BEFORE any live model response was seen: the first
two questions of each kind in benchmark order (exact, everyday/natural,
paraphrase, negation, multi-constraint, unanswerable). No question was
swapped, dropped, or tuned after seeing responses. The subset mixes
dev and held-out questions; it is a live-behavior check, not a
held-out generalization estimate, and n=10 answerable is small.

Protocol: ONE rewrite call per answerable question. That single raw
proposal is reused for both conditions:
  rewrite_hybrid   proposal alone, unvalidated
  semantic_hybrid  same proposal validated/repaired/discarded by the
                   deterministic checker, fused with retained original
Ordinary baselines (keyword/dense/hybrid) are computed on the same
subset with no model call, for context. Unanswerable questions are
refused by the scope screen before any model call (0 calls), which is
reported as abstention, separate from ranking metrics.

Raw proposals, validator decisions, and effective queries are saved in
the output record so every live number is inspectable.
"""

from __future__ import annotations

import time

from rag_grader import grade_condition

from .guardrails import GuardrailRefusal, screen_query
from .models import Question
from .retrieval import Retriever

# Frozen before live responses: first two per kind in benchmark order.
# "everyday" in the selection plan = kind "natural" in the data.
LIVE_SUBSET: tuple[tuple[str, str], ...] = (
    ("Q01", "exact"), ("Q02", "exact"),
    ("Q11", "natural"), ("Q12", "natural"),
    ("Q21", "paraphrase"), ("Q22", "paraphrase"),
    ("Q36", "negation"), ("Q37", "negation"),
    ("Q46", "multi"), ("Q47", "multi"),
    ("Q56", "unanswerable"), ("Q57", "unanswerable"),
)
SELECTION_RULE = (
    "first two questions of each kind in benchmark order, frozen "
    "before any live response; no tuning, swapping, or dropping"
)


def select_live_questions(questions: list[Question]) -> list[Question]:
    by_id = {q.question_id: q for q in questions}
    selected = [by_id[qid] for qid, _kind in LIVE_SUBSET]
    for q, (_qid, kind) in zip(selected, LIVE_SUBSET):
        assert q.kind == kind, (q.question_id, q.kind, kind)
    return selected


def run_live_eval(retriever: Retriever, questions: list[Question],
                  proposal_fn, model_name: str) -> dict:
    """proposal_fn(query_text) -> raw rewrite text (one call/question)."""
    subset = select_live_questions(questions)
    per_question: list[dict] = []
    rows: dict[str, list[dict]] = {
        c: [] for c in
        ("keyword", "dense", "hybrid", "rewrite_hybrid", "semantic_hybrid")
    }
    calls = 0
    for q in subset:
        try:
            screen_query(q.text)
            refused = False
        except GuardrailRefusal:
            refused = True
        proposal = None
        if not refused:
            proposal = proposal_fn(q.text)
            calls += 1
        record: dict = {
            "question_id": q.question_id, "kind": q.kind, "text": q.text,
            "gold_ids": list(q.gold_doc_ids), "scope_refused": refused,
            "raw_proposal": proposal,
        }
        for condition in rows:
            result = retriever.search_with_proposal(
                q, condition, proposal=proposal)
            rows[condition].append({
                "question_id": q.question_id, "kind": q.kind,
                "ranked_ids": [h.doc_id for h in result.hits],
                "gold_ids": list(q.gold_doc_ids),
                "drifted": result.drifted,
                "proposed_drifted": result.proposed_drifted,
                "violations": result.constraint_violations,
                "latency_ms": result.latency_ms, "refused": result.refused,
            })
            if condition in ("rewrite_hybrid", "semantic_hybrid"):
                record[condition] = {
                    "ranked_ids": [h.doc_id for h in result.hits],
                    "proposed_drifted": result.proposed_drifted,
                    "applied_drifted": result.drifted,
                    "violations": result.constraint_violations,
                    "decision": result.augmentation_decision,
                    "effective_query": result.effective_query,
                    "refused": result.refused,
                }
        per_question.append(record)

    conditions = {c: grade_condition(r) for c, r in rows.items()}
    sem = [r for r in per_question if r.get("semantic_hybrid")]
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": model_name,
        "selection_rule": SELECTION_RULE,
        "subset": [{"question_id": qid, "kind": kind}
                   for qid, kind in LIVE_SUBSET],
        "questions": len(subset),
        "answerable": sum(1 for q in subset if q.gold_doc_ids),
        "unanswerable": sum(1 for q in subset if not q.gold_doc_ids),
        "model_calls": calls,
        "calls_note": ("one rewrite call per answerable question, reused "
                       "for rewrite_hybrid and semantic_hybrid; "
                       "unanswerable refused by scope screen, 0 calls"),
        "conditions": conditions,
        "semantic_decisions": {
            d: sum(1 for r in sem
                   if r["semantic_hybrid"]["decision"] == d)
            for d in ("accepted", "repaired", "fallback_original")
        },
        "per_question": per_question,
    }
