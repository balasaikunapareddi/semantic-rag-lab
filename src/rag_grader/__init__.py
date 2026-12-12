"""Independent grader: metrics from rankings + gold labels only.

This package is never imported by the retrieval code. It grades what
the retriever produced, the way an outside evaluator would: given a
ranked list and the known-correct documents, how good was the ranking?
"""

from __future__ import annotations

import math


def recall_at_k(ranked_ids: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    return len(set(ranked_ids[:k]) & gold) / len(gold)


def reciprocal_rank(ranked_ids: list[str], gold: set[str]) -> float:
    for i, doc_id in enumerate(ranked_ids):
        if doc_id in gold:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked_ids: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2)
              for i, doc_id in enumerate(ranked_ids[:k]) if doc_id in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal else 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]


def grade_condition(rows: list[dict]) -> dict:
    """rows: [{ranked_ids, gold_ids, drifted, violations, latency_ms, refused}]"""
    answerable = [r for r in rows if r["gold_ids"]]
    unanswerable = [r for r in rows if not r["gold_ids"]]
    n = max(len(answerable), 1)
    return {
        "questions": len(rows),
        "answerable": len(answerable),
        # Denominators, explicit: ranking metrics (Hit@5, Recall@5,
        # nDCG@10, MRR) average over ANSWERABLE questions only.
        # Abstention is separate: unanswerable_refused /
        # unanswerable_total, never mixed into ranking denominators.
        # drift_rate / proposed_drift_rate average over ALL questions.
        # constraint_violations is a count of individual lost/changed
        # constraint instances summed over questions, not a count of
        # questions (drift_rate is the per-question share).
        "ranking_denominator": len(answerable),
        "drift_denominator": len(rows),
        "abstention_denominator": len(unanswerable),
        "violations_unit": "individual lost/changed constraint instances, summed over questions",
        # Recall@5 ceiling: a question with 10 gold variants can score
        # at most 5/10=0.5; a single-gold question can score 1.0. This
        # is the mean ceiling, so Recall@5 must be read against it.
        # Hit@5 (any gold in top 5) has ceiling 1.0 for every question.
        "recall_at_5_cap_mean": (
            sum(min(5, len(r["gold_ids"])) / len(r["gold_ids"])
                for r in answerable) / n),
        "recall_at_5": sum(recall_at_k(r["ranked_ids"], set(r["gold_ids"]), 5)
                           for r in answerable) / n,
        # With 10 gold variants per scenario, Recall@5 caps at 0.5;
        # Hit@5 (any correct article in top 5) is the readable number.
        "hit_at_5": sum(1 for r in answerable
                        if set(r["ranked_ids"][:5]) & set(r["gold_ids"])) / n,
        "ndcg_at_10": sum(ndcg_at_k(r["ranked_ids"], set(r["gold_ids"]), 10)
                          for r in answerable) / n,
        "mrr": sum(reciprocal_rank(r["ranked_ids"], set(r["gold_ids"]))
                   for r in answerable) / n,
        "drift_rate": (sum(1 for r in rows if r["drifted"]) / len(rows)
                       if rows else 0.0),
        "constraint_violations": sum(r["violations"] for r in rows),
        "mean_latency_ms": (sum(r["latency_ms"] for r in rows) / len(rows)
                            if rows else 0.0),
        "latency_p50_ms": _percentile([r["latency_ms"] for r in rows], 50),
        "latency_p95_ms": _percentile([r["latency_ms"] for r in rows], 95),
        "proposed_drift_rate": (sum(1 for r in rows if r.get("proposed_drifted"))
                                / len(rows) if rows else 0.0),
        "unanswerable_refused": sum(1 for r in unanswerable if r["refused"]),
        "unanswerable_total": len(unanswerable),
    }


def scenario_grade(rows: list[dict], doc_to_scenario: dict[str, str]) -> dict:
    """Scenario-level diagnostic: deduplicate document variants.

    The corpus has 10 near-duplicate variants per scenario, and many
    questions accept any variant as gold. That inflates document-level
    ranking metrics. Here each ranked list is collapsed to distinct
    scenarios (first occurrence wins) and gold to its scenario set, so
    a condition gets credit once per scenario, not per variant.
    """
    answerable = [r for r in rows if r["gold_ids"]]
    n = max(len(answerable), 1)
    hits = ndcgs = rrs = 0.0
    for r in answerable:
        seen: list[str] = []
        for doc_id in r["ranked_ids"]:
            scen = doc_to_scenario.get(doc_id, doc_id)
            if scen not in seen:
                seen.append(scen)
        gold_scen = {doc_to_scenario.get(g, g) for g in r["gold_ids"]}
        hits += 1.0 if set(seen[:5]) & gold_scen else 0.0
        ndcgs += ndcg_at_k(seen, gold_scen, 10)
        rrs += reciprocal_rank(seen, gold_scen)
    return {
        "answerable": len(answerable),
        "scenario_hit_at_5": hits / n,
        "scenario_ndcg_at_10": ndcgs / n,
        "scenario_mrr": rrs / n,
        "note": "ranked variants collapsed to distinct scenarios before grading",
    }
