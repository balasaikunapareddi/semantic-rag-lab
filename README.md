# semantic-rag-lab

**Meaning-preserving semantic search lab: a fictional enterprise-IT help-center retrieval system that compares keyword, dense, hybrid, unrestricted LLM rewriting, and constraint-preserving semantic augmentation, so a question can be understood better without losing the identifiers, numbers, and exclusions that made it specific.**

## The problem, in plain English

John's laptop connects fine at the office. At home, he cannot reach
anything internal.

He opens the help center and types what he would say to a person:
"laptop connects at work but not at home."

The article that would fix it is already there. It is titled
something like "VPN tunnel fails from home network." But John's words
and the article's words barely overlap, so search returns remote-work
policy pages instead — documents about working from home, not about
fixing his connection.

That is the everyday failure of search: the answer exists, the
question is reasonable, and they still miss each other because they
use different words for the same thing.

## Why this is coming up now

For years the fix was keywords: guess the exact words the document
used. Semantic search changed that — embedding models match meaning,
so "cannot reach anything internal" can find "tunnel unreachable"
without sharing a single word.

But meaning-matching has its own failure mode. A question is not just
a topic. It carries specifics: an error code, a product version, a
"not this, that." Pure similarity can understand the general subject
and lose the one detail that mattered. Recent work on semantic query
augmentation (SemaRAG, "Ask Twice, Search Once", arXiv:2612.09303,
December 2026) enriches the query with explicit semantic signals
before searching — which raises the obvious question: when you let a
model enrich or rewrite the question, how do you know it preserved
what the user actually asked?

Semantic similarity is useful. It is not the same thing as semantic
correctness. This lab measures the difference.

## The idea

Five ways of searching the same 240 fictional Northbridge Systems help-center articles,
answering the same 60 labeled questions (12 dev / 48 held-out, frozen split; headline numbers are held-out):

1. **keyword** — BM25 only. Exact words or nothing.
2. **dense** — embedding similarity only (BAAI/bge-small-en-v1.5).
3. **hybrid** — BM25 + dense, reciprocal rank fusion.
4. **rewrite_hybrid** — an LLM-style rewrite *replaces* the question,
   then hybrid search. Whatever the rewrite drops is gone.
5. **semantic_hybrid** — the *same* proposal as condition 4, but the
   original question is retained, a deterministic checker verifies
   every identifier, number, and exclusion survived (repairing and
   revalidating, or discarding an unsupported proposal), then a
   weighted retriever fuses original (0.6) and validated proposal
   (0.4).

The deterministic core is the constraint checker: typed schemas,
regex-extracted identifiers/numbers/exclusions, drift detection, and
repair. The model proposes; the checker disposes.

## Quickstart

```bash
make install     # create .venv, install package + dev deps
make demo        # John's laptop, five conditions (downloads ~65 MB model once)
make test        # pytest, no network
make benchmark   # 60 questions x 5 conditions, writes benchmark.json
make live        # live Gemini augmentation + grounded answer (needs GEMINI_API_KEY)
```

## Results

Tables below are generated from `benchmark.json` / `live_results.json`
records by `make benchmark` (never hand-entered figures; regenerate
after any code change).

### How to read the denominators

Held-out = 48 questions, of which **44 are answerable** and 4 are
unanswerable. Ranking metrics (Hit@5, Recall@5, nDCG@10, MRR) average
over the **44 answerable** only. Abstention is separate: unanswerable
refused **4/4**, never mixed into ranking denominators. Drift rates
average over all 48. **Violations are individual lost/changed
constraint instances summed over questions, not a question count** —
rewrite_hybrid's 25 violations occurred across 13 of 48 drifted
questions (drift 0.27). Hit@5 = any gold article in the top 5
(ceiling 1.0). Recall@5 = share of all gold articles in the top 5;
questions accepting any of 10 scenario variants cap at 0.5, so mean
Recall@5 ceiling here is 0.682, not 1.0 — read Recall@5 against
that cap.

| Condition (held-out) | Hit@5 | Recall@5 | nDCG@10 | MRR | Proposed drift | Applied drift | Violations (instances) |
|---|---:|---:|---:|---:|---:|---:|---:|
| keyword | 0.818 | 0.584 | 0.800 | 0.803 | 0.00 | 0.00 | 0 |
| dense | 0.932 | 0.625 | 0.904 | 0.890 | 0.00 | 0.00 | 0 |
| hybrid | 0.955 | 0.618 | 0.871 | 0.889 | 0.00 | 0.00 | 0 |
| rewrite_hybrid | 0.886 | 0.561 | 0.866 | 0.845 | 0.27 | 0.27 | 25 |
| semantic_hybrid | 0.977 | 0.655 | 0.941 | 0.981 | 0.27 | 0.00 | 0 |
| hybrid_eligibility | 0.955 | 0.618 | 0.879 | 0.901 | 0.00 | 0.00 | 0 |
| fusion_unrestricted | 1.000 | 0.661 | 0.917 | 0.933 | 0.27 | 0.27 | 25 |
| semantic_no_eligibility | 0.977 | 0.655 | 0.933 | 0.970 | 0.27 | 0.00 | 0 |

Acceptance (pre-registered vs hybrid): nDCG delta +0.070
(gate >= 0.03), Hit@5 gate True, zero
observed violations within supported patterns
True — PASSED. **Dense is the strongest ordinary
baseline** (nDCG@10 0.904, above hybrid's 0.871);
semantic_hybrid's delta against dense is
+0.037, reported here rather than
buried behind the weaker comparator.

### Independence audit — read before quoting offline numbers

- The augmenter receives **query text only**: no gold IDs, question
  kind, scenario slug, or qrels (enforced by signature test).
- **But** the offline stub's `FRAME_MAP` is curated domain knowledge:
  28 hand-written lay-phrase -> technical-term mappings overlapping the
  benchmark's scenario paraphrases and document vocabulary. Offline
  semantic numbers therefore measure curated expansion + validation +
  fusion — like a deployment synonym dictionary — **not** a model
  discovering meaning unaided, and not independent generalization.
- Dev/held-out is a **question-level** split only: dev touches 9
  scenario families, held-out 21, 8 shared. Held-out is **not**
  scenario-disjoint.
- Scenario-level diagnostic (10 variants per scenario collapsed to
  one before grading, 44 answerable):

| Condition | Scenario Hit@5 | Scenario nDCG@10 | Scenario MRR |
|---|---:|---:|---:|
| keyword | 0.818 | 0.810 | 0.807 |
| dense | 0.955 | 0.938 | 0.932 |
| hybrid | 0.977 | 0.919 | 0.898 |
| rewrite_hybrid | 1.000 | 0.992 | 0.989 |
| semantic_hybrid | 1.000 | 0.992 | 0.989 |
| hybrid_eligibility | 0.977 | 0.927 | 0.909 |
| fusion_unrestricted | 1.000 | 0.983 | 0.977 |
| semantic_no_eligibility | 1.000 | 0.983 | 0.977 |

  Note rewrite_hybrid ties semantic_hybrid at scenario level: curated
  frame terms nail the scenario; what unrestricted rewriting loses is
  variant-level specificity (codes, exclusions), which is exactly
  what the validator protects.

### Live model subset (separate from offline benchmark)

Preselected stratified subset frozen before any live response: first
two questions of each kind (exact, everyday/natural, paraphrase,
negation, multi-constraint, unanswerable) = 12 questions, 10
answerable. One Gemini (gemini-3.5-flash-lite) rewrite call per
answerable question, the **same raw proposal reused** for
rewrite_hybrid and semantic_hybrid; unanswerable refused by scope
screen with 0 calls (abstention 2/2). No tuning, swapping, or
dropping after responses. Raw proposals, decisions, and effective
queries are saved in `live_results.json`. Small n — a behavior check,
not a generalization estimate. Live results will vary by run.

| Condition (live subset, 10 answerable) | Hit@5 | Recall@5 | nDCG@10 | MRR | Proposed drift | Applied drift | Violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| keyword | 0.700 | 0.550 | 0.700 | 0.700 | 0.00 | 0.00 | 0 |
| dense | 0.800 | 0.600 | 0.794 | 0.800 | 0.00 | 0.00 | 0 |
| hybrid | 0.700 | 0.550 | 0.713 | 0.713 | 0.00 | 0.00 | 0 |
| rewrite_hybrid | 0.900 | 0.600 | 0.800 | 0.836 | 0.17 | 0.17 | 3 |
| semantic_hybrid | 1.000 | 0.610 | 0.845 | 0.845 | 0.17 | 0.00 | 0 |

Validator decisions on the 10 live proposals: 8 accepted, 2 repaired
(both negation questions, where the rewrite dropped the exclusion),
0 fallback. Proposed drift 0.17 (2/12) became applied drift 0.00 with
zero observed violations within supported patterns. Disclosure: first
live scoring exposed an eligibility bug (mere "Wi-Fi" mention blocked
network documents; semantic Hit@5 0.800 / nDCG 0.645); after fixing
the pattern to require exclusion context, the **same saved raw
proposals** were rescored with no new model calls and no selection
change, giving the table above.

### Validator decisions

Every proposal is inspectable: raw proposal, decision, and effective
query are recorded. Decisions: `accepted` (passed as-is), `repaired`
(lost constraints re-attached and the repaired text **revalidated**
clean), `fallback_original` (repair could not revalidate — e.g. a
changed identifier or number leaves a contradiction appending cannot
fix — so the unsupported proposal is discarded and the original query
is searched). Eligibility is tri-state: compatible (positive
evidence), incompatible (contradiction, removed), **unknown — which
is not compatible**: unknown documents keep their retrieval score and
are never promoted or reported as eligible. "Zero violations" means
zero *observed* violations within the supported lexical patterns
(identifiers, numbers, quoted text, exclusion targets), not a proof
of meaning preservation in general.

## Limitations

- All documents and questions are fictional and generated from
  templates in `data.py`. Gold labels are known by construction.
  This measures retrieval mechanics, not real-world help-center quality.
- The offline augmenter is a deterministic curated frame-expansion
  stub (see Independence audit), so benchmark results are
  reproducible without a model but are not unaided-model evidence.
  The live Gemini subset is the unaided check; it is small (10
  answerable) and will vary by run.
- Embedding model is BAAI/bge-small-en-v1.5 via fastembed (ONNX,
  ~65 MB) — chosen for CPU feasibility. Larger embedders
  (embeddinggemma-300m, Qwen3-Embedding-0.6B) were not run here.
- The constraint checker is lexical within supported patterns:
  identifiers, numbers, quoted text, and exclusion targets. It cannot
  detect a rewrite that preserves every supported token but changes
  meaning another way. Zero observed violations is scoped to those
  patterns.
- Unanswerable handling is a scope screen for known out-of-scope
  shapes, not a general relevance threshold.

## License

MIT
