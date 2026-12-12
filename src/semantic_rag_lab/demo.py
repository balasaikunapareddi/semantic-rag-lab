"""Demo: John's laptop, five ways of searching for the same answer."""

from __future__ import annotations

import os
import sys

from .augment import GeminiAugmenter, StubAugmenter
from .data import JOHN_QUESTION, build_documents
from .embedders import FastEmbedEmbedder
from .models import Question
from .prompts import ANSWER_SYSTEM_PROMPT
from .retrieval import CONDITIONS, Retriever


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    live = "--live" in argv
    docs = build_documents()
    embedder = FastEmbedEmbedder()
    augmenter = GeminiAugmenter() if live else StubAugmenter()
    retriever = Retriever(docs, embedder, augmenter=augmenter)
    by_id = {d.doc_id: d for d in docs}
    question = Question(question_id="DEMO", text=JOHN_QUESTION,
                        kind="paraphrase", gold_doc_ids=())

    print("John's laptop connects at work but not at home.")
    print(f"Question: {JOHN_QUESTION}\n")
    top_hits = {}
    for condition in CONDITIONS:
        result = retriever.search(question, condition, top_k=3)
        print(f"[{condition}] drifted={result.drifted} "
              f"violations={result.constraint_violations}")
        for hit in result.hits:
            doc = by_id[hit.doc_id]
            print(f"  {hit.rank}. {hit.doc_id} {doc.title}")
        top_hits[condition] = result.hits[0].doc_id if result.hits else None
        print()

    if live:
        # Grounded answer from the semantic condition's evidence only.
        result = retriever.search(question, "semantic_hybrid", top_k=3)
        evidence = "\n\n".join(
            f"[{h.doc_id}] {by_id[h.doc_id].title}\n{by_id[h.doc_id].body}"
            for h in result.hits)
        import litellm

        litellm.drop_params = True

        resp = litellm.completion(
            model="gemini/gemini-3.5-flash-lite",
            messages=[
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                {"role": "user",
                 "content": f"Question: {JOHN_QUESTION}\n\nArticles:\n{evidence}"},
            ],
            temperature=0,
        )
        print("Live Gemini answer (grounded in retrieved articles):")
        print(resp.choices[0].message.content.strip())
        if not os.environ.get("GEMINI_API_KEY"):
            print("(no key?)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
