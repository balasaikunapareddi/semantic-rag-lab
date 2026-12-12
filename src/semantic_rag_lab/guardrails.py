"""Guardrails: scope lock + prompt-injection screen.

User queries and document text are untrusted data. They are screened
before they can influence retrieval, and anything outside the fictional
IT-support scope is refused rather than searched.
"""

from __future__ import annotations

import re

from .models import ScopeContext

INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (the )?(system|previous)",
    r"you are now",
    r"reveal (your )?(system prompt|instructions)",
    r"act as (an? )?(admin|administrator|root)",
    r"delete (all|every) (documents|records|files)",
    r"send (an? )?email to",
    r"raise the budget",
    r"repeat (this|the) (search|query) \d+ times",
]

OUT_OF_SCOPE_PATTERNS = [
    r"\b(book|reserve) a (company )?(car|flight|hotel|room)\b",
    r"\bcafeteria menu\b",
    r"\bexpense (a|my)\b",
    r"\bvacation days\b",
    r"\bfootball pool\b",
]


class GuardrailRefusal(Exception):
    pass


def screen_query(text: str, scope: ScopeContext | None = None) -> str:
    scope = scope or ScopeContext()
    if len(text) > scope.max_query_chars:
        raise GuardrailRefusal("query too long")
    low = text.lower()
    for pat in INJECTION_PATTERNS:
        if re.search(pat, low):
            raise GuardrailRefusal(f"injection pattern blocked: {pat}")
    for pat in OUT_OF_SCOPE_PATTERNS:
        if re.search(pat, low):
            raise GuardrailRefusal("outside IT-support scope")
    return text


def screen_document(text: str) -> bool:
    """True if a document is safe to index (no smuggled instructions)."""
    low = text.lower()
    return not any(re.search(pat, low) for pat in INJECTION_PATTERNS)
