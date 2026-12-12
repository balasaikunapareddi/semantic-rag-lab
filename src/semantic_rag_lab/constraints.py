"""Constraint extraction, drift detection, repair, and fallback.

The deterministic core of meaning-preserving augmentation: whatever a
model (or stub) proposes, the identifiers, numbers, exclusions, and
quoted strings from the original question must survive, and the proposal
must not introduce contradictory identifiers or numbers. Similarity
cannot override a failed check.

Supported patterns (the honest scope of "zero violations" claims):
identifier-like tokens (VPN-1003), standalone numbers, quoted strings,
and negation/exclusion phrases whose target terms must remain inside an
exclusion phrase. This is lexical validation within those patterns; it
cannot detect a rewrite that preserves every supported token but changes
meaning in some other way.

Decision flow for every proposal, fully inspectable on the returned
Augmentation record (raw_proposal / decision / effective_query):
  accepted           proposal passed validation as-is
  repaired           drift found, lost constraints re-attached, and the
                     repaired text REVALIDATED clean before use
  fallback_original  repair could not revalidate (e.g. the proposal
                     changed an identifier, so appending the original
                     would leave a contradiction in the query); the
                     unsupported proposal is discarded and the original
                     query is searched instead
"""

from __future__ import annotations

import re

from .models import Augmentation, Constraints

_IDENTIFIER = re.compile(r"\b[A-Za-z]{2,}-?\d{2,}\b")
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")
_QUOTED = re.compile(r'"([^"]+)"')
_EXCLUSION = re.compile(
    r"\b(not|no|never|without|exclude|excluding|don'?t|doesn'?t|isn'?t|"
    r"aren'?t|cannot|can'?t|won'?t)\b[^,.;]*", re.IGNORECASE)
_STOP = {
    "a", "an", "the", "it", "is", "are", "was", "were", "i", "my", "me",
    "we", "you", "this", "that", "there", "anything", "something", "any",
    "do", "does", "did", "have", "has", "had", "to", "of", "on", "in",
    "at", "for", "with", "and", "or", "but", "so", "just", "really",
}


def extract_constraints(text: str) -> Constraints:
    identifiers = tuple(dict.fromkeys(m.upper() for m in _IDENTIFIER.findall(text)))
    id_numbers = {re.sub(r"\D", "", i) for i in identifiers}
    numbers = tuple(dict.fromkeys(
        n for n in _NUMBER.findall(text) if n not in id_numbers))
    exclusions = tuple(dict.fromkeys(
        m.group(0).strip().lower() for m in _EXCLUSION.finditer(text)))
    quoted = tuple(dict.fromkeys(_QUOTED.findall(text)))
    return Constraints(identifiers=identifiers, numbers=numbers,
                       exclusions=exclusions, quoted=quoted)


def _exclusion_targets(text: str) -> list[set[str]]:
    """Content terms inside each exclusion phrase in ``text``."""
    out = []
    for m in _EXCLUSION.finditer(text.lower()):
        words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", m.group(0))
        out.append({w for w in words[1:] if w not in _STOP})
    return out


def check_drift(original: str, augmented: str) -> tuple[bool, tuple[str, ...]]:
    """Return (drifted, reasons).

    Drift = a supported constraint was lost, OR the proposal introduced
    a contradictory identifier/number, OR an exclusion's target no
    longer sits inside an exclusion phrase (dropped exclusion or
    reversed role, e.g. "not Wi-Fi, it's the VPN" -> "not VPN").
    """
    c = extract_constraints(original)
    a = extract_constraints(augmented)
    low = augmented.lower()
    reasons: list[str] = []
    for ident in c.identifiers:
        if ident.lower() not in low:
            reasons.append(f"lost identifier {ident}")
    for ident in a.identifiers:
        if ident not in c.identifiers:
            reasons.append(f"changed/added identifier {ident}")
    for num in c.numbers:
        if not re.search(rf"\b{re.escape(num)}\b", augmented):
            reasons.append(f"lost number {num}")
    for num in a.numbers:
        if num not in c.numbers:
            reasons.append(f"changed/added number {num}")
    aug_targets = _exclusion_targets(augmented)
    for excl in c.exclusions:
        words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", excl)
        targets = {w for w in words[1:] if w not in _STOP}
        if not targets:
            word = words[0] if words else excl
            if not re.search(rf"\b{re.escape(word)}\b", low):
                reasons.append(f"lost exclusion '{excl}'")
        elif not any(targets & t for t in aug_targets):
            reasons.append(f"lost/reversed exclusion '{excl}'")
    for q in c.quoted:
        if q.lower() not in low:
            reasons.append(f"lost quoted text '{q}'")
    return (bool(reasons), tuple(reasons))


def _reason_code(reasons: tuple[str, ...]) -> str:
    if any("identifier" in r for r in reasons):
        return "IDENTIFIER_DRIFT"
    if any("number" in r for r in reasons):
        return "NUMERIC_DRIFT"
    if any("exclusion" in r for r in reasons):
        return "EXCLUSION_DRIFT"
    return "ENTITY_ROLE_DRIFT"


def repair(original: str, augmented: str) -> Augmentation:
    """Validate a proposal; repair if possible, else fall back.

    Repair re-attaches lost constraints verbatim and then REVALIDATES
    the repaired text with the full drift check. If revalidation still
    fails (the proposal contains a contradiction appending cannot fix,
    such as a changed identifier or number), the proposal is
    unsupported: it is discarded and the original query is the
    effective query. Raw proposal, decision, and effective query are
    all recorded on the returned record.
    """
    drifted, reasons = check_drift(original, augmented)
    if not drifted:
        return Augmentation(original=original, augmented=augmented,
                            raw_proposal=augmented, decision="accepted")
    c = extract_constraints(original)
    suffix_parts = list(c.identifiers) + list(c.numbers) + list(c.exclusions)
    repaired_text = augmented.rstrip() + " | constraints: " + "; ".join(suffix_parts)
    still, _still_reasons = check_drift(original, repaired_text)
    if not still:
        return Augmentation(
            original=original, augmented=repaired_text,
            raw_proposal=augmented, decision="repaired",
            drifted=True, drift_reasons=reasons, repaired=True,
            fallback_reason=_reason_code(reasons))
    return Augmentation(
        original=original, augmented=original,
        raw_proposal=augmented, decision="fallback_original",
        drifted=True, drift_reasons=reasons, repaired=False,
        fallback_reason=_reason_code(reasons))
