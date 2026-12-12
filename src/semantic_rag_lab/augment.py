"""Query augmentation: stub (offline, reproducible) and live Gemini.

INDEPENDENCE AUDIT (what the augmenter can and cannot see):
- Input is the query TEXT ONLY. No gold doc IDs, no question kind, no
  scenario slug, no qrels are passed in or imported here.
- BUT the offline stub's FRAME_MAP below is curated domain knowledge:
  hand-written lay-phrase -> technical-term mappings that overlap the
  benchmark's scenario paraphrases and document vocabulary. It encodes
  knowledge of what the right article talks about, the way a real
  deployment's synonym dictionary / query-expansion rules would. So
  offline semantic_hybrid numbers measure "curated expansion +
  validation + fusion", NOT a model discovering meaning unaided, and
  must not be read as independent generalization. The live Gemini
  subset (live_eval.py) is the unaided-model check.
- Dev and held-out questions also share scenario families (see
  data.py / cli.py): held-out is held out at question level, not at
  scenario level. A scenario-level diagnostic deduplicating document
  variants is reported alongside headline metrics.

Two modes, deliberately different in mechanism:
- unrestricted rewrite: the rewrite REPLACES the original query.
  Whatever the rewrite drops — an error code, a "not" — is gone.
- meaning-preserving: the SAME proposal is validated/repaired (or
  discarded as unsupported) and fused with the retained original.
"""

from __future__ import annotations

import os
import re

from .constraints import check_drift, repair
from .models import Augmentation
from .prompts import AUGMENT_SYSTEM_PROMPT, REWRITE_SYSTEM_PROMPT

# Lay phrase -> technical frame terms a help-center article would use.
FRAME_MAP: list[tuple[str, str]] = [
    ("connects fine at the office but at home", "vpn tunnel remote access residential broadband gateway"),
    ("cannot reach anything internal", "vpn tunnel internal resources gateway unreachable"),
    ("approve the phone prompt", "mfa authentication approval session token"),
    ("asks me to sign in again", "authentication loop sign-in re-prompt"),
    ("internet keeps cutting out", "wireless association drops roaming access point"),
    ("internal pages say server not found", "dns resolution internal hostnames suffix"),
    ("new emails stopped arriving", "mailbox synchronization cached mode ost"),
    ("bounces back", "attachment rejected mail gateway size limit"),
    ("link they email me says expired", "password reset token expired lifetime"),
    ("account is locked", "account lockout threshold stale credentials"),
    ("dead by morning", "battery drain lid closed sleep wake timers"),
    ("sounds like a hair dryer", "fan noise thermal throttling heatsink"),
    ("second screen stays black", "external monitor dock displayport edid"),
    ("will not install", "managed application installation package deployment"),
    ("closes itself", "application crashes large files add-in conflict"),
    ("sit there waiting", "print jobs stuck queue spooler"),
    ("tap my badge", "badge release printing card reader enrollment"),
    ("new phone", "authenticator transfer new device enrollment totp"),
    ("weird email asking for my password", "phishing report suspicious message triage"),
    ("drive is full", "cloud storage quota exceeded version history"),
    ("making copies of itself", "sync conflicts conflict copies simultaneous edits"),
    ("nobody can hear me", "meeting audio microphone permission headset device"),
    ("video is nowhere", "meeting recording missing retention processing"),
    ("painfully slow at home", "vpn throughput mtu fragmentation packet loss"),
    ("sits on the logo screen", "boot stuck uefi bootloader startup repair"),
    ("searching never finds", "search index corruption archive indexing"),
    ("not a wi-fi password problem", "not wireless credentials vpn tunnel"),
    ("not a phone problem", "not mobile mailbox synchronization"),
]


def frame_terms(query: str) -> tuple[str, ...]:
    low = query.lower()
    terms: list[str] = []
    for phrase, expansion in FRAME_MAP:
        if phrase in low:
            terms.extend(expansion.split())
    return tuple(dict.fromkeys(terms))


class StubAugmenter:
    """Deterministic offline augmenter. No network, reproducible."""

    def rewrite(self, query: str) -> Augmentation:
        terms = frame_terms(query)
        # A rewrite built from the frame alone: fluent, but anything
        # not in the frame (codes, numbers, exclusions) is dropped.
        rewritten = " ".join(terms) if terms else query
        drifted, reasons = check_drift(query, rewritten)
        return Augmentation(original=query, augmented=rewritten,
                            raw_proposal=rewritten, decision="unvalidated",
                            expansion_terms=terms, drifted=drifted,
                            drift_reasons=reasons)

    def augment(self, query: str) -> Augmentation:
        terms = frame_terms(query)
        enriched = query + (" | " + " ".join(terms) if terms else "")
        result = repair(query, enriched)
        return result.model_copy(update={"expansion_terms": terms})


class GeminiAugmenter:
    """Live augmenter: gemini-3.5-flash-lite via LiteLLM, env key only."""

    model = "gemini/gemini-3.5-flash-lite"

    def __init__(self) -> None:
        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError(
                "GEMINI_API_KEY is not set; live mode needs it in the "
                "environment. Offline stub mode needs no key.")

    def _call(self, system: str, query: str) -> str:
        import litellm

        litellm.drop_params = True

        resp = litellm.completion(
            model=self.model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": query}],
            temperature=0,
        )
        return resp.choices[0].message.content.strip()

    def rewrite(self, query: str) -> Augmentation:
        rewritten = self._call(REWRITE_SYSTEM_PROMPT, query)
        drifted, reasons = check_drift(query, rewritten)
        return Augmentation(original=query, augmented=rewritten,
                            raw_proposal=rewritten, decision="unvalidated",
                            drifted=drifted, drift_reasons=reasons)

    def augment(self, query: str) -> Augmentation:
        enriched = self._call(AUGMENT_SYSTEM_PROMPT, query)
        # Even with a careful prompt, the deterministic checker decides.
        return repair(query, enriched)


def strip_code_fence(text: str) -> str:
    return re.sub(r"^```.*?\n|```$", "", text.strip(), flags=re.S).strip()
