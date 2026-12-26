"""Perplexity-style sentence-local claim grounding with entity & numeric binding."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from agensi_verified_search.sources import SourceDocument

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of",
    "and", "or", "in", "on", "at", "for", "with", "by", "from", "that", "this",
    "it", "as", "its", "their", "they", "has", "have", "had", "per",
}

NUMBER_RE = re.compile(r"\$?\d+(?:[.,]\d+)?(?:\s*(?:million|billion|thousand|[kmbKMB]))?%?")
NEGATION_WORDS = {"not", "never", "no", "none", "neither", "cannot", "cant", "won't", "doesn't", "didn't"}
ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b")


MD_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+(?:\*\*[^*]+:\*\*\s*)?|^\s*\*\*[^*]+:\*\*\s*")
COMPOUND_SPLIT_RE = re.compile(r"(?<!^\d\.)(?<=[.!?])\s+|;\s+|,\s+(?:while|whereas)\s+|\n+", re.IGNORECASE)
PRICE_RE = re.compile(r"\$(?!0(?:\.0+)?\b)\d+(?:[.,]\d+)?|\b[1-9]\d*(?:\.\d+)?%|\b[1-9]\d*\s+cents\b", re.I)


def split_claims(draft_text: str) -> list[str]:
    """Split draft synthesis into atomic claims, stripping bullet/bold-label prefixes."""
    lines = [re.sub(r"^\s*(?:[-*+]|\d+\.)\s+", "", ln) for ln in draft_text.strip().splitlines()]
    raw = COMPOUND_SPLIT_RE.split("\n".join(lines))
    cleaned = [MD_BULLET_PREFIX_RE.sub("", c).strip() for c in raw]
    return [c for c in cleaned if len(c) >= 12]


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out: set[str] = set()
    for w in words:
        if w in STOPWORDS or len(w) <= 1:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            out.add(w[:-1])
        else:
            out.add(w)
    return out


def _extract_entities(text: str) -> set[str]:
    stripped = MD_BULLET_PREFIX_RE.sub("", text)
    words = ENTITY_RE.findall(stripped)
    # Ignore the very first capitalized word of a sentence (often a generic noun/verb)
    first_word = stripped.split()[0] if stripped.split() else ""
    return {
        e.lower()
        for e in words
        if e.lower() not in STOPWORDS and e != first_word
    }


def _normalize_num_token(raw: str) -> str:
    s = raw.strip().lower().lstrip("$").rstrip("%").replace(",", "")
    s = re.sub(r"\s+", "", s)
    s = s.replace("million", "m").replace("billion", "b").replace("thousand", "k")
    return s


def _extract_numbers(text: str) -> set[str]:
    out: set[str] = set()
    for m in NUMBER_RE.findall(text):
        norm = _normalize_num_token(m)
        if norm:
            out.add(norm)
            if norm.endswith(("m", "b", "k")):
                out.add(norm[:-1])
    return out


@dataclass
class ClaimVerdict:
    """Verification verdict for a single atomic claim."""

    claim: str
    status: str  # VERIFIED | CONTRADICTED | UNSUPPORTED
    confidence: float
    matched_url: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim,
            "status": self.status,
            "confidence": round(self.confidence, 3),
            "matched_url": self.matched_url,
            "reason": self.reason,
        }


def _best_matching_sentence(claim_tokens: set[str], src_text: str) -> tuple[str, float]:
    """Return (best_sentence, overlap_score) inside src_text."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", src_text)
    best_sent = ""
    best_ov = 0.0
    for sent in sentences:
        st = _tokenize(sent)
        if not st:
            continue
        ov = len(claim_tokens & st) / max(1, len(claim_tokens))
        if ov > best_ov:
            best_ov = ov
            best_sent = sent
    return best_sent, best_ov


def verify_claim(claim: str, sources: list[SourceDocument]) -> ClaimVerdict:
    """Verify claim at sentence-local granularity (entity + number + polarity in same sentence)."""
    claim_tokens = _tokenize(claim)
    claim_nums = _extract_numbers(claim)
    claim_entities = _extract_entities(claim)
    claim_neg = bool(_tokenize(claim) & NEGATION_WORDS)

    if not claim_tokens or not sources:
        return ClaimVerdict(claim, "UNSUPPORTED", 0.0, None, "No tokens or sources available")

    best_verified: ClaimVerdict | None = None
    best_contradiction: ClaimVerdict | None = None
    best_partial_score = 0.0

    for src in sources:
        best_sent, sent_ov = _best_matching_sentence(claim_tokens, src.text)
        if sent_ov > best_partial_score:
            best_partial_score = sent_ov
        if sent_ov < 0.45:
            continue

        # Entity binding: capitalized entities in claim must appear in the same matched sentence
        sent_tokens = _tokenize(best_sent)
        if claim_entities and not claim_entities.issubset(sent_tokens):
            continue

        # Sentence-local numeric binding (prevents cross-company number swapping!)
        sent_nums = _extract_numbers(best_sent)
        if claim_nums and not claim_nums.issubset(sent_nums):
            missing = sorted(claim_nums - sent_nums)
            if best_contradiction is None or sent_ov > best_contradiction.confidence:
                best_contradiction = ClaimVerdict(
                    claim=claim,
                    status="CONTRADICTED",
                    confidence=sent_ov,
                    matched_url=src.url,
                    reason=f"Sentence-local numeric mismatch: {missing} not in matched sentence of {src.url}",
                )
            continue

        # Free-vs-paid price contradiction check
        claim_says_free = bool(re.search(r"\b(completely\s+free|for\s+free|free\s+for)\b", claim, re.I))
        if claim_says_free and PRICE_RE.search(best_sent):
            if best_contradiction is None or sent_ov > best_contradiction.confidence:
                best_contradiction = ClaimVerdict(
                    claim=claim,
                    status="CONTRADICTED",
                    confidence=sent_ov,
                    matched_url=src.url,
                    reason="Claim states free but matched source sentence lists a non-zero price",
                )
            continue

        sent_neg = bool(sent_tokens & NEGATION_WORDS)
        if claim_neg != sent_neg and sent_ov >= 0.45 and not claim_nums:
            if best_contradiction is None or sent_ov > best_contradiction.confidence:
                best_contradiction = ClaimVerdict(
                    claim=claim,
                    status="CONTRADICTED",
                    confidence=sent_ov,
                    matched_url=src.url,
                    reason="Polarity/negation differs from matched source sentence",
                )
            continue

        if best_verified is None or sent_ov > best_verified.confidence:
            best_verified = ClaimVerdict(
                claim=claim,
                status="VERIFIED",
                confidence=sent_ov,
                matched_url=src.url,
                reason="Sentence-level lexical, entity, and numeric evidence matched",
            )

    if best_verified is not None:
        return best_verified
    if best_contradiction is not None:
        return best_contradiction
    return ClaimVerdict(claim, "UNSUPPORTED", best_partial_score, None, "No sentence-level match in scraped sources")


def verify_draft(draft_text: str, sources: list[SourceDocument]) -> dict[str, Any]:
    """Verify all atomic claims in a draft and compute an overall Grounding Score."""
    claims = split_claims(draft_text)
    verdicts = [verify_claim(c, sources) for c in claims]
    verified_count = sum(1 for v in verdicts if v.status == "VERIFIED")
    grounding_pct = round((verified_count / len(verdicts)) * 100.0, 1) if verdicts else 0.0
    clean_sentences = [
        f"{v.claim} [{v.matched_url}]" for v in verdicts if v.status == "VERIFIED"
    ]

    return {
        "grounding_score_pct": grounding_pct,
        "total_claims": len(verdicts),
        "verified_claims": verified_count,
        "contradicted_claims": sum(1 for v in verdicts if v.status == "CONTRADICTED"),
        "unsupported_claims": sum(1 for v in verdicts if v.status == "UNSUPPORTED"),
        "redacted_injections": sum(s.redacted_injections for s in sources),
        "verdicts": [v.to_dict() for v in verdicts],
        "verified_brief": " ".join(clean_sentences),
    }
