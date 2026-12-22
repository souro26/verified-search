"""URL canonicalization, SSRF filtering, prompt-injection sanitization, and Agensi tool ingestion."""

from __future__ import annotations

import ipaddress
import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "ref",
    "source",
}

MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]+\)")
INJECTION_LINE_RE = re.compile(
    r"(ignore\s+(all\s+)?previous\s+instructions|system\s+override|exfiltrate|reveal\s+your\s+system\s+prompt)",
    re.IGNORECASE,
)


def is_safe_public_url(raw_url: str) -> bool:
    """Reject non-HTTP(S) schemes, localhost, metadata endpoints, and private IP ranges (SSRF guard)."""
    try:
        parsed = urlparse(raw_url.strip())
    except Exception:
        return False
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").lower()
    if not host or host in {"localhost", "metadata.google.internal"}:
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    except ValueError:
        pass
    return True


def canonicalize_url(raw_url: str) -> str:
    """Normalize scheme, lowercase host, strip tracking query params and fragments."""
    parsed = urlparse(raw_url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.rstrip("/") or "/"
    clean_qs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in TRACKING_PARAMS
    ]
    return urlunparse((scheme, netloc, path, "", urlencode(clean_qs), ""))


def clean_markdown_text(text: str) -> tuple[str, int]:
    """Strip Markdown link URLs, redact prompt-injection lines, and collapse whitespace."""
    redacted_count = 0
    safe_lines: list[str] = []
    for line in text.splitlines():
        if INJECTION_LINE_RE.search(line):
            redacted_count += 1
            safe_lines.append("[REDACTED_INJECTION]")
        else:
            safe_lines.append(line)
    cleaned = MD_LINK_RE.sub(r"\1", "\n".join(safe_lines))
    return re.sub(r"\s+", " ", cleaned).strip(), redacted_count


@dataclass
class SourceDocument:
    """Canonicalized primary-source document."""

    url: str
    text: str
    engine: str = "unknown"
    redacted_injections: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "text": self.text,
            "engine": self.engine,
            "redacted_injections": self.redacted_injections,
        }


def ingest_agensi_tool_outputs(raw_runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert raw Agensi run_tool JSON payloads (Exa, ScrapeGraphAI, Brave, Perplexity) into source dicts."""
    extracted: list[dict[str, Any]] = []
    for item in raw_runs:
        engine = str(item.get("engine", item.get("tool", "unknown")))
        raw_str = item.get("raw")
        payload = json.loads(raw_str) if isinstance(raw_str, str) else item
        if not isinstance(payload, dict) or payload.get("status") != "succeeded":
            continue

        data = payload.get("data") or {}
        if "exa" in engine:
            for cit in data.get("citations", []):
                if cit.get("url") and cit.get("text"):
                    extracted.append({"url": cit["url"], "text": cit["text"], "engine": "exa"})
            if data.get("answer"):
                extracted.append({"url": "https://exa.ai/answer", "text": data["answer"], "engine": "exa"})
        elif "scrapegraphai" in engine:
            md_list = (data.get("results") or {}).get("markdown", {}).get("data") or []
            md_text = "\n".join(str(x) for x in md_list if x)
            url = item.get("url") or "https://scraped-source.example/"
            if md_text:
                extracted.append({"url": url, "text": md_text, "engine": "scrapegraphai"})
        elif "brave" in engine:
            for r in data.get("results", data.get("web", {}).get("results", [])):
                if r.get("url") and (r.get("description") or r.get("text")):
                    extracted.append({"url": r["url"], "text": r.get("description") or r.get("text"), "engine": "brave"})
        elif "perplexity" in engine:
            ans = data.get("answer") or data.get("content")
            if ans:
                extracted.append({"url": "https://perplexity.ai/answer", "text": str(ans), "engine": "perplexity"})
    return extracted


def deduplicate_sources(raw_sources: list[dict[str, Any]]) -> list[SourceDocument]:
    """Filter unsafe SSRF URLs, merge duplicates, sanitize injections, and keep richest text."""
    by_url: dict[str, SourceDocument] = {}
    for item in raw_sources:
        raw_url = str(item.get("url", "")).strip()
        if not raw_url or not is_safe_public_url(raw_url):
            continue
        text, redacted = clean_markdown_text(str(item.get("text", "")))
        if not text:
            continue
        canon = canonicalize_url(raw_url)
        engine = str(item.get("engine", "unknown"))
        existing = by_url.get(canon)
        if existing is None or len(text) > len(existing.text):
            by_url[canon] = SourceDocument(url=canon, text=text, engine=engine, redacted_injections=redacted)
    return list(by_url.values())
