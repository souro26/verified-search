# Agensi Verified Deep Search

Multi-engine live web research with primary-source scraping and deterministic atomic claim-to-source grounding verification.

## Features
- **URL Canonicalizer & Deduplicator (`agensi_verified_search/sources.py`)**: Strips tracking parameters (`utm_*`, `fbclid`, `gclid`), normalizes hosts/paths, and merges duplicate results across Brave Search, Exa, Perplexity, and ScrapeGraphAI.
- **Atomic Claim Grounding Verifier (`agensi_verified_search/grounding.py`)**: Breaks synthesized drafts into atomic claims, verifies lexical + numeric/date evidence against scraped primary sources, flags `CONTRADICTED` / `UNSUPPORTED` claims, and outputs a `0–100%` Grounding Score + stripped `verified_brief`.

## Usage
```bash
python -m unittest discover -s tests -v
python -m agensi_verified_search.cli verify --sources sources.json --draft draft.txt
```
