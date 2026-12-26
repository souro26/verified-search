# Agensi Verified Deep Search

Multi-engine live web research (`Brave Search`, `Exa`, `Perplexity`, `ScrapeGraphAI`) with SSRF protection, scraped-page prompt-injection sanitization, and Perplexity-style sentence-level claim grounding.

## Requirements
- **Python 3.10+** (standard library only — zero `pip install` needed, zero external API keys needed)

---

## Step-by-Step: How to Test It Locally

### 1. Clone and Run the Adversarial Security & Grounding Suite (~1 second)
```bash
git clone https://github.com/souro26/verified-search.git
cd verified-search
python -m unittest discover -s tests -v
```
**What this proves:** Runs **9 adversarial tests** covering SSRF blocking (`169.254.169.254`, `127.0.0.1`, `file://`, `javascript:`), scraped-page prompt-injection redaction, entity-number swap hallucinations, compound comparisons, bullet/numbered lists, and raw Agensi `run_tool` ingestion. Expected output: `Ran 9 tests ... OK`.

---

### 2. Verify a Draft Against Scraped Sources or Raw Agensi `run_tool` Outputs
```bash
python -m agensi_verified_search.cli verify --sources sources.json --draft draft.txt
```
**What this does:**
1. **SSRF & URL Canonicalization (`sources.py`):** Blocks private/metadata/local URLs, strips tracking params (`utm_*`, `fbclid`, `gclid`), and deduplicates across search engines.
2. **Prompt-Injection Sanitization (`sources.py`):** Redacts hidden injection directives scraped from web pages before the LLM reads them.
3. **Sentence-Level Grounding (`grounding.py`):** Splits drafts (including bulleted/numbered lists and compound comparisons) into atomic claims, binds capitalized entities + normalized numbers (`$4.3M` ↔ `4.3 million`) + polarity to the **same source sentence**, tags `VERIFIED` / `CONTRADICTED` / `UNSUPPORTED`, and outputs a `0–100%` Grounding Score plus a stripped `verified_brief` with inline citations.
