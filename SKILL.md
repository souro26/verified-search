---
name: agensi-verified-search
description: Multi-engine live web research with primary-source scraping and atomic claim-to-source grounding verification to eliminate hallucinations.
---

# Agensi Verified Deep Search

Execute multi-source web research with primary-page scraping and deterministic Python citation verification so every factual claim and number is grounded in retrieved sources.

## Required Workflow

1. **Cost-Bounded Multi-Engine Retrieval**
   - Quote and run search across multiple backends using `quote_tool` -> `run_tool`:
     - `bravesearch.web.search.context` ($0.0065/call)
     - `exa.web.answer` ($0.0065/call)
     - `perplexity.web.answer.low` ($0.026/call, optional deep synthesis)
   - Keep total search + scrape spend under the user's cap (recommended `$0.05` per research run).

2. **Primary-Source Scraping (Never Trust Snippets Alone)**
   - Deduplicate retrieved URLs and scrape top primary pages using `scrapegraphai.web.scrape` ($0.0052/call).

3. **Run Atomic Claim Grounding Verification**
   - Save retrieved source JSON (`[{"url": "...", "text": "..."}]`) and your draft synthesis, then run:
   ```bash
   python -m agensi_verified_search.cli verify --sources sources.json --draft draft.txt
   ```
   - Strip or explicitly mark any claim tagged `UNSUPPORTED` or `CONTRADICTED` before presenting the final answer, and include the overall Grounding Score (%).
