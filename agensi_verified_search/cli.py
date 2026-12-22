"""CLI for Agensi Verified Deep Search."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agensi_verified_search.grounding import verify_draft
from agensi_verified_search.sources import deduplicate_sources, ingest_agensi_tool_outputs


def main() -> int:
    parser = argparse.ArgumentParser(description="Agensi Verified Deep Search CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("verify", help="Verify draft claims against scraped primary sources")
    v.add_argument("--sources", required=True, help="JSON file of [{url, text, engine}] or raw Agensi run_tool outputs")
    v.add_argument("--draft", required=True, help="Draft synthesis text file")

    args = parser.parse_args()
    try:
        raw_sources = json.loads(Path(args.sources).read_text(encoding="utf-8"))
        draft_text = Path(args.draft).read_text(encoding="utf-8")
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, indent=2))
        return 1

    if not isinstance(raw_sources, list):
        print(json.dumps({"status": "error", "message": "--sources JSON must be a list"}, indent=2))
        return 1

    if any(isinstance(x, dict) and ("raw" in x or "tool_id" in x or "status" in x) for x in raw_sources):
        raw_sources = ingest_agensi_tool_outputs(raw_sources)

    docs = deduplicate_sources(raw_sources)
    report = verify_draft(draft_text, docs)
    report["canonical_sources_count"] = len(docs)
    print(json.dumps(report, indent=2))
    return 0 if report["contradicted_claims"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
