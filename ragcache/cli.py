from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os

from .compaction import WORKERS
from .configuration import open_cache
from .demo import run_demo


def main() -> None:
    parser = argparse.ArgumentParser(description="RAGCache command-line interface")
    parser.add_argument("--config", help="JSON configuration; paths are relative to this file")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Small fixture corpus; no RISE or production data")
    demo.add_argument("--directory", default="runs/demo")
    demo.add_argument("--live", action="store_true", help="Use real models; the RAG fallback remains a fixture")
    demo.add_argument("--base-url", default="http://127.0.0.1:18081")
    query = commands.add_parser("query")
    query.add_argument("question")
    query.add_argument("--request-id", help="Reuse this ID to resume a query")
    put = commands.add_parser("put")
    put.add_argument("question")
    put.add_argument("--answer")
    put.add_argument("--evidence", nargs="+", required=True)
    put.add_argument("--rag-tokens", type=int)
    put.add_argument("--id")
    compact = commands.add_parser("compact")
    compact.add_argument("--mode", choices=("node", "one-hop"), default="one-hop")
    compact.add_argument("--workers", type=int, choices=(WORKERS,), default=WORKERS)
    compact.add_argument("--run-id", help="Reuse to resume the same compaction")
    compact.add_argument("--retry-failed", action="store_true", help="Explicitly grant failed tasks one new initial+3 retry window")
    commands.add_parser("stats")
    args = parser.parse_args()
    if args.command == "demo":
        key = os.environ.get("RAGCACHE_API_KEY", "")
        if args.live and not key:
            parser.error("Set RAGCACHE_API_KEY for --live")
        result = run_demo(args.directory, live=args.live, api_key=key, base_url=args.base_url)
    else:
        if not args.config:
            parser.error("--config is required")
        cache, rag = open_cache(args.config, require_key=args.command != "stats", read_only=args.command == "stats")
        try:
            if args.command == "query":
                result = asdict(cache.query(args.question, rag, request_id=args.request_id))
            elif args.command == "put":
                result = asdict(cache.put(args.question, args.answer, args.evidence, args.rag_tokens, entry_id=args.id))
            elif args.command == "compact":
                result = asdict(cache.compact(expand=args.mode == "one-hop", workers=args.workers, run_id=args.run_id, retry_failed=args.retry_failed))
            else:
                stats = cache.stats()
                result = {name: stats[name] for name in ("entries", "recent_query_count", "mean_pages")}
            if args.command in ("query", "compact"):
                metrics = result["metrics"]
                result["metrics"] = {key: metrics[key] for key in ("end_to_end_tokens", "end_to_end_seconds")}
        finally:
            cache.store.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
