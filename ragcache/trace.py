"""Append-only events, explicit API accounting and recoverable checkpoints.

Durations are active wall time. Parallel API durations are never presented as
elapsed wall time. Headers and credentials do not enter this module.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from threading import Lock
import time
from typing import Any, Iterator
from uuid import uuid4


@lru_cache(maxsize=1)
def implementation_signature() -> str:
    """A portable source fingerprint, computed once per process for recovery."""
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class Trace:
    def __init__(self, directory: str | Path | None = None):
        self.directory = Path(directory) if directory is not None else None
        self.events: list[dict] = []
        self._checkpoints: dict[str, dict] = {}
        self._lock = Lock()
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / "events.jsonl"
            if path.exists():
                # A killed process may leave only the final line incomplete.
                raw = path.read_bytes()
                valid = raw[:raw.rfind(b"\n") + 1]
                self.events = [json.loads(line) for line in valid.splitlines()]
                if valid != raw:
                    path.write_bytes(valid)

    def emit(self, event: str, **fields: Any) -> None:
        row = deepcopy({"event": event, "at": datetime.now(timezone.utc).isoformat(), **fields})
        with self._lock:
            self.events.append(row)
            if self.directory is not None:
                with (self.directory / "events.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

    @contextmanager
    def span(self, stage: str, **fields: Any) -> Iterator[None]:
        start = time.perf_counter()
        identity = {}
        if stage in ("cache_lookup_wall", "cache_finalize_wall"):
            identity = {"span_id": uuid4().hex}
            self.emit("span_start", stage=stage, **identity)
        try:
            yield
        finally:
            self.emit("span", stage=stage, seconds=time.perf_counter() - start, **identity, **fields)

    def load(self, name: str) -> dict | None:
        if self.directory is None:
            return deepcopy(self._checkpoints.get(name))
        path = self.directory / (name + ".json")
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def save(self, name: str, value: Any) -> None:
        self._checkpoints[name] = deepcopy(value)
        if self.directory is not None:
            atomic_json(self.directory / (name + ".json"), value)

    def start_request(self, stage: str, payload: dict, endpoint: str) -> str:
        call_id = uuid4().hex
        self.emit("api_start", call_id=call_id, stage=stage, endpoint=endpoint, request=payload)
        return call_id

    def summary(self) -> dict:
        with self._lock:
            events = list(self.events)
        starts = {e["call_id"]: e for e in events if e["event"] == "api_start"}
        responses = {e["call_id"]: e for e in events if e["event"] == "api_response"}
        decision_events = {e["call_id"]: e for e in events if e["event"] == "api_decision"}
        decisions = {k: e["accepted"] for k, e in decision_events.items()}
        stages: dict[str, dict] = {}
        accepted_unknown = False
        for call_id, event in starts.items():
            stage = stages.setdefault(event["stage"], {
                "requests": 0, "accepted_requests": 0, "known_input_tokens": 0,
                "known_output_tokens": 0, "known_total_tokens": 0,
                "accepted_known_total_tokens": 0, "discarded_known_total_tokens": 0,
                "unknown_usage_requests": 0, "unknown_total_tokens_requests": 0,
                "api_seconds_sum": 0.0,
            })
            stage["requests"] += 1
            response = responses.get(call_id, {})
            usage = response.get("response", {}).get("usage") or {}
            incoming = usage.get("prompt_tokens", usage.get("input_tokens"))
            outgoing = usage.get("completion_tokens", usage.get("output_tokens"))
            if "embedding" in event["stage"] and response:
                outgoing = 0  # Embeddings do not generate completion tokens.
            total = usage.get("total_tokens")
            if total is None and incoming is not None and outgoing is not None:
                total = incoming + outgoing
            stage["api_seconds_sum"] += response.get("seconds", decision_events.get(call_id, {}).get("seconds", 0.0))
            if incoming is None or outgoing is None or total is None:
                stage["unknown_usage_requests"] += 1
            if total is None:
                stage["unknown_total_tokens_requests"] += 1
            for field, value in (("input", incoming), ("output", outgoing), ("total", total)):
                if value is not None:
                    stage["known_" + field + "_tokens"] += value
            if decisions.get(call_id) is True:
                accepted_unknown |= total is None
                stage["accepted_requests"] += 1
                stage["accepted_known_total_tokens"] += total or 0
            elif decisions.get(call_id) is False:
                stage["discarded_known_total_tokens"] += total or 0
        durations: dict[str, float] = {}
        for event in events:
            if event["event"] == "span":
                key = event["stage"]
                durations[key] = durations.get(key, 0.0) + event["seconds"]
        # Aggregate-only backend usage is kept separate from actual HTTP calls.
        external = {e["stage"]: e["usage"] for e in events if e["event"] == "external_usage"}
        external_total = sum(u["total_tokens"] for u in external.values() if u.get("total_tokens") is not None)
        external_unknown = sum(u.get("total_tokens") is None for u in external.values())
        external_partial = sum(any(u.get(k) is None for k in ("input_tokens", "output_tokens", "total_tokens"))
                               for u in external.values())
        summary = {
            "api": stages, "external_usage": external, "stage_seconds_sum": durations,
            "known_total_tokens": sum(s["known_total_tokens"] for s in stages.values()) + external_total,
            "unknown_usage_requests": sum(s["unknown_usage_requests"] for s in stages.values()),
            "unknown_total_tokens_requests": sum(s["unknown_total_tokens_requests"] for s in stages.values()),
            "external_usage_partial_stages": external_partial,
            "external_total_tokens_unknown_stages": external_unknown,
            "accounting": "all_actual_requests_including_retries_v1",
        }
        # Count a successful model turn once. Keep retry costs in the raw trace.
        unknown = external_unknown or accepted_unknown
        summary["end_to_end_tokens"] = (None if unknown else external_total + sum(
            s["accepted_known_total_tokens"] for s in stages.values()))
        summary["end_to_end_seconds"] = durations.get("query_wall", durations.get("compact_wall"))
        if any(e["event"] == "query_start" for e in events):
            cache_stages = {name: value for name, value in stages.items()
                            if name in ("query_embedding", "cache_llm", "put_embedding")}
            cache = {field: sum(value[field] for value in cache_stages.values()) for field in (
                "requests", "known_input_tokens", "known_output_tokens", "known_total_tokens",
                "unknown_usage_requests", "unknown_total_tokens_requests")}
            cache["total_tokens"] = (cache["known_total_tokens"]
                                     if not cache["unknown_total_tokens_requests"] else None)
            lookup = durations.get("cache_lookup_wall")
            finalize = durations.get("cache_finalize_wall")
            started = {e["span_id"] for e in events if e["event"] == "span_start"
                       and e["stage"] in ("cache_lookup_wall", "cache_finalize_wall")}
            finished = {e["span_id"] for e in events if e["event"] == "span" and "span_id" in e}
            incomplete = len(started - finished)
            cache.update(lookup_seconds=lookup, finalize_seconds=finalize,
                         incomplete_timing_segments=incomplete,
                         known_total_seconds=(lookup or 0) + (finalize or 0),
                         total_seconds=(lookup + finalize
                                        if lookup is not None and finalize is not None and not incomplete else None),
                         timing_version="cache_active_spans_v1",
                         timing_scope="Lookup and finalization, including put; excludes RAG and pause time.")
            summary["cache"] = cache
        return summary
