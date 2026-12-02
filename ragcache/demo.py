"""A labeled fixture demo, deliberately independent of the real RISE backend."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from .documents import MemoryDocumentProvider
from .models import HTTPTransport, ModelClient, ModelConfig
from .service import RAGCache
from .store import CacheStore
from .trace import Trace
from .types import RAGAnswer


DOCUMENTS = {"atlas_launch": "Project Atlas launched on 12 March 2025.",
             "atlas_owner": "The owner of Project Atlas is Mei Chen."}


class FixtureRAG:
    """A fixed fixture answer, not a substitute for a RISE experiment."""

    def answer(self, question: str, *, trace: Trace) -> RAGAnswer:
        trace.emit("fixture_rag", question=question)
        return RAGAnswer("12 March 2025", ("atlas_launch",), {"total_tokens": 0, "backend": "fixture"})


class DemoTransport:
    """Deterministic fixture responses for an offline, dependency-free smoke test."""

    @staticmethod
    def _groups(task):
        categories = {}
        for row in task["questions"]:
            category = "owner" if "owner" in row["question"].lower() else "launch"
            categories.setdefault(category, []).append(row["id"])
        partitions = [set(part["question_ids"]) for part in task.get("partitions", [])]
        return [ids for ids in categories.values() if len(ids) > 1 and
                (not partitions or sum(bool(part.intersection(ids)) for part in partitions) > 1)]

    def post(self, path: str, payload: dict) -> dict:
        if "embedding" in path:
            return {"model": "demo-embedding", "data": {"embedding": [1.0, 0.0]},
                    "usage": {"prompt_tokens": 1, "total_tokens": 1}}
        body = json.loads(payload["messages"][-1]["content"])
        names = {tool["function"]["name"] for tool in payload.get("tools", [])}
        if not names:
            if "tasks" in body:
                result = {"results": [{"task_id": task["task_id"], "equivalent_groups": self._groups(task)}
                                      for task in body["tasks"]]}
            else:
                result = {"equivalent_groups": self._groups(body)}
            message = {"role": "assistant", "content": json.dumps(result)}
        else:
            selected = next((row["question_id"] for row in body.get("answers", []) if row["answer"]), None)
            ids = [row["id"] for row in body.get("questions", []) if "owner" not in row["question"].lower()]
            if selected is not None and "select_answer" in names:
                name, args = "select_answer", {"question_id": selected}
            elif ids and "read_answer" in names:
                name, args = "read_answer", {"question_ids": ids}
            else:
                name, args = ("next_page" if "next_page" in names else "no_reusable_answer"), {}
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "demo_" + name, "type": "function", "function": {
                    "name": name, "arguments": json.dumps(args)}}]}
        return {"model": "demo-chat", "choices": [{"message": message, "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


def run_demo(directory: str | Path, *, live: bool = False, api_key: str = "",
             base_url: str = "http://127.0.0.1:18081") -> dict:
    directory = Path(directory)
    if (directory / "cache.sqlite3").exists():
        raise ValueError("Use a new demo directory; query/compact commands support individual run recovery")
    config = ModelConfig(base_url=base_url)
    transport = HTTPTransport(base_url, api_key) if live else DemoTransport()
    client = ModelClient(config, transport)
    identity = {"model": config.embedding_model if live else "demo-embedding", "format": config.embedding_format}
    store = CacheStore(directory / "cache.sqlite3", embedding_identity=identity, corpus_id="atlas-fixture-v1")
    cache = RAGCache(store, MemoryDocumentProvider(DOCUMENTS), client, run_directory=directory)
    try:
        cold = cache.query("When did Project Atlas launch?", FixtureRAG(), request_id="cold")
        for entry_id, question in [("paraphrase_1", "What was the launch date of Project Atlas?"),
                                   ("paraphrase_2", "On which date was Project Atlas launched?")]:
            cache.put(question, "12 March 2025", ["atlas_launch"], 0, entry_id=entry_id, source="fixture")
        cache.put("Who is the owner of Project Atlas?", "Mei Chen", ["atlas_owner"], 0,
                  entry_id="owner", source="fixture")
        cache.put("Who is Project Atlas's owner?", "Mei Chen", ["atlas_owner"], 0,
                  entry_id="owner_paraphrase", source="fixture")
        hit = cache.query("Tell me the date on which Project Atlas launched.", FixtureRAG(), request_id="hit")
        compacted = cache.compact(expand=True, run_id="compact")
        return {"mode": "live_models_with_fixture_RAG" if live else "offline_fixture",
                "cold_query": asdict(cold), "cache_query": asdict(hit), "compaction": asdict(compacted)}
    finally:
        store.close()
