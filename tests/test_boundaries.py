import json
from pathlib import Path
import tempfile
import unittest

from ragcache.agent import CacheAgent
from ragcache.documents import FileDocumentProvider
from ragcache.service import CacheConfig
from ragcache.store import CacheStore
from ragcache.trace import Trace
from ragcache.types import CacheEntry
from tests.helpers import ScriptedTransport, no_match


def last_page_turn(transport, trace):
    client = transport.client()
    agent = CacheAgent(client)
    state = {"shown": 1, "candidates": [{"id": "a"}], "read_question_ids": []}
    return client.chat([], agent._tools(state), lambda message: agent._validate(message, state),
                       trace=trace, stage="cache_llm")


class BoundaryTests(unittest.TestCase):
    def test_paging_defaults_and_limits(self):
        self.assertEqual(CacheConfig(), CacheConfig(max_candidates=60, page_size=10))
        self.assertEqual(CacheConfig(max_candidates=120).max_candidates, 120)
        self.assertEqual(CacheConfig(max_candidates=24, page_size=2).max_candidates, 24)
        for candidates, size in ((0, 10), (121, 10), (120, 9), (25, 2), (10, 0), (10, 11)):
            with self.subTest(candidates=candidates, size=size), self.assertRaises(ValueError):
                CacheConfig(max_candidates=candidates, page_size=size)

    def test_manifest_paths_are_relative_to_prepared_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "corpus").mkdir()
            (root / "corpus/a.txt").write_text("完整原文\n" * 3000, encoding="utf-8")
            manifest = root / "documents.jsonl"
            manifest.write_text(json.dumps({"id": "a", "path": "corpus/a.txt"}) + "\n")
            provider = FileDocumentProvider.from_manifest(manifest)
            self.assertEqual(provider.read_many(["a", "a"])[0].text, "完整原文\n" * 3000)
            self.assertEqual(len(provider.read_many(["a", "a"])), 1)

    def test_document_path_cannot_escape_root(self):
        provider = FileDocumentProvider("/tmp", {"a": "../etc/passwd"})
        with self.assertRaises(ValueError):
            provider.read_many(["a"])

    def test_embeddings_use_one_multimodal_text_and_preserve_usage(self):
        transport = ScriptedTransport()
        trace = Trace()
        vector, model = transport.client().embed("a question", trace=trace, stage="query_embedding")
        self.assertEqual(transport.requests[0][1]["input"], [{"type": "text", "text": "a question"}])
        self.assertEqual(vector, [1, 0])
        self.assertEqual(model, "test-embedding")
        self.assertEqual(trace.summary()["known_total_tokens"], 3)
        self.assertEqual(trace.summary()["unknown_usage_requests"], 0)

    def test_missing_usage_is_reported_as_unknown(self):
        response = no_match()
        response.pop("usage")
        transport = ScriptedTransport([response])
        trace = Trace()
        last_page_turn(transport, trace)
        self.assertEqual(trace.summary()["unknown_total_tokens_requests"], 1)
        self.assertEqual(trace.summary()["unknown_usage_requests"], 1)

    def test_output_reasoning_tokens_are_not_double_counted(self):
        response = no_match()
        response["usage"]["completion_tokens_details"] = {"reasoning_tokens": 1}
        transport = ScriptedTransport([response])
        trace = Trace()
        last_page_turn(transport, trace)
        self.assertEqual(trace.summary()["known_total_tokens"], 7)
        self.assertFalse({"thinking", "reasoning", "reasoning_effort"} & transport.chats[0].keys())

    def test_trace_preserves_each_actual_request_context(self):
        trace = Trace()
        messages = [{"role": "user", "content": "original"}]
        trace.start_request("cache_llm", {"messages": messages}, "endpoint")
        messages[0]["content"] = "changed"
        messages.append({"role": "tool", "content": "later"})
        self.assertEqual(trace.events[0]["request"]["messages"], [{"role": "user", "content": "original"}])

    def test_malformed_completion_structure_retries_at_boundary(self):
        transport = ScriptedTransport([{"choices": [None]}, no_match()])
        _, result = last_page_turn(transport, Trace())
        self.assertEqual(result, {"kind": "final", "terminal": "no_reusable_answer", "answer": None, "evidence": []})
        self.assertEqual(len(transport.chats), 2)

    def test_persistent_cache_rejects_changed_embedding_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.db"
            store = CacheStore(path, embedding_identity={"model": "a"}, corpus_id="c")
            store.bind_embedding([1, 0], "actual-a")
            store.close()
            with self.assertRaises(ValueError):
                CacheStore(path, embedding_identity={"model": "b"}, corpus_id="c")

    def test_vectors_persist_and_ties_are_stable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.db"
            store = CacheStore(path, embedding_identity={}, corpus_id="c")
            for key in ("b", "a"):
                store.put(CacheEntry(key, key, ("doc",)), [1, 0])
            store.close()
            store = CacheStore(path, embedding_identity={}, corpus_id="c")
            self.assertEqual([r.id for r, _ in store.search([1, 0])], ["a", "b"])
            store.close()
