import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ragcache.documents import MemoryDocumentProvider
from ragcache.models import RetryExhausted
from ragcache.service import CacheConfig, RAGCache
from ragcache.store import CacheStore
from ragcache.types import CacheEntry, RAGAnswer
from tests.helpers import ScriptedTransport, completion, no_match, select


class CountingDocuments(MemoryDocumentProvider):
    def __init__(self, documents):
        super().__init__(documents)
        self.reads = []

    def read_many(self, ids):
        self.reads.append(list(ids))
        return super().read_many(ids)


class FakeRAG:
    def __init__(self):
        self.calls = 0

    def answer(self, question, *, trace):
        self.calls += 1
        return RAGAnswer("RAG answer", ("d0",), {"total_tokens": 123})


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = CacheStore(self.root / "cache.db", embedding_identity={"model": "test"}, corpus_id="test")
        self.docs = CountingDocuments({f"d{i}": f"Complete evidence document {i}." for i in range(121)})

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def seed(self, count, shared=False):
        for i in range(count):
            evidence = ("d0",) if shared else (f"d{i}",)
            self.store.put(CacheEntry(f"q{i:03}", f"Question {i}", evidence, f"Stored answer {i}"), [1.0, 0.0])

    def cache(self, transport, **config):
        return RAGCache(self.store, self.docs, transport.client(), config=CacheConfig(**config), run_directory=self.root)

    def test_cold_miss_calls_rag_and_saves(self):
        transport = ScriptedTransport()
        rag = FakeRAG()
        result = self.cache(transport).query("new question", rag)
        self.assertEqual(rag.calls, 1)
        self.assertEqual(result.pages_viewed, 0)
        self.assertEqual(result.source, "rag")
        self.assertEqual(self.store.entries[result.cache_entry_id].metadata["rag_total_tokens"], 123)
        self.assertEqual(result.metrics["known_total_tokens"], 126)
        self.assertEqual(result.metrics["external_usage"]["rag"]["total_tokens"], 123)
        self.assertFalse(transport.chats)

    def test_only_a_normal_miss_with_overflow_counts_as_exhaustion(self):
        self.seed(3)
        self.store.bind_embedding([1.0, 0.0], "test-embedding")
        self.store.db.execute("PRAGMA query_only = ON")
        for cap, expected in ((2, True), (3, False), (4, False)):
            transport = ScriptedTransport([no_match()])
            cache = self.cache(transport, max_candidates=cap, page_size=4)
            result = cache.query("question", FakeRAG(), request_id=f"cap-{cap}")
            self.assertEqual(result.cache_terminal, "no_reusable_answer")
            self.assertIs(result.exhausted_page_cap, expected)
            shown = json.loads(transport.chats[0]["messages"][1]["content"])
            self.assertEqual(len(shown["questions"]), min(3, cap))
            self.assertNotIn("has_next", shown)
            self.assertIsNone(result.cache_entry_id)
        self.assertEqual(cache.stats()["recent_query_count"], 0)

    def test_external_backend_missing_usage_is_not_saved_as_zero(self):
        class UnknownUsageRAG:
            def answer(self, question, *, trace):
                return RAGAnswer("answer", ("d0",))

        result = self.cache(ScriptedTransport()).query("new", UnknownUsageRAG())
        self.assertIsNone(self.store.entries[result.cache_entry_id].metadata["rag_total_tokens"])
        self.assertEqual(result.metrics["external_total_tokens_unknown_stages"], 1)

    def test_put_idempotence_and_delete_keep_graph_consistent(self):
        cache = self.cache(ScriptedTransport())
        first = cache.put("q", "a", ["d0", "d0"], 5, entry_id="fixed")
        second = cache.put("q", "a", ["d0"], 5, entry_id="fixed")
        self.assertEqual(first, second)
        cache.delete("fixed")
        self.assertFalse(cache.graph.nodes)
        self.assertFalse(self.store.entries)

    def test_resume_after_usage_transaction_does_not_double_count(self):
        self.seed(1)
        transport = ScriptedTransport([select("1")])
        original = self.store.usage.record_helpful

        def record(*args):
            original(*args)
            raise KeyboardInterrupt()

        with patch.object(self.store.usage, "record_helpful", record):
            with self.assertRaises(KeyboardInterrupt):
                self.cache(transport).query("new", FakeRAG(), request_id="crash")
        empty = ScriptedTransport()
        self.cache(empty).query("new", FakeRAG(), request_id="crash")
        self.assertFalse(empty.requests)
        self.assertEqual(self.store.usage.snapshot(self.store.entries)["counts"]["q000"]["historical"], 2)

    def test_deep_hit_inherits_evidence_and_credits_after_admission(self):
        self.seed(32)
        transport = ScriptedTransport([no_match(), select("31")])
        cache = self.cache(transport)
        r = cache.query("q")
        self.assertEqual((r.answer, r.evidence, r.pages_viewed), ("Stored answer 30", ("d30",), 2))
        self.assertEqual(len(self.store.entries), 33)
        usage = self.store.usage.snapshot(self.store.entries)
        self.assertEqual(usage["fifo"][-2:], [r.cache_entry_id, "q030"])
        self.assertEqual(usage["counts"]["q030"]["page_utility_sum"], .5)
        self.assertEqual([cache.stats()[k] for k in "LDK"], [1, 1, 0])
        self.assertEqual(len(transport.requests), 3)
        self.assertFalse(self.docs.reads)

    def test_configurable_pages(self):
        self.seed(31)
        t = ScriptedTransport([no_match()] * 6 + [select("31")])
        x = self.cache(t, page_size=5, max_pages=7).query("q")
        self.assertEqual((x.pages_viewed, x.answer), (7, "Stored answer 30"))
        self.assertAlmostEqual(self.store.usage.snapshot(self.store.entries)["counts"]["q030"]["page_utility_sum"], 1/7)

    def test_paged_and_fixed_candidates_match(self):
        self.seed(121)
        self.store.bind_embedding([1.,0.], "test-embedding")
        self.store.db.execute("PRAGMA query_only=ON")
        seen = []
        for width in [30, 120]:
            t = ScriptedTransport([no_match()]*(120//width))
            cache = self.cache(t, page_size=width, max_pages=120//width)
            r = cache.query("q", FakeRAG(), request_id=str(width))
            self.assertTrue(r.exhausted_page_cap)
            seen.append([item for c in t.chats for item in json.loads(c["messages"][1]["content"])["questions"]])
        self.assertEqual(seen[0], seen[1])
        self.assertEqual([x["id"] for x in seen[0]], list(map(str, range(1,121))))

    def test_replay_interrupted_page_without_replaying_prefix(self):
        self.seed(31)
        with self.assertRaises(KeyboardInterrupt):
            self.cache(ScriptedTransport([no_match(), KeyboardInterrupt()])).query("q", request_id="x")
        t = ScriptedTransport([select("31")])
        a = self.cache(t).query("q", request_id="x")
        b = self.cache(ScriptedTransport()).query("q", request_id="x")
        self.assertEqual((len(t.requests), a.answer, len(self.store.entries)), (1, b.answer, 32))

    def test_independent_thresholds_and_legacy_alias(self):
        self.assertEqual(CacheConfig().retrieval_similarity_threshold, .30)
        self.assertEqual(CacheConfig().compaction_similarity_threshold, .30)
        self.assertIsNone(CacheConfig(None, 30, None).retrieval_similarity_threshold)
        self.assertEqual(CacheConfig(similarity_threshold=.35).retrieval_similarity_threshold, .35)
        self.assertEqual(CacheConfig(compaction_similarity_threshold=.35).similarity_threshold, .30)
        for key in ("retrieval_similarity_threshold", "compaction_similarity_threshold"):
            for value in (True, "0.30", float("nan"), float("inf"), -1.1, 1.1):
                with self.assertRaises(ValueError):
                    CacheConfig(**{key: value})
        with self.assertRaises(ValueError):
            CacheConfig(similarity_threshold=None, retrieval_similarity_threshold=.30)
        with self.assertRaises(ValueError):
            CacheConfig(max_pages=3, max_candidates=120)
        self.store.put(CacheEntry("negative", "negative", ("d0",), "ok"), [-1, 0])
        self.assertEqual(self.cache(ScriptedTransport([select("1")]),
                                    similarity_threshold=None).query("q").answer, "ok")

    def test_floor_applies_to_overflow_and_zero_candidates(self):
        self.seed(1)
        self.store.put(CacheEntry("other", "other", ("d0",), "ok"), [0.0, 1.0])
        self.store.bind_embedding([1., 0.], "test-embedding")
        self.store.db.execute("PRAGMA query_only=ON")
        for threshold, overflow in ((.30, False), (0., True)):
            cache = self.cache(ScriptedTransport([no_match()]), max_candidates=1,
                               retrieval_similarity_threshold=threshold)
            result = cache.query("q", FakeRAG(), request_id=str(threshold))
            self.assertIs(result.exhausted_page_cap, overflow)
        transport = ScriptedTransport()
        self.store.vectors["q000"] = [-1., 0.]
        result = self.cache(transport).query("q", FakeRAG())
        self.assertEqual((result.pages_viewed, result.exhausted_page_cap, transport.chats),
                         (0, False, []))

    def test_id_map_is_not_a_database_lookup(self):
        self.store.put(CacheEntry("000", "q", ("d0",), "first"), [1,0])
        self.store.put(CacheEntry("1", "q2", ("d0",), "other"), [1,0])
        r = self.cache(ScriptedTransport([select("1")])).query("q")
        self.assertEqual((r.answer, r.helpful_history_question_ids), ("first", ("000",)))

    def test_invalid_output_never_falls_back(self):
        self.seed(1)
        t = ScriptedTransport([select("2")]*5)
        rag = FakeRAG()
        with self.assertRaises(RetryExhausted):
            self.cache(t).query("q", rag)
        self.assertEqual((len(t.chats), rag.calls, self.store.fallback_stats()["recent_query_count"]), (5,0,0))
