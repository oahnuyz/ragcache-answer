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
from tests.helpers import ScriptedTransport, completion, no_match, read_answers, select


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

    def test_first_page_success_does_not_put(self):
        self.seed(2)
        transport = ScriptedTransport([read_answers("1"), select("1")])
        result = self.cache(transport).query("question", FakeRAG())
        self.assertEqual((result.source, result.answer, result.pages_viewed),
                         ("cache", "Stored answer 0", 1))
        self.assertIsNone(result.cache_entry_id)
        self.assertFalse(result.evidence)
        self.assertEqual(len(self.store.entries), 2)
        page = transport.chats[0]["messages"][1]["content"]
        self.assertNotIn('"evidence"', page)
        self.assertNotIn('Stored answer', page)

    def test_second_page_success_puts_actual_support_and_reuses_embedding(self):
        self.seed(11)
        transport = ScriptedTransport([completion(calls=[("next_page", {})]),
                                       read_answers("11"), select("11")])
        rag = FakeRAG()
        result = self.cache(transport).query("new question", rag)
        self.assertEqual((result.pages_viewed, rag.calls), (2, 0))
        entry = self.store.entries[result.cache_entry_id]
        self.assertEqual((entry.answer, entry.evidence), ("Stored answer 10", ("d10",)))
        self.assertEqual(entry.metadata["rag_total_tokens"], 0)
        self.assertEqual(len(transport.requests) - len(transport.chats), 1)
        self.assertEqual(result.metrics["known_total_tokens"], 24)
        self.assertFalse(self.docs.reads)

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
            self.assertFalse(shown["has_next"])
            self.assertIsNone(result.cache_entry_id)
        self.assertEqual(cache.stats()["recent_query_count"], 0)

    def test_display_id_cannot_be_confused_with_a_database_id(self):
        long_id = "ab" * 32
        self.store.put(CacheEntry(long_id, "First?", ("d0",), "First answer"), [1, 0])
        self.store.put(CacheEntry("1", "Second?", ("d1",), "Second answer"), [0, 1])
        transport = ScriptedTransport([
            completion(calls=[("next_page", {})]),
            read_answers(long_id), read_answers("2", "1"), select(long_id), select("1"),
        ])
        result = self.cache(transport, page_size=1, max_candidates=2).query("new", FakeRAG())
        self.assertEqual(transport.chats[1], transport.chats[2])
        self.assertEqual(transport.chats[3], transport.chats[4])
        self.assertNotIn(long_id, json.dumps(transport.chats))
        answers = json.loads(transport.chats[-1]["messages"][-1]["content"])["answers"]
        self.assertEqual(answers, [{"question_id": "2", "answer": "Second answer"},
                                   {"question_id": "1", "answer": "First answer"}])
        self.assertEqual((result.answer, result.evidence, result.helpful_history_question_ids),
                         ("First answer", ("d0",), (long_id,)))
        counts = self.store.usage.snapshot(self.store.entries)["counts"]
        self.assertEqual((counts[long_id]["historical"], counts["1"]["historical"]), (2, 1))

    def test_threshold_filters_before_paging(self):
        self.store.put(CacheEntry("q000", "unrelated", ("d0",)), [0.0, 1.0])
        transport = ScriptedTransport()
        result = self.cache(transport, similarity_threshold=0.1).query("new", FakeRAG())
        self.assertEqual(result.pages_viewed, 0)
        self.assertEqual(result.source, "rag")

    def test_second_page_selection_uses_the_selected_entry_evidence(self):
        self.seed(11)
        transport = ScriptedTransport([completion(calls=[("next_page", {})]), read_answers("11"),
                                       select("1"), select("11")])
        result = self.cache(transport).query("new", FakeRAG())
        self.assertEqual(self.store.entries[result.cache_entry_id].evidence, ("d10",))
        self.assertEqual(transport.chats[2], transport.chats[3])

    def test_external_backend_missing_usage_is_not_saved_as_zero(self):
        class UnknownUsageRAG:
            def answer(self, question, *, trace):
                return RAGAnswer("answer", ("d0",))

        result = self.cache(ScriptedTransport()).query("new", UnknownUsageRAG())
        self.assertIsNone(self.store.entries[result.cache_entry_id].metadata["rag_total_tokens"])
        self.assertEqual(result.metrics["external_total_tokens_unknown_stages"], 1)

    def test_five_pages_then_fallback(self):
        self.seed(55)
        transport = ScriptedTransport([completion(calls=[("next_page", {})]) for _ in range(4)] + [no_match()])
        result = self.cache(transport, max_candidates=50).query("new", FakeRAG())
        self.assertEqual(result.pages_viewed, 5)
        self.assertEqual(len(transport.chats), 5)
        self.assertEqual(result.source, "rag")
        all_messages = str(transport.chats)
        self.assertNotIn('Question 50', all_messages)

    def test_last_page_answer_at_default_and_maximum_page_limits(self):
        self.seed(121)
        for pages in (6, 12):
            with self.subTest(pages=pages):
                position = pages * 10 - 1
                display_id = str(position + 1)
                transport = ScriptedTransport([
                    *[completion(calls=[("next_page", {})]) for _ in range(pages - 1)],
                    read_answers(display_id), select(display_id),
                ])
                rag = FakeRAG()
                config = {} if pages == 6 else {"max_candidates": 120}
                cache = self.cache(transport, **config)
                result = cache.query(f"page {pages}", rag)
                self.assertEqual((result.pages_viewed, rag.calls), (pages, 0))
                self.assertEqual(self.store.entries[result.cache_entry_id].evidence, (f"d{position}",))
                self.assertEqual({t["function"]["name"] for t in transport.chats[pages-1]["tools"]},
                                 {"read_answer", "no_reusable_answer"})
                self.assertNotIn(f"Question {pages * 10}", str(transport.chats))
                cache.delete(result.cache_entry_id)

    def test_null_rag_answer_does_not_create_a_special_cache_entry(self):
        class UnansweredRAG:
            def answer(self, question, *, trace):
                return RAGAnswer(None, ("d0",), {"answerable": False})

        with self.assertRaisesRegex(ValueError, "nonempty best-effort answer"):
            self.cache(ScriptedTransport()).query("unknown fact", UnansweredRAG())
        self.assertFalse(self.store.entries)

    def test_premature_refusal_retries_before_turning_page(self):
        self.seed(11)
        transport = ScriptedTransport([no_match(), completion(calls=[("next_page", {})]), no_match()])
        result = self.cache(transport).query("new", FakeRAG())
        self.assertEqual((result.source, result.pages_viewed), ("rag", 2))
        self.assertEqual(transport.chats[0], transport.chats[1])


    def test_invalid_selection_replays_last_round_without_rereading(self):
        self.seed(1)
        transport = ScriptedTransport([read_answers("1"), completion(raw="not a tool"), select("1")])
        result = self.cache(transport).query("new", FakeRAG())
        self.assertEqual(transport.chats[1], transport.chats[2])
        self.assertFalse(self.docs.reads)
        self.assertEqual(result.metrics["api"]["cache_llm"]["discarded_known_total_tokens"], 7)
        self.assertEqual(result.metrics["known_total_tokens"], 24)



    def test_invalid_outputs_get_three_retries_and_resume_from_checkpoint(self):
        self.seed(1)
        transport = ScriptedTransport([completion(raw="bad")] * 4)
        rag = FakeRAG()
        cache = self.cache(transport)
        with self.assertRaises(RetryExhausted):
            cache.query("new", rag, request_id="recover")
        self.assertEqual(len(transport.chats), 4)
        self.assertEqual(rag.calls, 0)
        transport.replies.append(no_match())
        result = cache.query("new", rag, request_id="recover")
        self.assertEqual(rag.calls, 1)
        self.assertEqual(result.pages_viewed, 1)

    def test_read_ids_not_yet_shown_are_rejected_before_side_effects(self):
        self.seed(11)
        transport = ScriptedTransport([
            read_answers("11"), completion(calls=[("next_page", {})]), no_match(),
        ])
        result = self.cache(transport).query("new", FakeRAG())
        self.assertEqual(result.pages_viewed, 2)
        self.assertEqual(transport.chats[0], transport.chats[1])

    def test_completed_query_resume_has_no_api_calls_or_duplicate_put(self):
        first = self.cache(ScriptedTransport()).query("new", FakeRAG(), request_id="same")
        transport = ScriptedTransport()
        second = self.cache(transport).query("new", FakeRAG(), request_id="same")
        self.assertEqual(first, second)
        self.assertFalse(transport.requests)
        self.assertEqual(len(self.store.entries), 1)

    def test_interrupt_after_read_resumes_without_replaying_tools(self):
        self.seed(1)
        transport = ScriptedTransport([read_answers("1"), KeyboardInterrupt()])
        with self.assertRaises(KeyboardInterrupt):
            self.cache(transport).query("new", FakeRAG(), request_id="interrupted")
        second = ScriptedTransport([select("1")])
        result = self.cache(second).query("new", FakeRAG(), request_id="interrupted")
        self.assertEqual(result.answer, "Stored answer 0")
        self.assertFalse(self.docs.reads)
        self.assertEqual(len(second.requests), 1)
        self.assertEqual(result.metrics["unknown_total_tokens_requests"], 1)

    def test_put_idempotence_and_delete_keep_graph_consistent(self):
        cache = self.cache(ScriptedTransport())
        first = cache.put("q", "a", ["d0", "d0"], 5, entry_id="fixed")
        second = cache.put("q", "a", ["d0"], 5, entry_id="fixed")
        self.assertEqual(first, second)
        cache.delete("fixed")
        self.assertFalse(cache.graph.nodes)
        self.assertFalse(self.store.entries)

    def test_only_a_selected_previously_read_answer_gets_usage_credit(self):
        self.seed(2, shared=True)
        transport = ScriptedTransport([read_answers("1", "2"), select("2")])
        result = self.cache(transport).query("new", FakeRAG(), request_id="helpful")
        self.assertEqual(result.helpful_history_question_ids, ("q001",))
        self.assertFalse(self.docs.reads)
        stats = self.store.usage.snapshot(self.store.entries)
        self.assertEqual(stats["counts"]["q000"]["historical"], 1)
        self.assertEqual(stats["counts"]["q001"]["historical"], 2)
        second = ScriptedTransport()
        self.assertEqual(self.cache(second).query("new", FakeRAG(), request_id="helpful"), result)
        self.assertFalse(second.requests)
        self.assertEqual(stats, self.store.usage.snapshot(self.store.entries))

    def test_bad_selection_exhausts_three_retries_without_helpful_count(self):
        self.seed(2)
        transport = ScriptedTransport([read_answers("1")] + [select("2")] * 4)
        rag = FakeRAG()
        with self.assertRaises(RetryExhausted):
            self.cache(transport).query("new", rag)
        self.assertEqual(rag.calls, 0)
        self.assertEqual(self.store.fallback_stats()["recent_query_count"], 0)
        self.assertEqual(len(transport.chats), 5)
        stats = self.store.usage.snapshot(self.store.entries)
        self.assertEqual(stats["counts"]["q000"]["historical"], 1)
        self.assertEqual(stats["counts"]["q001"]["historical"], 1)
        self.assertEqual(len(stats["counts"]), 2)

    def test_resume_after_usage_transaction_does_not_double_count(self):
        self.seed(1)
        transport = ScriptedTransport([read_answers("1"), select("1")])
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
