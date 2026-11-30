from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ir_cache.documents import MemoryDocumentProvider
from ir_cache.models import RetryExhausted
from ir_cache.service import CacheConfig, IRCache
from ir_cache.store import CacheStore
from ir_cache.trace import Trace
from ir_cache.types import CacheEntry, RAGAnswer
from tests.helpers import ScriptedTransport, completion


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
        self.docs = CountingDocuments({f"d{i}": f"Complete evidence document {i}." for i in range(61)})

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def seed(self, count, shared=False):
        for i in range(count):
            evidence = ("d0",) if shared else (f"d{i}",)
            self.store.put(CacheEntry(f"q{i:02}", f"Question {i}", evidence), [1.0, 0.0])

    def cache(self, transport, **config):
        return IRCache(self.store, self.docs, transport.client(), config=CacheConfig(reuse_mode="evidence", **config), run_directory=self.root)

    def test_first_page_success_does_not_put(self):
        self.seed(2)
        transport = ScriptedTransport([
            completion(calls=[("read_evidence", {"question_ids": ["q00"]})]),
            completion({"answer": "Known answer", "helpful_history_question_ids": []}),
        ])
        result = self.cache(transport).query("question", FakeRAG())
        self.assertEqual(result.source, "cache")
        self.assertEqual(result.pages_viewed, 1)
        self.assertIsNone(result.cache_entry_id)
        self.assertEqual(len(self.store.entries), 2)
        page = transport.chats[0]["messages"][1]["content"]
        self.assertNotIn('"evidence"', page)
        self.assertNotIn('"answer"', page.split('"instruction"')[0])

    def test_second_page_success_puts_actual_support_and_reuses_embedding(self):
        self.seed(11)
        transport = ScriptedTransport([
            completion(calls=[("next_page", {})]),
            completion(calls=[("read_evidence", {"question_ids": ["q10"]})]),
            completion({"answer": "Found on page two", "helpful_history_question_ids": [], "evidence": ["d10"]}),
        ])
        result = self.cache(transport).query("new question", FakeRAG())
        self.assertEqual(result.pages_viewed, 2)
        entry = self.store.entries[result.cache_entry_id]
        self.assertEqual(entry.evidence, ("d10",))
        self.assertEqual(entry.metadata["rag_total_tokens"], 0)
        self.assertEqual(len(transport.requests) - len(transport.chats), 1)
        self.assertEqual(result.metrics["known_total_tokens"], 24)
        self.assertEqual([t["function"]["name"] for t in transport.chats[1]["tools"]], ["read_evidence"])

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

    def test_threshold_filters_before_paging(self):
        self.store.put(CacheEntry("q00", "unrelated", ("d0",)), [0.0, 1.0])
        transport = ScriptedTransport()
        result = self.cache(transport, similarity_threshold=0.1).query("new", FakeRAG())
        self.assertEqual(result.pages_viewed, 0)
        self.assertEqual(result.source, "rag")

    def test_second_page_rejects_unread_evidence_before_put(self):
        self.seed(11)
        transport = ScriptedTransport([
            completion(calls=[("next_page", {})]),
            completion(calls=[("read_evidence", {"question_ids": ["q10"]})]),
            completion({"answer": "answer", "helpful_history_question_ids": [], "evidence": ["d0"]}),
            completion({"answer": "answer", "helpful_history_question_ids": [], "evidence": ["d10"]}),
        ])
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
        transport = ScriptedTransport([completion(calls=[("next_page", {})]) for _ in range(4)] + [completion({"answer": None})])
        result = self.cache(transport, max_candidates=50).query("new", FakeRAG())
        self.assertEqual(result.pages_viewed, 5)
        self.assertEqual(len(transport.chats), 5)
        self.assertEqual(result.source, "rag")
        all_messages = str(transport.chats)
        self.assertNotIn('Question 50', all_messages)

    def test_fifty_distractors_do_not_hide_the_sixth_page_answer(self):
        self.seed(61)
        transport = ScriptedTransport([
            *[completion(calls=[("next_page", {})]) for _ in range(5)],
            completion(calls=[("read_evidence", {"question_ids": ["q50"]})]),
            completion({"answer": "Found after fifty distractors", "helpful_history_question_ids": [], "evidence": ["d50"]}),
        ])
        rag = FakeRAG()
        result = self.cache(transport).query("new", rag)
        self.assertEqual(result.pages_viewed, 6)
        self.assertEqual(rag.calls, 0)
        self.assertEqual(self.store.entries[result.cache_entry_id].evidence, ("d50",))
        self.assertNotIn('Question 60', str(transport.chats))
        self.assertEqual([t["function"]["name"] for t in transport.chats[5]["tools"]], ["read_evidence"])

    def test_null_rag_answer_does_not_create_a_special_cache_entry(self):
        class UnansweredRAG:
            def answer(self, question, *, trace):
                return RAGAnswer(None, ("d0",), {"answerable": False})

        with self.assertRaisesRegex(ValueError, "nonempty best-effort answer"):
            self.cache(ScriptedTransport()).query("unknown fact", UnansweredRAG())
        self.assertFalse(self.store.entries)

    def test_premature_refusal_continues_to_next_page(self):
        self.seed(11)
        transport = ScriptedTransport([completion({"answer": None}), completion({"answer": None})])
        result = self.cache(transport).query("new", FakeRAG())
        self.assertEqual(result.pages_viewed, 2)

    def test_read_dedup_and_related_questions_are_request_scoped(self):
        self.seed(3, shared=True)
        transport = ScriptedTransport([
            completion(calls=[("read_evidence", {"question_ids": ["q00", "q01"]})]),
            completion(calls=[("read_evidence", {"question_ids": ["q02"]})]),
            completion({"answer": "answer", "helpful_history_question_ids": []}),
        ])
        cache = self.cache(transport)
        cache.query("new", FakeRAG())
        import json
        first = json.loads(transport.chats[1]["messages"][-1]["content"])
        second = json.loads(transport.chats[2]["messages"][-1]["content"])
        self.assertEqual(len(first["documents"]), 1)
        self.assertEqual([q["id"] for q in first["documents"][0]["questions"]], ["q00", "q01"])
        self.assertEqual(second["documents"], [])
        self.assertEqual([q["id"] for q in second["already_read"][0]["questions"]], ["q02"])
        self.assertEqual([ids for ids in self.docs.reads if ids], [["d0"]])

    def test_invalid_final_replays_last_round_without_rereading(self):
        self.seed(1)
        transport = ScriptedTransport([
            completion(calls=[("read_evidence", {"question_ids": ["q00"]})]),
            completion(raw="not JSON"), completion({"answer": "answer", "helpful_history_question_ids": []}),
        ])
        result = self.cache(transport).query("new", FakeRAG())
        self.assertEqual(transport.chats[1], transport.chats[2])
        self.assertEqual(self.docs.reads, [["d0"]])
        self.assertEqual(result.metrics["api"]["cache_llm"]["discarded_known_total_tokens"], 7)
        self.assertEqual(result.metrics["known_total_tokens"], 24)

    def test_wrapped_final_uses_only_json_and_checks_read_ids(self):
        self.seed(11)
        payload = '{"answer":"Verbatim answer","evidence":["d10"],"helpful_history_question_ids":["q10"]}'
        prefix = 'The evidence includes the code `config({mode: 1})`.\n\n'
        transport = ScriptedTransport([
            completion(calls=[("next_page", {})]),
            completion(calls=[("read_evidence", {"question_ids": ["q10"]})]),
            completion(raw=prefix + payload.replace('"d10"', '"d00"')),
            completion(raw=prefix + payload.replace('"q10"', '"q00"')),
            completion(raw=prefix + '```json\n' + payload + '\n```'),
        ])
        result = self.cache(transport).query("new question", FakeRAG())
        self.assertEqual((result.source, result.answer), ("cache", "Verbatim answer"))
        self.assertEqual(self.store.entries[result.cache_entry_id].evidence, ("d10",))
        self.assertEqual(len(transport.chats), 5)

    def test_ambiguous_or_broken_wrapped_finals_still_fail(self):
        from ir_cache.agent import cache_answer_object
        from ir_cache.models import InvalidOutput

        answer = '{"answer":null}'
        for content in (
            'Analysis.\n' + answer + '\n' + answer,
            'Analysis.\n' + answer + '\n</｜DSML｜tool_calls>',
            'Analysis.\n{"answer":"The "quoted" value"}',
            'Analysis.\n{"other":\n' + answer,
            'Analysis.\n[\n' + answer,
            '```json\n' + answer,
        ):
            with self.subTest(content=content), self.assertRaises(InvalidOutput):
                cache_answer_object({"content": content})

    def test_invalid_outputs_get_three_retries_then_rag(self):
        self.seed(1)
        transport = ScriptedTransport([completion(raw="bad")] * 4)
        rag = FakeRAG()
        result = self.cache(transport).query("new", rag)
        self.assertEqual(len(transport.chats), 4)
        self.assertEqual(rag.calls, 1)
        self.assertEqual(result.pages_viewed, 1)

    def test_read_ids_not_yet_shown_are_rejected_before_side_effects(self):
        self.seed(11)
        bad = completion(calls=[("next_page", {}), ("read_evidence", {"question_ids": ["q10"]})])
        transport = ScriptedTransport([bad, completion({"answer": None}), completion({"answer": None})])
        result = self.cache(transport).query("new", FakeRAG())
        self.assertEqual(result.pages_viewed, 2)
        self.assertFalse(self.docs.reads)

    def test_completed_query_resume_has_no_api_calls_or_duplicate_put(self):
        first = self.cache(ScriptedTransport()).query("new", FakeRAG(), request_id="same")
        transport = ScriptedTransport()
        second = self.cache(transport).query("new", FakeRAG(), request_id="same")
        self.assertEqual(first, second)
        self.assertFalse(transport.requests)
        self.assertEqual(len(self.store.entries), 1)

    def test_interrupt_after_read_resumes_without_replaying_tools(self):
        self.seed(1)
        transport = ScriptedTransport([
            completion(calls=[("read_evidence", {"question_ids": ["q00"]})]), KeyboardInterrupt(),
        ])
        with self.assertRaises(KeyboardInterrupt):
            self.cache(transport).query("new", FakeRAG(), request_id="interrupted")
        second = ScriptedTransport([completion({"answer": "answer", "helpful_history_question_ids": []})])
        result = self.cache(second).query("new", FakeRAG(), request_id="interrupted")
        self.assertEqual(result.answer, "answer")
        self.assertEqual(self.docs.reads, [["d0"]])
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

    def test_helpful_ids_require_actual_successful_reads_and_retry_same_round(self):
        self.seed(2)
        transport=ScriptedTransport([
            completion(calls=[("read_evidence", {"question_ids":["q00"]})]),
            completion({"answer":"valid answer"}),
            completion({"answer":"valid answer","helpful_history_question_ids":["q01"]}),
            completion({"answer":"valid answer","helpful_history_question_ids":["q00","q00"]}),
            completion({"answer":"valid answer","helpful_history_question_ids":["q00"]})])
        result=self.cache(transport).query("new",FakeRAG(),request_id="helpful")
        self.assertEqual(result.source,"cache")
        self.assertEqual(result.helpful_history_question_ids,("q00",))
        self.assertEqual(self.docs.reads,[["d0"]])
        self.assertTrue(all(p==transport.chats[1] for p in transport.chats[1:]))
        stats=self.store.usage.snapshot(self.store.entries)
        self.assertEqual(stats["counts"]["q00"]["historical"],2)
        self.assertEqual(stats["counts"]["q01"]["historical"],1)
        second=ScriptedTransport()
        self.assertEqual(self.cache(second).query("new",FakeRAG(),request_id="helpful"),result)
        self.assertFalse(second.requests)
        self.assertEqual(stats,self.store.usage.snapshot(self.store.entries))

    def test_bad_attribution_exhausts_three_retries_without_helpful_count(self):
        self.seed(1)
        transport=ScriptedTransport([completion(calls=[("read_evidence",{"question_ids":["q00"]})])]+
                                    [completion({"answer":"valid answer"})]*4)
        rag=FakeRAG();result=self.cache(transport).query("new",rag)
        self.assertEqual(result.source,"rag");self.assertEqual(rag.calls,1)
        self.assertEqual(len(transport.chats),5)
        stats=self.store.usage.snapshot(self.store.entries)
        self.assertEqual(stats["counts"]["q00"]["historical"],1)
        self.assertEqual(len(stats["counts"]),2) # Only the real fallback admission.

    def test_null_answer_must_not_contain_helpful_field(self):
        self.seed(1)
        transport=ScriptedTransport([completion({"answer":None,"helpful_history_question_ids":[]}),
                                     completion({"answer":None})])
        result=self.cache(transport).query("new",FakeRAG())
        self.assertEqual(result.source,"rag");self.assertEqual(len(transport.chats),2)
        self.assertEqual(self.store.usage.snapshot(self.store.entries)["counts"]["q00"]["historical"],1)

    def test_shared_document_does_not_implicitly_credit_unread_question(self):
        self.seed(2,shared=True)
        transport=ScriptedTransport([completion(calls=[("read_evidence",{"question_ids":["q00"]})]),
            completion({"answer":"a","helpful_history_question_ids":["q01"]}),
            completion(calls=[("read_evidence",{"question_ids":["q01"]})]),
            completion({"answer":"a","helpful_history_question_ids":["q01"]})])
        result=self.cache(transport).query("new",FakeRAG())
        self.assertEqual(result.helpful_history_question_ids,("q01",))
        self.assertEqual(self.docs.reads,[["d0"],[]])
        counts=self.store.usage.snapshot(self.store.entries)["counts"]
        self.assertEqual(counts["q00"]["historical"],1);self.assertEqual(counts["q01"]["historical"],2)

    def test_resume_after_usage_transaction_does_not_double_count(self):
        self.seed(1)
        transport=ScriptedTransport([completion(calls=[("read_evidence",{"question_ids":["q00"]})]),
                                    completion({"answer":"a","helpful_history_question_ids":["q00"]})])
        original=self.store.usage.record_helpful
        def record(*args):
            original(*args)
            raise KeyboardInterrupt()
        with patch.object(self.store.usage,'record_helpful',record):
            with self.assertRaises(KeyboardInterrupt):self.cache(transport).query("new",FakeRAG(),request_id="crash")
        empty=ScriptedTransport()
        self.cache(empty).query("new",FakeRAG(),request_id="crash")
        self.assertFalse(empty.requests)
        self.assertEqual(self.store.usage.snapshot(self.store.entries)["counts"]["q00"]["historical"],2)

    def test_incomplete_provider_response_never_marks_read_or_counts(self):
        self.seed(1)
        transport=ScriptedTransport([completion(calls=[("read_evidence",{"question_ids":["q00"]})])])
        with patch.object(self.docs,'read_many',return_value=[]):
            with self.assertRaisesRegex(ValueError,'every requested'):self.cache(transport).query("new",FakeRAG())
        self.assertEqual(self.store.usage.snapshot(self.store.entries)["counts"]["q00"]["historical"],1)
