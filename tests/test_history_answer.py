import json
from pathlib import Path
import tempfile
import unittest

from ir_cache.adapters.reference import ReferenceBackend
from ir_cache.service import CacheConfig, IRCache
from ir_cache.store import CacheStore
from ir_cache.types import CacheEntry
from tests.helpers import ScriptedTransport, completion
from tests.test_cache import CountingDocuments


def read_answers(*ids):
    return completion(calls=[("read_answer", {"question_ids": list(ids)})])


def select(question_id):
    return completion(calls=[("select_answer", {"question_id": question_id})])


def no_match():
    return completion(calls=[("no_reusable_answer", {})])


class HistoryAnswerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = CacheStore(self.root / "cache.db", embedding_identity={}, corpus_id="fixture")
        self.addCleanup(self.store.close)
        self.docs = CountingDocuments({key: "PRIVATE document body" for key in ("d0", "doc-A", "doc-B")})
        self.saved_answer = "  Original answer.\nSecond paragraph.  "
        for row in (
            CacheEntry("a", "Question A?", ("doc-A",), "First answer."),
            CacheEntry("b", "Question B?", ("doc-B",), self.saved_answer),
            CacheEntry("c", "Question C?", ("doc-A", "doc-B"), "Third answer."),
            CacheEntry("d", "Question D?", ("d0",), " \n"),
            CacheEntry("e", "Question E?", ("d0",)),
        ):
            self.store.put(row, [1, 0])

    def query(self, transport, *, pages=2, request_id="query", rag=None):
        config = CacheConfig(page_size=2, max_candidates=2 * pages)
        cache = IRCache(self.store, self.docs, transport.client(), config=config, run_directory=self.root)
        return cache, cache.query("current", rag, request_id=request_id)

    def assert_tools(self, transport, *expected):
        self.assertEqual([{tool["function"]["name"] for tool in call["tools"]} for call in transport.chats],
                         list(expected))

    def test_first_page_batch_returns_exactly_one_verbatim_answer(self):
        transport = ScriptedTransport([read_answers("a", "b"), select("b")])
        cache, result = self.query(transport)
        self.assertEqual((result.answer, result.helpful_history_question_ids), (self.saved_answer, ("b",)))
        self.assertEqual((result.source, result.pages_viewed, result.evidence, result.cache_entry_id),
                         ("cache", 1, (), None))
        self.assertFalse(self.docs.reads)
        self.assertEqual(len(transport.chats), 2)
        first, second = transport.chats
        self.assert_tools(transport, {"read_answer", "next_page"}, {"next_page", "select_answer"})
        page = json.loads(first["messages"][1]["content"])
        self.assertEqual(page["questions"], [{"id": "a", "question": "Question A?"},
                                             {"id": "b", "question": "Question B?"}])
        payload = json.loads(second["messages"][-1]["content"])
        self.assertEqual(payload, {"answers": [{"question_id": "a", "answer": "First answer."},
                                               {"question_id": "b", "answer": self.saved_answer}]})
        wire = json.dumps(transport.chats)
        for hidden in ("read_evidence", "doc-A", "doc-B", "PRIVATE document body", "Third answer."):
            self.assertNotIn(hidden, wire)
        counts = self.store.usage.snapshot(self.store.entries)["counts"]
        self.assertEqual((counts["a"]["historical"], counts["b"]["historical"]), (1, 2))
        self.assertEqual(cache._trace("queries", "query").load("query_state")["configuration"]["prompt"],
                         "ir-cache-bright-history-answer-v2-tools-en")

    def test_page_two_inherits_only_selected_entry_even_if_it_was_displayed_on_page_one(self):
        transport = ScriptedTransport([completion(calls=[("next_page", {})]), read_answers("c", "b", "d"),
                                       select("d"), select("b")])
        cache, result = self.query(transport)
        self.assertEqual(result.pages_viewed, 2)
        self.assertEqual(result.evidence, ("doc-B",))
        cached = self.store.entries[result.cache_entry_id]
        self.assertEqual((cached.answer, cached.evidence), (self.saved_answer, ("doc-B",)))
        self.assertEqual(cache.graph.question_node[cached.id], cache.graph.question_node["b"])
        self.assertEqual(result.helpful_history_question_ids, ("b",))
        self.assertEqual(transport.chats[-2], transport.chats[-1])
        self.assertFalse(self.docs.reads)

    def test_invalid_batch_has_no_partial_reads(self):
        transport = ScriptedTransport([read_answers("a", "c"), read_answers("a", "a"),
                                       read_answers(), read_answers("a", "b"), select("a")])
        cache, result = self.query(transport)
        self.assertTrue(all(p == transport.chats[0] for p in transport.chats[:4]))
        state = cache._trace("queries", "query").load("cache_state")
        self.assertEqual(state["read_question_ids"], ["a", "b"])
        self.assertEqual(result.helpful_history_question_ids, ("a",))

    def test_can_select_earlier_batch_after_continuing(self):
        transport = ScriptedTransport([read_answers("a"), completion(calls=[("next_page", {})]),
                                       read_answers("b", "c"), select("a")])
        _, result = self.query(transport)
        self.assertEqual((result.answer, result.pages_viewed, result.evidence),
                         ("First answer.", 2, ("doc-A",)))
        self.assertEqual(result.helpful_history_question_ids, ("a",))
        self.assertEqual(len(transport.chats), 4)
        self.assertFalse(self.docs.reads)

    def test_can_select_previously_read_answer_on_final_page_without_retry(self):
        transport = ScriptedTransport([read_answers("a", "b"), completion(calls=[("next_page", {})]),
                                       select("b")])
        _, result = self.query(transport)
        self.assertEqual((result.answer, result.pages_viewed, result.evidence),
                         (self.saved_answer, 2, ("doc-B",)))
        self.assertEqual(result.helpful_history_question_ids, ("b",))
        self.assertEqual(len(transport.chats), 3)
        self.assert_tools(transport, {"read_answer", "next_page"}, {"next_page", "select_answer"},
                          {"read_answer", "select_answer", "no_reusable_answer"})

    def test_can_select_answer_from_first_batch_on_same_page(self):
        transport = ScriptedTransport([read_answers("a"), read_answers("b"), select("a")])
        _, result = self.query(transport)
        self.assertEqual((result.answer, result.pages_viewed, result.evidence), ("First answer.", 1, ()))
        self.assertEqual(result.helpful_history_question_ids, ("a",))
        self.assertEqual(len(transport.chats), 3)
        self.assert_tools(transport, {"read_answer", "next_page"}, {"read_answer", "next_page", "select_answer"},
                          {"next_page", "select_answer"})

    def test_empty_answers_never_become_selectable(self):
        advance = completion(calls=[("next_page", {})])
        responses = [advance, read_answers("a", "d"), select("d"), advance,
                     select("d"), read_answers("e"), select("e"), select("a")]
        transport = ScriptedTransport(responses)
        cache, result = self.query(transport, pages=3)
        self.assertEqual(result.answer, "First answer.")
        trace = cache._trace("queries", "query")
        state = trace.load("cache_state")
        self.assertEqual(state["read_question_ids"], ["a"])
        self.assertEqual(state["inspected_answer_ids"], ["a", "d", "e"])
        rejections = [event["error"] for event in trace.events
                      if event["event"] == "api_decision" and event["accepted"] is False]
        self.assertEqual(rejections, ["InvalidOutput: Select only a non-empty stored answer you have read"] * 3)
        self.assertFalse(self.docs.reads)

    def test_cannot_read_same_answer_again_after_turning_page(self):
        advance = completion(calls=[("next_page", {})])
        transport = ScriptedTransport([read_answers("a"), advance, read_answers("a", "c"), select("a")])
        cache, result = self.query(transport)
        self.assertEqual(result.helpful_history_question_ids, ("a",))
        self.assertEqual(transport.chats[-2], transport.chats[-1])
        state = cache._trace("queries", "query").load("cache_state")
        self.assertEqual(state["read_question_ids"], ["a"])
        self.assertEqual(state["inspected_answer_ids"], ["a"])

    def test_exhaustion_and_missing_answers_replay_baseline(self):
        record = dict(question="current", identity={"version": 1}, answer="RISE answer", evidence=["doc-A"],
                      score=3, total_tokens=1000, input_tokens=900, output_tokens=100, iterations=8,
                      active_seconds=12)
        backend = ReferenceBackend({"current": record}, identity=record["identity"], fallback=None,
                                   documents=self.docs)
        advance = completion(calls=[("next_page", {})])
        transport = ScriptedTransport([advance, read_answers("d"), advance, read_answers("e"), no_match()])
        _, result = self.query(transport, pages=3, rag=backend)
        self.assertEqual((result.source, result.answer, result.evidence), ("rag", "RISE answer", ("doc-A",)))
        self.assertEqual((result.pages_viewed, result.helpful_history_question_ids), (3, ()))
        self.assertEqual(result.rag_metadata["score"], 3)
        self.assertEqual(result.rag_metadata["baseline"]["actual_rag_requests"], 0)
        for previous, qid in ((2, "d"), (4, "e")):
            payload = json.loads(transport.chats[previous]["messages"][-1]["content"])
            self.assertEqual(payload["answers"], [{"question_id": qid, "answer": None}])
        self.assert_tools(transport, {"read_answer", "next_page"}, {"read_answer", "next_page"},
                          {"read_answer", "next_page"}, {"read_answer", "no_reusable_answer"},
                          {"read_answer", "no_reusable_answer"})

    def test_one_page_refusal_is_available_and_finishes_without_an_extra_request(self):
        record = dict(question="current", identity={"version": 1}, answer="RISE answer", evidence=["doc-A"],
                      score=3, total_tokens=1000, input_tokens=900, output_tokens=100, iterations=8,
                      active_seconds=12)
        backend = ReferenceBackend({"current": record}, identity=record["identity"], fallback=None,
                                   documents=self.docs)
        transport = ScriptedTransport([read_answers(), no_match()])
        _, result = self.query(transport, pages=1, rag=backend)
        self.assertEqual((result.source, result.pages_viewed), ("rag", 1))
        self.assert_tools(transport, {"read_answer", "no_reusable_answer"}, {"read_answer", "no_reusable_answer"})

    def test_reading_only_empty_answers_leaves_refusal_as_the_only_tool(self):
        record = dict(question="current", identity={"version": 1}, answer="RISE answer", evidence=["doc-A"],
                      score=3, total_tokens=1000, input_tokens=900, output_tokens=100, iterations=8,
                      active_seconds=12)
        backend = ReferenceBackend({"current": record}, identity=record["identity"], fallback=None,
                                   documents=self.docs)
        self.store.delete_many(("a", "b", "c"))
        transport = ScriptedTransport([read_answers("d", "e"), select("e"), no_match()])
        _, result = self.query(transport, pages=1, rag=backend)
        self.assertEqual(result.source, "rag")
        self.assert_tools(transport, {"read_answer", "no_reusable_answer"}, {"no_reusable_answer"},
                          {"no_reusable_answer"})

    def test_refuses_text_json_mixed_tools_and_early_refusal(self):
        transport = ScriptedTransport([completion({"selected_question_id": None}), no_match(),
                                       completion(calls=[("read_answer", {"question_ids": ["a"]}),
                                                         ("next_page", {})]),
                                       read_answers("a"), select("a")])
        _, result = self.query(transport)
        self.assertEqual(result.answer, "First answer.")
        self.assertTrue(all(p == transport.chats[0] for p in transport.chats[:4]))

    def test_selection_refuses_unread_ids_and_invalid_arguments(self):
        transport = ScriptedTransport([read_answers("b"), select("a"), select(["a", "b"]),
                                       completion(calls=[("select_answer", {"question_id": "b",
                                                                             "answer": "rewritten"})]),
                                       select("b")])
        _, result = self.query(transport)
        self.assertEqual(result.answer, self.saved_answer)
        self.assertTrue(all(p == transport.chats[-1] for p in transport.chats[-4:]))

    def test_interrupted_batch_resumes_without_rereading_or_double_credit(self):
        first = ScriptedTransport([read_answers("a", "b"), KeyboardInterrupt()])
        with self.assertRaises(KeyboardInterrupt):
            self.query(first)
        with self.assertRaisesRegex(ValueError, "different question or configuration"):
            IRCache(self.store, self.docs, first.client(), run_directory=self.root).query("current", request_id="query")
        resumed = ScriptedTransport([select("b")])
        _, result = self.query(resumed)
        completed = ScriptedTransport()
        _, again = self.query(completed)
        self.assertEqual(again, result)
        self.assertEqual(len(resumed.requests), 1)
        self.assertEqual(completed.requests, [])
        self.assertEqual(self.store.usage.snapshot(self.store.entries)["counts"]["b"]["historical"], 2)
