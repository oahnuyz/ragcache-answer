import json
from pathlib import Path
import tempfile
import unittest

from ragcache.adapters.reference import ReferenceBackend
from ragcache.service import CacheConfig, RAGCache
from ragcache.store import CacheStore
from ragcache.types import CacheEntry
from tests.helpers import ScriptedTransport, completion, no_match, select
from tests.test_cache import CountingDocuments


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
        cache = RAGCache(self.store, self.docs, transport.client(), config=config, run_directory=self.root)
        return cache, cache.query("current", rag, request_id=request_id)

    def test_question_only_exact_protocol(self):
        import hashlib
        from ragcache.agent import responses_payload
        t = ScriptedTransport([select("2")])
        _, r = self.query(t)
        self.assertEqual(r.answer, self.saved_answer)
        self.assertEqual(r.evidence, ())
        self.assertFalse(self.docs.reads)
        self.assertEqual(len(self.store.entries), 5)
        self.assertEqual(self.store.usage.snapshot(self.store.entries)["counts"]["b"]["page_utility_sum"], 1)
        req = t.chats[0]
        self.assertEqual(len(req["messages"]), 2)
        self.assertNotIn("answer.",json.dumps(req))
        self.assertEqual(req["tool_choice"],"required")
        self.assertFalse(req["parallel_tool_calls"])
        prompt = req["messages"][0]["content"]
        self.assertEqual(hashlib.sha256(prompt.encode()).hexdigest(),
                         "6e5938fd1fe977c5b21eb9b231632e98e11ea5f5e535381014d2fede8f01ecbd")
        rows = json.loads(req["messages"][1]["content"])["questions"]
        data = responses_payload("current",rows,model="gpt-6-sol")
        self.assertEqual(data["input"],req["messages"][1:])
        self.assertEqual(data["instructions"],prompt)
        self.assertEqual(data["reasoning"]["effort"],"xhigh")
        self.assertNotIn("previous_response_id",data)

    def test_one_way_only(self):
        t = ScriptedTransport([no_match(), select("1"), select("3")])
        _, r = self.query(t)
        self.assertEqual(r.answer, "Third answer.")
        self.assertEqual(t.chats[1], t.chats[2])
        self.assertNotIn("Question A?",json.dumps(t.chats[1]))
        self.assertEqual(len(t.chats[1]["messages"]), 2)
        self.assertEqual(r.helpful_history_question_ids, ("c",))

    def test_last_page_miss(self):
        from tests.test_cache import FakeRAG
        t = ScriptedTransport([no_match(), no_match()])
        _, r = self.query(t,rag=FakeRAG())
        self.assertTrue(r.exhausted_page_cap)
        self.assertEqual(r.source, "rag")

    def test_blank_unavailable_and_out_of_range(self):
        t = ScriptedTransport([no_match(), select("4"), select("5"), select("6"), select("3")])
        _, r = self.query(t, pages=3)
        self.assertEqual(r.answer, "Third answer.")
        self.assertEqual(len(t.chats), 5)

    def test_missing_and_deferred_answers(self):
        from ragcache.agent import CacheAgent
        from ragcache.trace import Trace
        for answer in [None, " ", "deferred_independent_distractor"]:
            t = ScriptedTransport([select("1"),select("2")])
            r = CacheAgent(t.client()).run("q", [CacheEntry("id","a",("d0",),answer),
                                                 self.store.entries["b"]], Trace())
            self.assertEqual(r.answer, self.saved_answer)
            self.assertEqual(len(t.chats),2)

    def test_invalid_calls(self):
        call = ("select_question", {"question_id":"2"})
        for bad in [completion(calls=[call,call],raw=""),completion(calls=[call],raw="text"),
                    completion(calls=[("read_answer",{})]),select(1),select("01"),select(None),
                    completion(calls=[("select_question", {"question_id":"2","extra":1})],raw="")]:
            t = ScriptedTransport([bad,select("2")])
            _, r = self.query(t,request_id=str(id(bad)))
            self.assertEqual(r.answer, self.saved_answer)
            self.assertEqual(len(t.chats), 2)
