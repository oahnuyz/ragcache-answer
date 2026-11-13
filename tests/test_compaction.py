from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

from ir_cache.compaction import compact
from ir_cache.lng import LNG
from ir_cache.store import CacheStore
from ir_cache.trace import Trace
from ir_cache.types import CacheEntry
from tests.helpers import ScriptedTransport, completion


class CompactionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = CacheStore(self.root / "cache.db", embedding_identity={}, corpus_id="test")
        self.graph = LNG()

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def add(self, question, evidence):
        self.store.put(CacheEntry(question, "Question " + question, tuple(evidence)), [1, 0])
        self.graph.add(question, evidence)

    def test_node_mode_runs_independent_batches_concurrently(self):
        for q, e in [("a1", ["a"]), ("a2", ["a"]), ("b1", ["b"]), ("b2", ["b"])]:
            self.add(q, e)
        barrier = Barrier(2)

        def handler(payload):
            barrier.wait(timeout=3)
            rows = json.loads(payload["messages"][-1]["content"])
            return completion([rows[0]["id"]])

        transport = ScriptedTransport(handler=handler)
        result = compact(self.store, self.graph, transport.client(), expand=False, workers=2)
        self.assertEqual((result.before, result.after, result.groups, result.llm_batches), (4, 2, 1, 2))
        self.assertEqual(len(self.graph.nodes), 2)
        self.assertEqual(result.metrics["api"]["compact_llm"]["known_total_tokens"], 14)

    def test_empty_center_is_skipped_despite_surviving_neighbor(self):
        self.add("small", ["a"])
        self.add("large", ["a", "b"])
        first_center, second_center = sorted(self.graph.nodes)
        kept = next(iter(self.graph.nodes[first_center].questions))
        transport = ScriptedTransport([completion([kept])])
        result = compact(self.store, self.graph, transport.client(), expand=True)
        self.assertEqual(result.llm_batches, 1)
        self.assertEqual(result.skipped_centers, [second_center])
        self.assertEqual(set(self.store.entries), {kept})
        self.assertEqual(set(self.graph.question_node), {kept})

    def test_invalid_keep_set_retries_and_preserves_batch(self):
        self.add("a1", ["a"])
        self.add("a2", ["a"])
        transport = ScriptedTransport([completion([])] * 4)
        result = compact(self.store, self.graph, transport.client(), expand=False)
        self.assertEqual(result.before, result.after)
        self.assertEqual(len(result.failed_centers), 1)
        self.assertEqual(len(transport.chats), 4)
        self.assertEqual(result.metrics["api"]["compact_llm"]["discarded_known_total_tokens"], 28)

    def test_representative_keeps_its_original_evidence_set(self):
        self.add("small", ["a"])
        self.add("large", ["a", "b"])
        transport = ScriptedTransport([completion(["small"])])
        compact(self.store, self.graph, transport.client(), expand=True)
        self.assertEqual(self.store.entries["small"].evidence, ("a",))

    def test_completed_compaction_can_be_reopened_without_calls(self):
        self.add("a1", ["a"])
        self.add("a2", ["a"])
        first = compact(self.store, self.graph, ScriptedTransport([completion(["a1"])]).client(), trace=Trace(self.root / "trace"))
        transport = ScriptedTransport()
        second = compact(self.store, self.graph, transport.client(), trace=Trace(self.root / "trace"))
        self.assertEqual(asdict(first), asdict(second))
        self.assertFalse(transport.requests)

    def test_concurrent_database_change_aborts_delete_commit(self):
        self.add("a1", ["a"])
        self.add("a2", ["a"])

        def handler(payload):
            other = CacheStore(self.root / "cache.db", embedding_identity={}, corpus_id="test")
            try:
                other.put(CacheEntry("new", "new", ("b",)), [0, 1])
            finally:
                other.close()
            return completion(["a1"])

        with self.assertRaisesRegex(RuntimeError, "changed during compaction"):
            compact(self.store, self.graph, ScriptedTransport(handler=handler).client())
        self.assertEqual(set(self.store.entries), {"a1", "a2"})

    def test_resume_after_database_commit_before_graph_update(self):
        self.add("a1", ["a"])
        self.add("a2", ["a"])
        transport = ScriptedTransport([completion(["a1"])])
        with patch.object(self.graph, "remove", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                compact(self.store, self.graph, transport.client(), trace=Trace(self.root / "trace"))
        self.store.close()
        self.store = CacheStore(self.root / "cache.db", embedding_identity={}, corpus_id="test")
        self.graph = LNG()
        for entry in self.store.entries.values():
            self.graph.add(entry.id, entry.evidence)
        result = compact(self.store, self.graph, transport.client(), trace=Trace(self.root / "trace"))
        self.assertEqual((result.before, result.after), (2, 1))
        self.assertEqual(len(transport.chats), 1)
        self.assertEqual(set(self.graph.question_node), {"a1"})

    def test_no_deletions_completed_run_is_also_idempotent(self):
        self.add("a1", ["a"])
        self.add("a2", ["a"])
        transport = ScriptedTransport([completion(["a1", "a2"])])
        first = compact(self.store, self.graph, transport.client(), trace=Trace(self.root / "trace"))
        second = compact(self.store, self.graph, transport.client(), trace=Trace(self.root / "trace"))
        self.assertEqual(asdict(first), asdict(second))
        self.assertEqual(len(transport.chats), 1)
