from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ragcache.store import CacheStore
from ragcache.types import CacheEntry


class UsageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.path=Path(self.temp.name)/'db'
        self.store=CacheStore(self.path,embedding_identity={},corpus_id='test')
    def tearDown(self):
        self.store.close();self.temp.cleanup()
    def add(self,i):
        return self.store.put(CacheEntry(i,i,('d',)),[1,0])
    def snapshot(self):return self.store.usage.snapshot(self.store.entries)

    def test_admission_helpful_idempotence_and_dedup(self):
        self.add('a');self.add('b');self.assertFalse(self.add('a'))
        self.store.usage.record_helpful('q',['a','a','b'], 1)
        self.assertFalse(self.store.usage.record_helpful('q',['b','a'], 1))
        s=self.snapshot()
        self.assertEqual(s['fifo'],['a','b','a','b'])
        self.assertEqual(s['counts']['a'],{'historical':2,'recent':2,'page_utility_sum':1})
        with self.assertRaises(ValueError):self.store.usage.record_helpful('q',['a'], 1)
        self.assertEqual(self.snapshot(),s)

    def test_window_200_evicts_ids_not_queries(self):
        self.add('a');self.add('b')
        for j in range(210):self.store.usage.record_helpful(str(j),['a','b'],1)
        s=self.snapshot();self.assertEqual(s['n'],200)
        self.assertEqual(s['counts']['a'],{'historical':211,'recent':100,'page_utility_sum':210})
        self.assertEqual(s['counts']['b'],{'historical':211,'recent':100,'page_utility_sum':210})

    def test_delete_purges_without_refill_or_transfer(self):
        self.add('a');self.add('b')
        for j in range(410):self.store.usage.record_helpful(str(j),['a'],1)
        self.store.delete_many(['a'])
        s=self.snapshot();self.assertEqual(s['n'],0)
        self.assertEqual(s['counts']['b'],{'historical':1,'recent':0,'page_utility_sum':0})
        self.assertEqual(self.store.db.execute('SELECT historical FROM usage_counts WHERE id=?', ('a',)).fetchone(), (411,))
        self.assertEqual(self.store.usage._window.recent['a'], 0)
        with self.assertRaises(ValueError):self.store.usage.record_helpful('deleted',['a'], 1)

    def test_restart_preserves_counts_fifo_and_receipts(self):
        self.add('a');self.store.usage.record_helpful('q',['a'], 1);before=self.snapshot()
        self.store.close();self.store=CacheStore(self.path,embedding_identity={},corpus_id='test')
        self.assertEqual(before,self.snapshot())
        self.assertFalse(self.store.usage.record_helpful('q',['a'], 1))

    def test_admission_failure_rolls_back_entry_and_usage(self):
        original=self.store.usage._append
        def append(*args):original(*args);raise RuntimeError('crash')
        with patch.object(self.store.usage,'_append',append):
            with self.assertRaises(RuntimeError):self.add('a')
        self.assertEqual(len(self.store.entries),0)
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM entries').fetchone()[0],0)
        self.assertEqual(self.snapshot()['n'],0)

    def test_legacy_requires_audited_init_and_no_invented_counts(self):
        self.insert_untracked('a', 'b')
        with self.assertRaisesRegex(ValueError,'initialization'):self.snapshot()
        events=[{'event_id':'admission:'+i,'source':'admission','ids':[i]} for i in ('b','a')]
        events.append({'event_id':'old-q','source':'backfill_helpful','ids':['a'],
                       'hit_page':2,'route':'cache','success':True,'read_ids':['a'],'attribution_reference':'audit:q'})
        self.assertTrue(self.store.usage.initialize(events,provenance={'log_sha256':'fixture','cutoff':'before-qa'}))
        self.assertEqual(self.snapshot()['fifo'],['b','a','a'])
        self.assertFalse(self.store.usage.initialize(events,provenance={'log_sha256':'fixture','cutoff':'before-qa'}))
        with self.assertRaises(ValueError):self.store.usage.initialize(events,provenance={'other':'log'})

    def test_invalid_backfill_rolls_back_entire_import(self):
        self.insert_untracked('a')
        events=[{'event_id':'admission:a','source':'admission','ids':['a']},
                {'event_id':'q','source':'backfill_helpful','ids':['a'],'route':'rag','success':True,
                 'read_ids':['a'],'attribution_reference':'audit'}]
        with self.assertRaisesRegex(ValueError,'backfill'):self.store.usage.initialize(events,provenance={'log':'x'})
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM usage_counts').fetchone()[0],0)

    def test_delete_receipt_and_fifo_atomic(self):
        self.add('a');self.add('b')
        revision=self.store.usage.revision
        with self.assertRaises(RuntimeError):self.store.delete_many(['a'],expected_usage_revision=revision+1)
        self.assertEqual(self.snapshot()['fifo'],['a','b'])
        self.store.delete_many(['a'],expected_usage_revision=revision,compaction_id='x')
        self.assertIsNotNone(self.store.compaction_revision('x'))
        self.assertEqual(self.snapshot()['fifo'],['b'])

    def insert_untracked(self, *ids):
        """Simulate imported entries without manufacturing usage receipts."""
        import json
        with self.store.db:
            for i in ids:
                record = json.dumps(dict(id=i, question=i, evidence=["d"]))
                self.store.db.execute("INSERT INTO entries VALUES (?,?,?)", (i, record, bytes(4)))
        self.reopen()

    def reopen(self):
        self.store.close()
        self.store = CacheStore(self.path, embedding_identity={}, corpus_id="test")

    def test_periodic_checkpoint_and_bad_checksum_rebuild_with_purge(self):
        self.add("a")
        self.add("b")
        for j in range(998):
            self.store.usage.record_helpful(str(j), ["a", "b"], 2)
        self.assertEqual(self.store.usage._saved, 1000)
        self.store.delete_many(["a"])
        self.store.usage.record_helpful("next", ["b"], 4)
        expected = self.snapshot()
        self.assertEqual(expected["fifo"], ["b"] * 101)
        self.assertEqual(expected["counts"]["b"]["page_utility_sum"], 499.25)
        self.store.close()
        db = sqlite3.connect(self.path)
        with db:
            db.execute("UPDATE usage_checkpoint SET data=x'00'")
        db.close()
        self.reopen()
        self.assertEqual(self.snapshot(), expected)
        self.assertEqual(self.store.usage._saved, 0)
        self.reopen()
        self.assertEqual(self.store.usage._saved, 1002)
        self.assertEqual(self.snapshot(), expected)

    def test_crash_after_commit_before_window_publication(self):
        self.add("a")
        self.add("b")
        self.store.close()
        program = """
import os, sys
from ragcache.store import CacheStore
s = CacheStore(sys.argv[1], embedding_identity={}, corpus_id="test")
s.delete_many(["b"])
s.usage._publish = lambda change: os._exit(37)
s.usage.record_helpful("q", ["a"], 4)
"""
        result = subprocess.run([sys.executable, "-B", "-c", program, str(self.path)],
                                cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(result.returncode, 37)
        self.reopen()
        self.assertEqual(self.snapshot()["fifo"], ["a", "a"])
        self.assertEqual(self.snapshot()["counts"], {"a": {"historical": 2, "recent": 2, "page_utility_sum": .25}})
        self.assertFalse(self.store.usage.record_helpful("q", ["a"], 4))
        with self.assertRaises(ValueError):
            self.add("b")
        self.assertNotIn("b", self.store.entries)

    def test_failed_purge_and_helpful_do_not_leak_into_window(self):
        self.add("a")
        self.store.delete_many([], compaction_id="used")
        before = self.snapshot()
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.delete_many(["a"], compaction_id="used")
        self.store.db.execute("""CREATE TRIGGER abort_use BEFORE INSERT ON usage_events
                              BEGIN SELECT RAISE(ABORT, 'injected failure'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.usage.record_helpful("q", ["a"], 2)
        self.assertEqual(self.snapshot(), before)
        self.reopen()
        self.assertEqual(self.snapshot(), before)
        self.assertIn("a", self.store.entries)

    def test_stale_connection_cannot_overwrite_checkpoint_or_publish(self):
        self.add("a")
        other = CacheStore(self.path, embedding_identity={}, corpus_id="test")
        try:
            other.usage.record_helpful("q", ["a"], 3)
        finally:
            other.close()
        with self.assertRaisesRegex(RuntimeError, "reopen"):
            self.add("b")
        with self.assertRaisesRegex(RuntimeError, "reopen"):
            self.snapshot()
        self.reopen()
        self.assertEqual(self.store.usage._saved, 2)
        self.assertEqual(self.snapshot()["fifo"], ["a", "a"])
        self.assertNotIn("b", self.store.entries)

    def test_checkpoint_failure_does_not_roll_back_committed_admission(self):
        with patch("ragcache.usage._CHECKPOINT_INTERVAL", 1), \
                patch.object(self.store.usage, "checkpoint", side_effect=sqlite3.OperationalError("busy")), \
                self.assertLogs("ragcache.usage", level="WARNING"):
            self.assertTrue(self.add("a"))
        self.assertEqual(self.snapshot()["fifo"], ["a"])
        self.reopen()
        self.assertEqual(self.snapshot()["fifo"], ["a"])
