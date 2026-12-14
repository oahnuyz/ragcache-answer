from pathlib import Path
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
        self.assertEqual(self.store.db.execute('SELECT historical,recent FROM usage_counts WHERE id="a"').fetchone(),(411,0))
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
        self.add('a');self.add('b')
        with self.store.db:
            for name in ('usage_events','usage_fifo','usage_counts'):self.store.db.execute('DELETE FROM '+name)
        with self.assertRaisesRegex(ValueError,'initialization'):self.snapshot()
        events=[{'event_id':'admission:'+i,'source':'admission','ids':[i]} for i in ('b','a')]
        events.append({'event_id':'old-q','source':'backfill_helpful','ids':['a'],
                       'hit_page':2,'route':'cache','success':True,'read_ids':['a'],'attribution_reference':'audit:q'})
        self.assertTrue(self.store.usage.initialize(events,provenance={'log_sha256':'fixture','cutoff':'before-qa'}))
        self.assertEqual(self.snapshot()['fifo'],['b','a','a'])
        self.assertFalse(self.store.usage.initialize(events,provenance={'log_sha256':'fixture','cutoff':'before-qa'}))
        with self.assertRaises(ValueError):self.store.usage.initialize(events,provenance={'other':'log'})

    def test_invalid_backfill_rolls_back_entire_import(self):
        self.add('a')
        with self.store.db:
            for name in ('usage_events','usage_fifo','usage_counts'):self.store.db.execute('DELETE FROM '+name)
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
