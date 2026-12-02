from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from ragcache.adapters.reference import ReferenceBackend
from ragcache.documents import MemoryDocumentProvider
from ragcache.service import RAGCache
from ragcache.store import CacheStore
from ragcache.trace import Trace
from ragcache.types import CacheEntry, RAGAnswer
from tests.helpers import ScriptedTransport, read_answers, select


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.docs=MemoryDocumentProvider({'d':'fact'})
        self.identity={'corpus':'c','rag_model':'m','prompt':'p','judge':'j'}
        self.record={'question':'q','identity':self.identity,'answer':'historical answer','evidence':['d'],
                     'score':3,'total_tokens':1000,'input_tokens':900,'output_tokens':100,
                     'iterations':20,'active_seconds':80}
        self.calls=0
        owner=self
        class Real:
            def answer(self,question,*,trace):
                owner.calls+=1
                return RAGAnswer('real answer',('d',),{'total_tokens':50})
        self.real=Real()
    def backend(self,records):return ReferenceBackend(records,identity=self.identity,fallback=self.real,documents=self.docs)
    def test_reuses_answer_score_all_cost_time_without_real_calls(self):
        trace=Trace();r=self.backend({'q':self.record}).answer('q',trace=trace)
        self.assertEqual(r.answer,'historical answer');self.assertEqual(r.metadata['score'],3)
        self.assertEqual((r.metadata['total_tokens'],r.metadata['iterations'],r.metadata['active_seconds']),(1000,20,80))
        self.assertEqual(r.metadata['baseline']['actual_rag_requests'],0);self.assertEqual(self.calls,0)
    def test_missing_falls_back_and_preserves_marker(self):
        backend=self.backend({});trace=Trace();r=backend.answer('q',trace=trace)
        self.assertEqual(r.answer,'real answer');self.assertEqual(r.metadata['baseline']['status'],'missing')
        self.assertNotIn('score',r.metadata);self.assertEqual(self.calls,1)
        self.assertEqual(backend.answer('q',trace=trace),r);self.assertEqual(self.calls,1)
    def test_incompatible_variants_use_real_backend(self):
        for field,value in [('identity',{}),('question','different'),('score',None),('evidence',['unknown']),('answer',None)]:
            record={**self.record,field:value}
            with self.subTest(field=field):
                r=self.backend({'q':record}).answer('q',trace=Trace())
                self.assertEqual(r.metadata['baseline']['status'],'incompatible')
        self.assertEqual(self.calls,5)
    def test_record_is_immutable_and_checkpoint_checks_identity(self):
        record=deepcopy(self.record);backend=self.backend({'q':record});record['score']=0
        trace=Trace();self.assertEqual(backend.answer('q',trace=trace).metadata['score'],3)
        with self.assertRaises(ValueError):self.backend({'q':record}).answer('q',trace=trace)
    def test_unknown_usage_remains_unknown(self):
        record={**self.record,'total_tokens':None,'input_tokens':None}
        r=self.backend({'q':record}).answer('q',trace=Trace())
        self.assertIsNone(r.metadata['total_tokens'])
        self.assertIsNone(r.metadata['external_usage']['input_tokens'])
    def test_cache_hit_never_replays_baseline_or_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            store=CacheStore(Path(tmp)/'db',embedding_identity={},corpus_id='c')
            try:
                store.put(CacheEntry('a','q',('d',),'cache answer'),[1,0])
                transport=ScriptedTransport([read_answers('a'), select('a')])
                cache=RAGCache(store,self.docs,transport.client())
                r=cache.query('q',self.backend({'q':self.record}))
                self.assertEqual(r.answer,'cache answer');self.assertEqual(r.rag_metadata,{})
                self.assertEqual(r.metrics['known_total_tokens'],17);self.assertEqual(self.calls,0)
            finally:store.close()
    def test_fallback_query_retains_cache_cost_and_exposes_grade(self):
        with tempfile.TemporaryDirectory() as tmp:
            store=CacheStore(Path(tmp)/'db',embedding_identity={},corpus_id='c')
            try:
                cache=RAGCache(store,self.docs,ScriptedTransport().client())
                r=cache.query('q',self.backend({'q':self.record}))
                self.assertEqual(r.rag_metadata['score'],3)
                self.assertEqual(r.metrics['known_total_tokens'],1003)
                self.assertEqual(r.metrics['cache']['known_total_tokens'],3)
                self.assertEqual(self.calls,0)
            finally:store.close()

    def test_missing_file_or_invalid_file_mark_real_fallback(self):
        for error,status in [('baseline file missing','missing'),('incompatible baseline file: invalid JSON','incompatible')]:
            backend=ReferenceBackend({},identity=self.identity,fallback=self.real,documents=self.docs,availability_error=error)
            result=backend.answer('q',trace=Trace())
            self.assertEqual(result.metadata['baseline']['status'],status)
            self.assertEqual(result.metadata['baseline']['reason'],error)
        self.assertEqual(self.calls,2)

    def test_configuration_missing_baseline_file_uses_configured_real_backend(self):
        import json
        from unittest.mock import patch
        from ragcache.configuration import open_cache
        project=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            config={'models':{},'manifest':str(project/'examples/documents.jsonl'),
                    'corpus_id':'fixture','database':'cache.db','run_directory':'traces',
                    'rise':{'repository':'unused','index_directory':'unused'},
                    'baseline':{'records':'missing.json','identity':self.identity}}
            path=Path(tmp)/'config.json';path.write_text(json.dumps(config))
            with patch('ragcache.configuration.RISEBackend',return_value=self.real):
                cache,backend=open_cache(str(path),require_key=False)
            try:
                result=backend.answer('q',trace=Trace())
                self.assertEqual(result.metadata['baseline']['status'],'missing')
                self.assertEqual(self.calls,1)
            finally:cache.store.close()

    def test_offline_fixture_demo_includes_usage_and_new_compaction(self):
        from ragcache.demo import run_demo
        with tempfile.TemporaryDirectory() as tmp:
            result=run_demo(tmp)
        self.assertEqual(result['mode'],'offline_fixture')
        self.assertEqual((result['compaction']['before'], result['compaction']['after']), (5, 2))
        self.assertEqual(result['compaction']['metrics']['packed_dispatches'], 1)
        self.assertEqual(len(result['cache_query']['helpful_history_question_ids']),1)
