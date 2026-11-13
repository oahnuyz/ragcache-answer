from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ir_cache.documents import MemoryDocumentProvider
from ir_cache.service import IRCache
from ir_cache.store import CacheStore
from ir_cache.trace import Trace
from ir_cache.types import RAGAnswer
from tests.helpers import ScriptedTransport


class CacheMetricsTests(unittest.TestCase):
    def test_hard_interruption_does_not_report_partial_cache_time_as_complete(self):
        trace = Trace()
        trace.emit('query_start')
        trace.emit('span_start', stage='cache_lookup_wall', span_id='interrupted')
        trace.emit('span_start', stage='cache_lookup_wall', span_id='resumed')
        trace.emit('span', stage='cache_lookup_wall', span_id='resumed', seconds=2)
        trace.emit('span', stage='cache_finalize_wall', seconds=1)
        own = trace.summary()['cache']
        self.assertEqual(own['known_total_seconds'], 3)
        self.assertEqual(own['incomplete_timing_segments'], 1)
        self.assertIsNone(own['total_seconds'])

    def test_backend_time_and_replayed_tokens_are_excluded_from_cache(self):
        clock = [0.0]

        class Backend:
            def answer(self, question, *, trace):
                clock[0] += 1000
                return RAGAnswer('answer', ('doc',), {'total_tokens': 9000})

        with tempfile.TemporaryDirectory() as directory:
            store = CacheStore(Path(directory) / 'cache.db', corpus_id='test', embedding_identity={'model': 'test'})
            cache = IRCache(store, MemoryDocumentProvider({'doc': 'text'}), ScriptedTransport().client())
            try:
                with patch('time.perf_counter', side_effect=lambda: clock[0]):
                    result = cache.query('question', Backend())
                self.assertEqual(result.metrics['known_total_tokens'], 9003)
                own = result.metrics['cache']
                self.assertEqual(own['known_total_tokens'], 3)
                self.assertEqual(own['requests'], 1)
                self.assertEqual(own['total_seconds'], 0)
                self.assertEqual(result.metrics['stage_seconds_sum']['rag_wall'], 1000)
            finally:
                store.close()

    def test_cache_retries_count_once_and_unknown_usage_is_not_zero(self):
        trace = Trace()
        trace.emit('query_start')
        for stage, accepted, total in [('cache_llm', False, 12), ('cache_llm', True, 8),
                                        ('rag_llm', True, 5000), ('query_embedding', False, None)]:
            call = trace.start_request(stage, {}, '/test')
            if total is not None:
                trace.emit('api_response', call_id=call,
                           response={'usage': {'prompt_tokens': total, 'completion_tokens': 0,
                                               'total_tokens': total}})
            trace.emit('api_decision', call_id=call, accepted=accepted)
        trace.emit('span', stage='cache_lookup_wall', seconds=5)
        trace.emit('span', stage='cache_agent_wall', seconds=4)
        trace.emit('span', stage='cache_document_read', seconds=1)
        trace.emit('span', stage='cache_finalize_wall', seconds=2)
        trace.emit('span', stage='put_wall', seconds=1)
        own = trace.summary()['cache']
        self.assertEqual(own['known_total_tokens'], 20)
        self.assertEqual(own['unknown_total_tokens_requests'], 1)
        self.assertIsNone(own['total_tokens'])
        self.assertEqual(own['total_seconds'], 7)


if __name__ == '__main__':
    unittest.main()
