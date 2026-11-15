from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
from threading import Barrier, Event, Lock
import time
import unittest
from unittest.mock import patch

from ir_cache.compaction import compact, CompactionFailed, validate_groups, _Run, _ReadyQueue
from ir_cache.lng import LNG
from ir_cache.models import InvalidOutput
from ir_cache.store import CacheStore
from ir_cache.trace import Trace
from ir_cache.types import CacheEntry
from tests.helpers import ScriptedTransport, completion


def groups(value=()):
    return completion({'equivalent_groups': list(value)})


def all_same(payload):
    ids = [r['id'] for r in json.loads(payload['messages'][-1]['content'])['questions']]
    return groups([ids])


class CompactionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = CacheStore(self.root / 'cache.db', embedding_identity={}, corpus_id='test')
        self.graph = LNG()

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def add(self, question, evidence):
        self.store.put(CacheEntry(question, 'Question ' + question, tuple(evidence)), [1, 0])
        self.graph.add(question, evidence)

    def test_node_pool_and_keep_two(self):
        for prefix in 'ab':
            for j in range(3):
                self.add(prefix + str(j), [prefix])
        barrier = Barrier(2)
        def handler(payload):
            barrier.wait(timeout=3)
            return all_same(payload)
        result = compact(self.store, self.graph, ScriptedTransport(handler=handler).client(), expand=False, workers=2)
        self.assertEqual((result.before, result.after, result.llm_batches), (6, 4, 2))
        self.assertEqual(set(self.store.entries), {'a0','a1','b0','b1'})
        self.assertEqual(result.metrics['known_total_tokens'], 14)
        self.assertEqual(self.store.usage.snapshot(self.store.entries)['n'], 4)

    def test_singleton_isolated_no_call(self):
        self.add('a', ['a'])
        transport = ScriptedTransport()
        result = compact(self.store, self.graph, transport.client())
        self.assertEqual(result.after, 1)
        self.assertFalse(transport.requests)

    def test_fixed_edges_not_centers(self):
        for j in range(4):
            self.add(str(j), list('abcd'[:j+1]))
        transport = ScriptedTransport(handler=lambda _: groups())
        result = compact(self.store, self.graph, transport.client())
        self.assertEqual(result.llm_batches, 3)
        self.assertEqual(result.after, 4)

    def test_edges_start_before_unrelated_long_node_finishes(self):
        self.add('a', ['a']); self.add('b', ['a','b'])
        for j in range(3): self.add('slow' + str(j), ['z'])
        edge_started = Event()
        def handler(payload):
            data = json.loads(payload['messages'][-1]['content'])
            if len(data['questions']) == 3:
                self.assertTrue(edge_started.wait(3), 'edge was blocked by unrelated node')
            else: edge_started.set()
            return groups()
        compact(self.store, self.graph, ScriptedTransport(handler=handler).client(), workers=2)
        self.assertTrue(edge_started.is_set())

    def test_incident_edges_share_pool_and_merge_before_pruning(self):
        for i, e in [('a',['a']),('b',['a','b']),('c',['a','b','c'])]: self.add(i,e)
        barrier = Barrier(2)
        def handler(payload):
            barrier.wait(timeout=3)
            return all_same(payload)
        transport = ScriptedTransport(handler=handler)
        trace = Trace(self.root/'trace')
        result = compact(self.store,self.graph,transport.client(), workers=2,trace=trace)
        self.assertEqual(result.after,2)
        self.assertEqual(set(self.store.entries), {'a','b'})
        events=trace.events
        deletion=next(i for i,e in enumerate(events) if e['event']=='compact_logical_delete')
        accepted=[i for i,e in enumerate(events) if e['event']=='compact_task_accepted']
        self.assertTrue(all(i < deletion for i in accepted))

    def test_empty_endpoint_skips_edge_without_two_hop_reconnection(self):
        # B has two synonymous questions, A has the preferred pair; edge A-B
        # empties B, and B-C must be skipped. No extra A-C comparison is added.
        for q,e in [('a1',['a']),('a2',['a']),('b1',['a','b']),('b2',['a','b']),('c',['a','b','c'])]: self.add(q,e)
        for j in range(3): self.store.usage.record_helpful('boost'+str(j),['a1','a2'])
        # Force A-B before B-C with larger displayed input: A's questions are
        # distinct in its internal result, B's pair is also distinct.
        def handler(payload):
            data=json.loads(payload['messages'][-1]['content'])
            return all_same(payload) if 'partitions' in data else groups()
        transport=ScriptedTransport(handler=handler)
        result=compact(self.store,self.graph,transport.client(),workers=1)
        self.assertEqual(set(self.store.entries),{'a1','a2','c'})
        self.assertEqual(result.llm_batches,3)

    def test_large_node_chunks_once_then_one_uncapped_merge(self):
        for j in range(60): self.add(f'q{j:03d}', ['a'])
        transport=ScriptedTransport(handler=lambda _: groups())
        result=compact(self.store,self.graph,transport.client(),workers=3)
        inputs=[json.loads(p['messages'][-1]['content']) for p in transport.chats]
        self.assertEqual(sorted(len(v['questions']) for v in inputs),[10,25,25,60])
        merge=next(v for v in inputs if 'partitions' in v)
        self.assertEqual([len(p['question_ids']) for p in merge['partitions']],[25,25,10])
        self.assertEqual(result.after,60)
        self.assertEqual(result.llm_batches,4)

    def test_hidden_chunk_members_survive_until_final_group_ranking(self):
        for j in range(30): self.add(f'q{j:03d}', ['a'])
        trace=Trace(self.root/'trace')
        transport=ScriptedTransport(handler=all_same)
        result=compact(self.store,self.graph,transport.client(),workers=2,trace=trace)
        self.assertEqual(result.after,2)
        tasks=trace.load('compact_state')['tasks']
        merge=next(t for t in tasks.values() if t['kind']=='merge')
        self.assertEqual(len(merge['snapshot']['mapping']),2)
        self.assertEqual(sorted(len(v['members']) for v in merge['snapshot']['mapping'].values()),[5,25])
        self.assertEqual(set(self.store.entries),{'q000','q001'})
        deleted=[e for e in trace.events if e['event']=='compact_logical_delete']
        self.assertEqual(len(deleted),1)
        self.assertEqual(len(deleted[0]['ranking']['members']),30)

    def test_edge_exposes_one_proxy_and_expands_retained_members(self):
        for q,e in [('a1',['a']),('a2',['a']),('a3',['a']),('b',['a','b'])]: self.add(q,e)
        trace=Trace(self.root/'trace')
        result=compact(self.store,self.graph,ScriptedTransport(handler=all_same).client(),trace=trace)
        edge=next(t for t in trace.load('compact_state')['tasks'].values() if t['kind']=='edge')
        self.assertEqual(sorted(len(v['members']) for v in edge['snapshot']['mapping'].values()),[1,2])
        self.assertEqual(result.after,2)
        self.assertEqual(self.store.entries['a1'].evidence,('a',))

    def test_failure_window_no_commit_no_automatic_budget_reset(self):
        for q in ('a','b','c'): self.add(q,['a'])
        trace=Trace(self.root/'trace')
        transport=ScriptedTransport([completion({'bad':[]})]*4)
        with self.assertRaises(CompactionFailed): compact(self.store,self.graph,transport.client(),trace=trace)
        self.assertEqual(len(transport.chats),4)
        self.assertTrue(all(p==transport.chats[0] for p in transport.chats))
        self.assertEqual(len(self.store.entries),3)
        empty=ScriptedTransport()
        with self.assertRaises(CompactionFailed): compact(self.store,self.graph,empty.client(),trace=Trace(self.root/'trace'))
        self.assertFalse(empty.requests)
        resumed=ScriptedTransport(handler=all_same)
        result=compact(self.store,self.graph,resumed.client(),trace=Trace(self.root/'trace'),retry_failed=True)
        self.assertEqual(len(resumed.chats),1)
        self.assertEqual(result.after,2)
        self.assertEqual(result.metrics['known_total_tokens'],35)

    def test_successful_tasks_not_repeated_after_failed_sibling(self):
        for p in 'ab':
            for j in range(3): self.add(p+str(j),[p])
        def handler(payload):
            data=json.loads(payload['messages'][-1]['content'])
            return all_same(payload) if 'a0' in data['questions'][0]['question'] else completion([])
        trace=Trace(self.root/'trace')
        with self.assertRaises(CompactionFailed): compact(self.store,self.graph,ScriptedTransport(handler=handler).client(),trace=trace,workers=2)
        self.assertEqual(len(self.store.entries),6)
        resumed=ScriptedTransport(handler=all_same)
        result=compact(self.store,self.graph,resumed.client(),trace=Trace(self.root/'trace'),workers=2,retry_failed=True)
        self.assertEqual(len(resumed.chats),1)
        self.assertEqual(result.after,4)

    def test_completed_run_reopens_without_requests(self):
        for q in ('a','b','c'): self.add(q,['a'])
        first=compact(self.store,self.graph,ScriptedTransport(handler=all_same).client(),trace=Trace(self.root/'trace'))
        transport=ScriptedTransport()
        second=compact(self.store,self.graph,transport.client(),trace=Trace(self.root/'trace'))
        self.assertEqual(asdict(first),asdict(second)); self.assertFalse(transport.requests)

    def test_commit_receipt_recovers_graph_crash(self):
        for q in ('a','b','c'): self.add(q,['a'])
        transport=ScriptedTransport(handler=all_same)
        with patch.object(self.graph,'remove',side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt): compact(self.store,self.graph,transport.client(),trace=Trace(self.root/'trace'))
        self.store.close(); self.store=CacheStore(self.root/'cache.db',embedding_identity={},corpus_id='test')
        self.graph=LNG()
        for e in self.store.entries.values(): self.graph.add(e.id,e.evidence)
        result=compact(self.store,self.graph,transport.client(),trace=Trace(self.root/'trace'))
        self.assertEqual(result.after,2);self.assertEqual(len(transport.chats),1)
        self.assertEqual(set(self.graph.question_node),{'a','b'})

    def test_complete_response_replayed_after_receipt_crash(self):
        for q in ('a','b','c'): self.add(q,['a'])
        original=Trace.save
        def save(trace,name,value):
            if name=='accepted': raise KeyboardInterrupt()
            return original(trace,name,value)
        transport=ScriptedTransport(handler=all_same)
        with patch.object(Trace,'save',save):
            with self.assertRaises(KeyboardInterrupt): compact(self.store,self.graph,transport.client(),trace=Trace(self.root/'trace'))
        result=compact(self.store,self.graph,transport.client(),trace=Trace(self.root/'trace'))
        self.assertEqual(result.after,2); self.assertEqual(len(transport.chats),1)

    def test_usage_only_concurrent_change_prevents_commit(self):
        for q in ('a','b','c'): self.add(q,['a'])
        def handler(payload):
            other=CacheStore(self.root/'cache.db',embedding_identity={},corpus_id='test')
            try: other.usage.record_helpful('other',['c'])
            finally: other.close()
            return all_same(payload)
        with self.assertRaisesRegex(ValueError,'changed during compaction'):
            compact(self.store,self.graph,ScriptedTransport(handler=handler).client())
        self.assertEqual(len(self.store.entries),3)

    def test_priority_larger_ready_inputs_first(self):
        for p,count in [('a',3),('b',8),('c',5)]:
            for j in range(count): self.add(p+str(j),[p])
        transport=ScriptedTransport(handler=lambda _: groups())
        compact(self.store,self.graph,transport.client(),workers=1)
        self.assertEqual([len(json.loads(p['messages'][-1]['content'])['questions']) for p in transport.chats],[8,5,3])

    def test_global_pool_bound_includes_children_and_edges(self):
        for prefix in 'abc':
            for j in range(27):self.add(f'{prefix}{j:02}',[prefix])
        lock=Lock(); active=0; peak=0
        def handler(payload):
            nonlocal active,peak
            with lock: active+=1;peak=max(peak,active)
            time.sleep(.01)
            with lock: active-=1
            return groups()
        compact(self.store,self.graph,ScriptedTransport(handler=handler).client(),workers=3)
        self.assertEqual(peak,3)

    def test_retry_backoff_does_not_hold_the_only_slot(self):
        for p,count in [('a',3),('b',2)]:
            for j in range(count):self.add(p+str(j),[p])
        calls=[]
        def handler(payload):
            data=json.loads(payload['messages'][-1]['content'])
            size=len(data['questions']);calls.append(size)
            if len(calls)==1:raise TimeoutError('fixture timeout')
            return groups()
        transport=ScriptedTransport(handler=handler);client=transport.client()
        client.config=replace(client.config,retry_delay_seconds=.02)
        compact(self.store,self.graph,client,workers=1)
        self.assertEqual(calls,[3,2,3])

    def test_empty_db_commits_and_reopens_without_model(self):
        trace=Trace(self.root/'trace');transport=ScriptedTransport()
        result=compact(self.store,self.graph,transport.client(),trace=trace)
        self.assertEqual((result.before,result.after,result.llm_batches),(0,0,0))
        self.assertEqual(asdict(result),asdict(compact(self.store,self.graph,transport.client(),trace=trace)))
        self.assertFalse(transport.requests)

    def test_configuration_mismatch_rejects_recovery(self):
        for q in ('a','b','c'):self.add(q,['a'])
        trace=Trace(self.root/'trace')
        with self.assertRaises(CompactionFailed):
            compact(self.store,self.graph,ScriptedTransport([completion([])]*4).client(),workers=1,trace=trace)
        empty=ScriptedTransport()
        with self.assertRaisesRegex(ValueError,'configuration'):
            compact(self.store,self.graph,empty.client(),workers=2,trace=Trace(self.root/'trace'),retry_failed=True)
        self.assertFalse(empty.requests)

    def test_new_entry_from_other_writer_aborts_commit(self):
        for q in ('a','b','c'):self.add(q,['a'])
        def handler(payload):
            other=CacheStore(self.root/'cache.db',embedding_identity={},corpus_id='test')
            try:other.put(CacheEntry('new','new',('b',)),[0,1])
            finally:other.close()
            return all_same(payload)
        with self.assertRaisesRegex(ValueError,'changed during compaction'):
            compact(self.store,self.graph,ScriptedTransport(handler=handler).client())
        self.assertEqual(len(self.store.entries),3)
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM entries').fetchone()[0],4)

    def test_edge_filter_preserves_internal_tasks_and_records_reason(self):
        for q, e in [('a', ['a']), ('b', ['a','b']),
                     ('c1', ['a','b','c','d']), ('c2', ['a','b','c','d'])]:
            self.add(q, e)
        transport = ScriptedTransport(handler=lambda _: groups())
        trace = Trace(self.root / 'trace')
        result = compact(self.store, self.graph, transport.client(), trace=trace)
        tasks = trace.load('compact_state')['tasks']
        filtered = [t for t in tasks.values() if t.get('skip_reason') == 'evidence_count_delta_not_one']
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]['evidence_count_delta'], 2)
        self.assertNotIn('snapshot', filtered[0])
        # The size-4 evidence node still receives its own internal comparison.
        self.assertEqual(result.llm_batches, 2)
        self.assertEqual(sum('partitions' in json.loads(p['messages'][-1]['content'])
                             for p in transport.chats), 1)

    def test_real_scale_initial_skips_do_not_save_or_build_request_per_task(self):
        for i in range(1944):
            self.add('single' + str(i), ['doc' + str(i)])
        for i in range(3):
            self.add('multi' + str(i), ['multi'])
        trace = Trace(self.root / 'trace')
        saves, snapshots = [], []
        original_save, original_snapshot = Trace.save, _Run.snapshot
        def save(t, name, value):
            if name == 'compact_state': saves.append(value['journal_sequence'])
            return original_save(t, name, value)
        def snapshot(run, task):
            snapshots.append(task['kind'])
            return original_snapshot(run, task)
        def handler(payload):
            self.assertEqual(len(saves), 1)
            self.assertEqual(sum(e['event'] == 'compact_task_skipped' for e in trace.events), 1944)
            return groups()
        with patch.object(Trace, 'save', save), patch.object(_Run, 'snapshot', snapshot):
            compact(self.store, self.graph, ScriptedTransport(handler=handler).client(), trace=trace)
        self.assertLessEqual(len(saves), 4)
        self.assertEqual(snapshots, ['node'])

    def test_priority_counts_displayed_proxies_not_original_members(self):
        for i in range(8): self.add('a' + str(i), ['a'])
        self.add('endpoint', ['a','b'])
        for i in range(3): self.add('z' + str(i), ['z'])
        sizes = []
        def handler(payload):
            data = json.loads(payload['messages'][-1]['content'])
            sizes.append(len(data['questions']))
            return all_same(payload) if len(data['questions']) == 8 else groups()
        compact(self.store, self.graph, ScriptedTransport(handler=handler).client(), workers=1)
        self.assertEqual(sizes, [8, 3, 2])

    def ready_run(self):
        run = _Run(self.store, self.graph, ScriptedTransport().client(), Trace(), {'expand': True}, None)
        for task in run.state['tasks'].values():
            if task['kind'] != 'edge': task['status'] = 'done'
        return run

    def edge_key(self, run, a, b):
        return next(k for k, t in run.state['tasks'].items()
                    if t['kind'] == 'edge' and set(t['nodes']) ==
                    {self.graph.question_node[a], self.graph.question_node[b]})

    def test_union_updates_pending_edge_even_when_conflict_defers_deletion(self):
        for q,e in [('a1',['a']),('a2',['a']),('a3',['a']),('b',['a','b']),
                    ('c1',['a','c']),('c2',['a','c']),('d',['a','b','d']),
                    ('e1',['z']),('e2',['z']),('f1',['z','f']),('f2',['z','f'])]: self.add(q,e)
        run = self.ready_run()
        ab, ac, bd = (self.edge_key(run, *pair) for pair in [('a1','b'),('a1','c1'),('b','d')])
        for key in (ab, bd):
            task = run.state['tasks'][key]
            task.update(status='running', snapshot=run.snapshot(task))
        queue = _ReadyQueue(run)
        self.assertEqual(run.display_size(run.state['tasks'][ac]), 5)
        mapping = run.state['tasks'][ab]['snapshot']['mapping']
        ids = [int(i) for i,v in mapping.items() if v['proxy'] in ('a1','a2','a3','b')]
        affected = run.accept(ab, [ids])
        self.assertFalse(run.settle())  # B-D still leases the shared class.
        self.assertEqual(len(run.state['active']), 11)
        queue.invalidate(affected)
        self.assertEqual(run.display_size(run.state['tasks'][ac]), 3)
        self.assertEqual(queue.pop(), self.edge_key(run, 'e1', 'f1'))  # Four beats the updated three.
        self.assertEqual(queue.pop(), ac)
        self.assertEqual(len(run.snapshot(run.state['tasks'][ac])['mapping']), 3)

    def test_partial_endpoint_deletion_reorders_queue_and_refreshes_proxy(self):
        for q,e in [('a1',['a']),('a2',['a']),('a3',['a']),('b1',['a','b']),('b2',['a','b']),
                    ('c1',['a','c']),('c2',['a','c'])]: self.add(q,e)
        for j in range(4): self.store.usage.record_helpful('boost'+str(j), ['b1','b2'])
        run = self.ready_run()
        run.update(unions=[['a1','b1','b2']])
        ac = self.edge_key(run, 'a1', 'c1')
        queue = _ReadyQueue(run)
        self.assertEqual(run.display_size(run.state['tasks'][ac]), 5)
        affected = run.settle()
        self.assertEqual(set(run.state['active']) & {'a1','a2','a3'}, {'a2','a3'})
        queue.invalidate(affected)
        self.assertEqual(run.display_size(run.state['tasks'][ac]), 4)
        self.assertEqual(queue.pop(), ac)
        members = {i for v in run.snapshot(run.state['tasks'][ac])['mapping'].values() for i in v['members']}
        self.assertNotIn('a1', members)
        self.assertNotIn('b1', members)  # The deleted A member no longer exposes this class.

    def test_same_size_hidden_member_change_is_reflected_at_dispatch(self):
        for q,e in [('a1',['a']),('a2',['a']),('c',['a','c'])]: self.add(q,e)
        run = self.ready_run()
        run.update(unions=[['a1','a2']])
        ac = self.edge_key(run, 'a1', 'c')
        queue = _ReadyQueue(run)
        self.assertEqual(run.display_size(run.state['tasks'][ac]), 2)
        # Hidden members change without changing display size. The request's
        # expansion map must still be made at dispatch, not when enqueued.
        run.update(active=['a1','c'], deleted=['a2'])
        queue.invalidate({self.graph.question_node['a1']})
        self.assertEqual(queue.pop(), ac)
        snap = run.snapshot(run.state['tasks'][ac])
        self.assertEqual(len(snap['mapping']), 2)
        self.assertEqual({i for v in snap['mapping'].values() for i in v['members']}, {'a1','c'})

    def test_journal_restores_success_without_latest_full_checkpoint(self):
        for prefix in 'ab':
            for j in range(3): self.add(prefix + str(j), [prefix])
        original_emit, original_save = Trace.emit, _Run.save
        saved = []
        def save(run):
            if saved: raise KeyboardInterrupt('checkpoint unavailable after initial save')
            saved.append(True)
            return original_save(run)
        def emit(trace, event, **fields):
            original_emit(trace, event, **fields)
            if event == 'compact_task_accepted': raise KeyboardInterrupt('after durable transition')
        first = ScriptedTransport(handler=all_same)
        with patch.object(Trace, 'emit', emit), patch.object(_Run, 'save', save):
            with self.assertRaises(KeyboardInterrupt):
                compact(self.store, self.graph, first.client(), workers=1, trace=Trace(self.root/'trace'))
        self.assertEqual(len(first.chats), 1)
        self.assertEqual(Trace(self.root/'trace').load('compact_state')['journal_sequence'], 0)
        resumed = ScriptedTransport(handler=all_same)
        result = compact(self.store, self.graph, resumed.client(), workers=1, trace=Trace(self.root/'trace'))
        self.assertEqual(len(resumed.chats), 1)
        self.assertEqual(result.after, 4)
        self.assertEqual(result.metrics['known_total_tokens'], 14)

    def test_journal_restores_retry_budget_without_latest_checkpoint(self):
        for q in ('a','b','c'): self.add(q,['a'])
        original_save = _Run.save
        saved = []
        def save(run):
            if saved: raise KeyboardInterrupt('checkpoint unavailable')
            saved.append(True)
            return original_save(run)
        transport = ScriptedTransport([completion([])] * 4)
        with patch.object(_Run, 'save', save), self.assertRaises(KeyboardInterrupt):
            compact(self.store, self.graph, transport.client(), trace=Trace(self.root/'trace'))
        empty = ScriptedTransport()
        with self.assertRaises(CompactionFailed):
            compact(self.store, self.graph, empty.client(), trace=Trace(self.root/'trace'))
        self.assertFalse(empty.requests)
        self.assertEqual(len(transport.chats), 4)

    def test_journal_sequence_gap_is_not_silently_recovered(self):
        self.add('a', ['a'])
        trace = Trace(self.root/'trace')
        compact(self.store,self.graph,ScriptedTransport().client(),trace=trace)
        state = trace.load('compact_state')
        trace.emit('compact_state_update', run_id=state['run_id'], sequence=state['journal_sequence'] + 2)
        with self.assertRaisesRegex(ValueError, 'sequence gap'):
            compact(self.store,self.graph,ScriptedTransport().client(),trace=Trace(self.root/'trace'))


class GroupValidationTests(unittest.TestCase):
    def test_invalid_group_shapes_ids_and_duplicates(self):
        mapping={str(i):{} for i in range(1,5)}
        for value in ([],{}, {'equivalent_groups':[[1]]},{'equivalent_groups':[['1',2]]},
                      {'equivalent_groups':[[True,2]]},{'equivalent_groups':[[1,5]]},
                      {'equivalent_groups':[[1,1]]},{'equivalent_groups':[[1,2],[2,3]]}):
            with self.subTest(value=value),self.assertRaises(InvalidOutput):
                validate_groups({'content':json.dumps(value)},mapping)
        self.assertEqual(validate_groups({'content':'{"equivalent_groups":[]}'},mapping),[])

    def test_cross_partition_validation(self):
        mapping={'1':{},'2':{},'3':{}}
        parts={'1':[0],'2':[0],'3':[1]}
        with self.assertRaises(InvalidOutput):validate_groups({'content':'{"equivalent_groups":[[1,2]]}'},mapping,parts)
        self.assertEqual(validate_groups({'content':'{"equivalent_groups":[[1,3]]}'},mapping,parts),[[1,3]])
