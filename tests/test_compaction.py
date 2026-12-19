from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock
import unittest
from unittest.mock import patch

from ragcache import compaction
from ragcache.compaction import CompactionFailed
from ragcache.compaction_planning import (
    PACKED_FLAT_SYSTEM, PACKED_PARTITIONED_SYSTEM, THRESHOLD,
    balanced_chunks, cross_batches, node_components, np, validate_packed_groups, VectorSimilarity,
)
from ragcache.lng import LNG
from ragcache.models import InvalidOutput, normalize
from ragcache.prompts import COMPACT_EDGE_SYSTEM, COMPACT_SYSTEM
from ragcache.service import RAGCache
from ragcache.store import CacheStore
from ragcache.trace import Trace
from ragcache.types import CacheEntry
from tests.helpers import ScriptedTransport, completion

X = (1, 0, 0)
Y = (0, 1, 0)
Z = (0, 0, 1)
XY = (math.sqrt(0.5), math.sqrt(0.5), 0)


def input_data(payload):
    return json.loads(payload['messages'][-1]['content'])


def reply(payload, synonymous=False):
    def groups(task):
        return [[q['id'] for q in task['questions']]] if synonymous else []

    data = input_data(payload)
    if 'tasks' in data:
        return completion({'results': [{'task_id': t['task_id'], 'equivalent_groups': groups(t)}
                                       for t in data['tasks']]})
    return completion({'equivalent_groups': groups(data)})


def displayed(payload):
    data = input_data(payload)
    return sum(len(t['questions']) for t in data['tasks']) if 'tasks' in data else len(data['questions'])


class PlanningTests(unittest.TestCase):
    def test_inclusive_threshold_transitive_component_and_balanced_chunks(self):
        scores = {('a', 'b'): THRESHOLD, ('b', 'c'): 0.9, ('c', 'd'): THRESHOLD - 0.00001}
        ids = ['a', 'b', 'c', 'd']
        self.assertEqual(node_components(ids, lambda _: (p for p, score in scores.items() if score >= THRESHOLD)),
                         [['a', 'b', 'c'], ['d']])
        for n, sizes in [(25, [25]), (26, [13, 13]), (52, [18, 17, 17]), (25, [9, 8, 8])]:
            cap = 12 if sizes == [9, 8, 8] else 25
            chunks = balanced_chunks(list(range(n)), cap)
            self.assertEqual(list(map(len, chunks)), sizes)
            self.assertEqual([i for chunk in chunks for i in chunk], list(range(n)))

    def test_p2_prompts_match_the_four_reference_requests(self):
        # Freeze the exact wire text, including whitespace and the result envelope.
        for prompt, digest in [
            (COMPACT_SYSTEM, '3ca13f1ae8e0dc9037a2c2ba03d461dfe37930910d9c19077a4de08282808901'),
            (COMPACT_EDGE_SYSTEM, '60d244880d60d1ebcdd3e6237b384747da69a4df4c6fd1792aabe7bc29fbb430'),
            (PACKED_FLAT_SYSTEM, 'ec91dc1534410d3eea16cfe02924c79a1dff4d2f513c5261a2313631b63ac55e'),
            (PACKED_PARTITIONED_SYSTEM, '957b8e510a30f8586c528bc42dbf8044532e7d86155316f42932bc27aa2badc1'),
        ]:
            with self.subTest(digest=digest):
                self.assertEqual(hashlib.sha256(prompt.encode()).hexdigest(), digest)

    def test_numpy_and_fsum_match_in_node_and_cross_partition_planning(self):
        rng = random.Random(313)
        vectors = {str(i): normalize([rng.gauss(0, 1) for _ in range(9)]) for i in range(56)}
        vectors['axis'] = [1.0] + [0.0] * 8
        for name, cosine in [('below', math.nextafter(THRESHOLD, 0)), ('exact', THRESHOLD),
                             ('above', math.nextafter(THRESHOLD, 1))]:
            vectors[name] = [cosine, math.sqrt(1 - cosine * cosine)] + [0.0] * 7
        fast, slow = VectorSimilarity(vectors), VectorSimilarity(vectors, use_numpy=False)
        self.assertIs(fast.numpy, np)
        self.assertIsNone(slow.numpy)
        fast.TILE_SIZE = 7
        ids = list(vectors)
        self.assertEqual(set(fast.pairs(ids)), set(slow.pairs(ids)))
        self.assertEqual(list(fast.pairs(['axis'], ['below', 'exact', 'above'])),
                         [('axis', 'exact'), ('axis', 'above')])
        self.assertEqual(node_components(ids, fast.pairs), node_components(ids, slow.pairs))
        parts = [ids[:30], ids[30:-3], ids[-3:]]
        distinct = lambda a, b: a != b
        self.assertEqual(cross_batches(parts, fast.pairs, distinct), cross_batches(parts, slow.pairs, distinct))

    def test_configurable_pruning_is_local(self):
        vectors = {"a": [1., 0.], "b": [.30, math.sqrt(.91)]}
        for fast in (True, False):
            old = VectorSimilarity(vectors, use_numpy=fast, threshold=.35)
            new = VectorSimilarity(vectors, use_numpy=fast)
            self.assertEqual(list(new.pairs(["a", "b"])), [("a", "b")])
            self.assertEqual(list(old.pairs(["a"], ["b"])), [])

    def test_strict_packed_shape_and_ownership(self):
        remaps = {1: ({'1': 1, '2': 2, '3': 3}, {'1': [0], '2': [0], '3': [1]}),
                  2: ({'4': 1, '5': 2}, {'4': [0], '5': [1]})}

        def task(task_id, groups):
            return {'task_id': task_id, 'equivalent_groups': groups}

        good = [task(1, [[1, 3]]), task(2, [[4, 5]])]
        for results in (
            good[:1], good + [task(3, [])], good + [task(1, [])],
            [task(True, []), good[1]], [task(1, [[1, 4]]), good[1]],
            [task(1, [[1, 2]]), good[1]], [task(1, [[1]]), good[1]],
            [task(1, [[3, 3]]), good[1]], [task(1, [[1, 3], [2, 3]]), good[1]],
            [task(1, [['1', 3]]), good[1]], [task(1, [[True, 3]]), good[1]],
        ):
            with self.subTest(results=results), self.assertRaises(InvalidOutput):
                validate_packed_groups({'content': json.dumps({'results': results})}, remaps)
        self.assertEqual(validate_packed_groups({'content': json.dumps({'results': good[::-1]})}, remaps),
                         [[[1, 3]], [[1, 2]]])


class CompactionV4Tests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = CacheStore(self.root / 'copy.sqlite3', embedding_identity={}, corpus_id='offline-fixture')
        self.addCleanup(self.store.close)
        self.graph = LNG()
        self.trace = Trace(self.root / 'trace')

    def add(self, entry, documents, vector=X):
        self.store.put(CacheEntry(entry, entry, tuple(documents)), list(vector))
        self.graph.add(entry, documents)

    def series(self, prefix, size, documents, vectors=None):
        for i in range(size):
            self.add(f'{prefix}{i:02}', documents, vectors[i] if vectors is not None else X)

    def compact(self, transport, **kwargs):
        return compaction.compact(self.store, self.graph, transport.client(), trace=self.trace, **kwargs)

    def test_node_prunes_isolates_and_small_components_need_no_merge(self):
        self.series('pair', 2, ['a'])
        self.add('isolated', ['a'], Z)
        transport = ScriptedTransport(handler=lambda p: reply(p, synonymous=True))
        result = self.compact(transport, expand=False)
        self.assertEqual((result.before, result.after, result.llm_batches), (3, 2, 1))
        self.assertEqual(set(self.store.entries), {'pair00', 'isolated'})
        self.assertEqual(transport.chats[0]['messages'][0]['content'], COMPACT_SYSTEM)
        self.assertEqual(input_data(transport.chats[0]), {'questions': [
            {'id': 1, 'question': 'pair00'}, {'id': 2, 'question': 'pair01'}]})
        state = self.trace.load('compact_state')
        self.assertFalse(any(t['kind'].startswith('merge') for t in state['tasks'].values()))
        self.assertTrue(any(t.get('skip_reason') == 'isolated_embedding_component' for t in state['tasks'].values()))
        self.assertEqual(len(transport.requests), len(transport.chats))

    def test_single_edge_requests_cross_partition_groups_only(self):
        self.add('parent', ['a'])
        self.add('child', ['a', 'b'])
        transport = ScriptedTransport(handler=lambda p: reply(p, synonymous=True))
        self.compact(transport)
        request, = transport.chats
        self.assertEqual(request['messages'][0]['content'], COMPACT_EDGE_SYSTEM)
        self.assertEqual(len(input_data(request)['partitions']), 2)
        self.assertEqual(len(self.store.entries), 1)

    def test_large_component_chunks_and_capped_merge_requests(self):
        self.series('a', 26, ['a'])
        self.series('z', 52, ['z'])
        transport = ScriptedTransport(handler=reply)
        result = self.compact(transport, expand=False)
        flat, cross = [], []
        for payload in transport.chats:
            self.assertLessEqual(displayed(payload), 25)
            data = input_data(payload)
            for task in data.get('tasks', [data]):
                if 'partitions' in task:
                    cross.append(sorted(len(part['question_ids']) for part in task['partitions']))
                else:
                    flat.append(len(task['questions']))
        self.assertEqual(sorted(flat), [13, 13, 17, 17, 18])
        self.assertEqual(len(cross), 16)
        self.assertTrue(all(len(parts) == 2 and max(parts) <= 12 for parts in cross))
        self.assertEqual(result.after, 78)
        self.assertEqual(len(transport.requests), len(transport.chats))

    def test_merge_skips_after_bridge_is_represented_by_disjoint_survivors(self):
        self.series('a', 26, ['a'], [X] * 12 + [XY] + [Y] * 13)
        transport = ScriptedTransport(handler=lambda p: reply(p, synonymous=True))
        result = self.compact(transport, expand=False)
        self.assertEqual((result.after, result.llm_batches), (2, 2))
        self.assertEqual(set(self.store.entries), {'a00', 'a13'})
        state = self.trace.load('compact_state')
        merge = next(t for t in state['tasks'].values() if t['kind'] == 'merge_plan')
        self.assertEqual(merge['skip_reason'], 'embedding_below_threshold')
        self.assertTrue(all('partitions' not in input_data(p) for p in transport.chats))

    def test_edge_threshold_and_delta_skip_without_requests(self):
        self.add('a', ['a'], X)
        self.add('b', ['a', 'b'], Y)
        self.add('c', ['a', 'b', 'c', 'd'], Y)
        transport = ScriptedTransport()
        result = self.compact(transport)
        self.assertEqual(result.after, 3)
        self.assertFalse(transport.requests)
        state = self.trace.load('compact_state')
        reasons = {t.get('skip_reason') for t in state['tasks'].values() if t['kind'] == 'edge_plan'}
        self.assertEqual(reasons, {'embedding_below_threshold', 'evidence_count_delta_not_one'})

    def test_edge_matrix_covers_qualifying_pairs_and_skips_empty_subpair(self):
        self.series('a', 13, ['a'], [X] * 7 + [Y] * 6)
        self.series('b', 13, ['a', 'b'], [XY] * 7 + [Y] * 6)
        transport = ScriptedTransport(handler=reply)
        self.compact(transport)
        cross = [input_data(p) for p in transport.chats if 'partitions' in input_data(p)]
        self.assertEqual(sorted(len(t['questions']) for t in cross), [12, 13, 14])
        pairs = set()
        for task in cross:
            rows = {q['id']: q['question'] for q in task['questions']}
            first, second = [{rows[i] for i in part['question_ids']} for part in task['partitions']]
            pairs.update(frozenset((a, b)) for a in first for b in second)
        expected = {frozenset((f'a{a:02}', f'b{b:02}')) for a in range(13) for b in range(13)
                    if a >= 7 or b < 7}
        self.assertEqual(pairs, expected)

    def test_merge_matrix_skips_empty_subpair_too(self):
        self.series('q', 26, ['a'], [X] * 7 + [Y] * 6 + [XY] * 7 + [Y] * 6)
        transport = ScriptedTransport(handler=reply)
        self.compact(transport, expand=False)
        cross = [input_data(p) for p in transport.chats if 'partitions' in input_data(p)]
        self.assertEqual(sorted(len(task['questions']) for task in cross), [12, 13, 14])
        self.assertTrue(all(displayed(p) <= 25 for p in transport.chats))

    def test_edge_components_filter_isolated_proxies(self):
        for name, vector in [('aX', X), ('aY', Y), ('aZ', Z)]:
            self.add(name, ['a'], vector)
        for name, vector in [('bX', X), ('bY', Y)]:
            self.add(name, ['a', 'b'], vector)
        transport = ScriptedTransport(handler=reply)
        self.compact(transport)
        seen = [set(q['question'] for q in input_data(p)['questions']) for p in transport.chats]
        self.assertCountEqual(seen, [{'aX', 'bX'}, {'aY', 'bY'}])

    def test_pools_are_disjoint_and_global_ids_are_unique(self):
        for i in range(10):
            self.series(f'n{i}-', 3, [f'node{i}'])
        for i in range(6):
            self.add(f'edge{i}-L', [f'edge{i}'])
            self.add(f'edge{i}-R', [f'edge{i}', 'ext'])
        transport = ScriptedTransport(handler=reply)
        result = self.compact(transport)
        packed = [p for p in transport.chats if 'tasks' in input_data(p)]
        self.assertTrue(any(p['messages'][0]['content'] == PACKED_FLAT_SYSTEM for p in packed))
        self.assertTrue(any(p['messages'][0]['content'] == PACKED_PARTITIONED_SYSTEM for p in packed))
        for p in packed:
            tasks = input_data(p)['tasks']
            self.assertEqual(len(set('partitions' in t for t in tasks)), 1)
            self.assertEqual([q['id'] for t in tasks for q in t['questions']], list(range(1, displayed(p) + 1)))
        self.assertEqual(result.metrics['known_total_tokens'], len(transport.chats) * 7)
        state = self.trace.load('compact_state')
        for request in state['requests'].values():
            leases = [set(state['tasks'][k]['snapshot']['lease_nodes']) for k in request['keys']]
            self.assertEqual(len(set().union(*leases)), sum(map(len, leases)))
        self.assertTrue(all(displayed(p) <= 25 for p in transport.chats))

    def test_all_node_components_finish_before_incident_edge(self):
        self.series('x', 2, ['a'], [X, X])
        self.series('y', 2, ['a'], [Y, Y])
        self.add('b', ['a', 'b'], XY)
        overlap = Barrier(2)

        def handler(p):
            data = input_data(p)
            self.assertNotIn('tasks', data)  # same node must not be packed twice
            if 'partitions' not in data:
                overlap.wait(timeout=3)
            return reply(p)

        self.compact(ScriptedTransport(handler=handler))
        events = self.trace.events
        accepted_nodes = [i for i, e in enumerate(events)
                          if e['event'] == 'compact_task_accepted' and e['task'].startswith('component:')]
        edge_plan = next(i for i, e in enumerate(events)
                         if e['event'] == 'compact_state_update' and any(k.startswith('edge:') for k in e['new_tasks']))
        self.assertEqual(len(accepted_nodes), 2)
        self.assertTrue(all(i < edge_plan for i in accepted_nodes))

    def test_overlapping_edge_leases_stage_before_one_joint_deletion(self):
        for name, ev in [('a', ['a']), ('b', ['a', 'b']), ('c', ['a', 'b', 'c'])]:
            self.add(name, ev)
        open_edge = Event()
        original = self.trace.emit

        def emit(event, **fields):
            original(event, **fields)
            if event == 'compact_task_accepted':
                entry = self.trace.load('compact_state')['owners']['a']
                if entry in fields['task']:
                    open_edge.set()

        def handler(payload):
            data = input_data(payload)
            self.assertIn('partitions', data)
            names = {q['question'] for q in data['questions']}
            if names == {'b', 'c'}:
                self.assertTrue(open_edge.wait(3))
                self.assertFalse(any(e['event'] == 'compact_logical_delete' for e in self.trace.events))
            return reply(payload, synonymous=True)

        transport = ScriptedTransport(handler=handler)
        with patch.object(self.trace, 'emit', side_effect=emit):
            result = self.compact(transport)
        self.assertEqual(result.after, 1)
        self.assertEqual(len(transport.chats), 2)
        applied = [e for e in self.trace.events if e['event'] == 'compact_results_applied']
        self.assertEqual(len(applied), 1)
        self.assertEqual(len(applied[0]['tasks']), 2)
        deletes = [e for e in self.trace.events if e['event'] == 'compact_logical_delete']
        self.assertEqual(len(deletes), 1)
        self.assertEqual(deletes[0]['ranking']['members'], ['a', 'b', 'c'])

    def test_serial_edges_use_the_same_node_proxy_after_a_neighbor_matches(self):
        self.add('a', ['a'])
        self.add('z0', ['a', 'b'])
        self.add('z1', ['a', 'b'])
        self.add('c', ['a', 'b', 'c'])
        transport = ScriptedTransport(handler=lambda p: reply(p, synonymous=True))
        # Force the second edge to materialize after the first has returned.
        # Either first edge would previously have eliminated the middle proxy.
        with patch.object(compaction, 'WORKERS', 1):
            result = self.compact(transport, workers=1)
        self.assertEqual(result.after, 1)
        seen = [{q['question'] for q in input_data(p)['questions']} for p in transport.chats]
        self.assertEqual(seen[0], {'z0', 'z1'})
        self.assertCountEqual(seen[1:], [{'a', 'z0'}, {'z0', 'c'}])
        state = self.trace.load('compact_state')
        self.assertEqual(state['classes'], [['a', 'c', 'z0', 'z1']])
        self.assertEqual(state['active'], ['a'])
        self.assertEqual(state['configuration']['retention'], 'final_full_group')
        accepts = [i for i, e in enumerate(self.trace.events) if e['event'] == 'compact_task_accepted']
        deletes = [i for i, e in enumerate(self.trace.events) if e['event'] == 'compact_logical_delete']
        self.assertEqual(len(deletes), 1)
        self.assertGreater(deletes[0], max(accepts))

    def test_final_ranking_can_keep_a_non_proxy(self):
        self.add('a', ['node'])
        self.add('c', ['node', 'other'])
        for i in range(197):
            self.add(f'filler{i}', [f'unrelated{i}'])
        self.add('b', ['node'])
        self.store.usage.record_helpful('first', ['a'], 1)
        self.store.usage.record_helpful('second', ['b'], 1)
        # Locally a wins. Adding c redistributes older usage so b wins globally.
        transport = ScriptedTransport(handler=lambda p: reply(p, synonymous=True))
        result = self.compact(transport)
        self.assertEqual(result.deleted_ids, ['a', 'c'])
        self.assertIn('b', self.store.entries)
        self.assertEqual(len(transport.chats), 2)
        edge = input_data(transport.chats[1])
        self.assertEqual({q['question'] for q in edge['questions']}, {'a', 'c'})
        audit, = [e for e in self.trace.events if e['event'] == 'compact_logical_delete']
        self.assertEqual(audit['ranking']['members'], ['a', 'b', 'c'])
        self.assertEqual(audit['ranking']['retained'], ['b'])

    def test_resume_after_edge_union_before_final_ranking(self):
        self.add('a', ['a'])
        self.add('b', ['a', 'b'])
        self.add('c', ['a', 'b', 'c'])
        original = self.trace.emit

        def interrupt(event, **fields):
            original(event, **fields)
            if event == 'compact_results_applied':
                raise KeyboardInterrupt('edge unions journaled')

        with patch.object(self.trace, 'emit', side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.compact(ScriptedTransport(handler=lambda p: reply(p, synonymous=True)))
        saved = self.trace.load('compact_state')
        self.assertEqual(saved['classes'], [['a', 'b', 'c']])
        self.assertEqual(saved['active'], ['a', 'b', 'c'])
        self.assertEqual(saved['deleted'], [])
        self.trace = Trace(self.root / 'trace')
        resumed = ScriptedTransport()
        result = self.compact(resumed)
        self.assertFalse(resumed.requests)
        self.assertEqual(result.deleted_ids, ['b', 'c'])
        self.assertEqual(list(self.store.entries), ['a'])
        self.assertEqual(sum(e['event'] == 'compact_results_applied' for e in self.trace.events), 1)

    def test_split_edge_uses_all_siblings_before_pruning(self):
        self.series('a', 13, ['a'])
        self.series('b', 13, ['a', 'b'])

        def handler(payload):
            return reply(payload, synonymous='partitions' in input_data(payload))

        self.compact(ScriptedTransport(handler=handler))
        self.assertEqual(len(self.store.entries), 1)
        applied = [e for e in self.trace.events if e['event'] == 'compact_results_applied']
        self.assertEqual(len(applied), 1)
        self.assertEqual(len(applied[0]['tasks']), 4)

    def test_format_failure_unpack_retries_same_frozen_inputs(self):
        for name in ['a', 'b', 'c']:
            self.series(name, 3, [name])

        def handler(payload):
            if 'tasks' in input_data(payload):
                return completion({'results': []})
            self.assertEqual(payload['messages'][0]['content'], COMPACT_SYSTEM)
            return reply(payload, synonymous=True)

        transport = ScriptedTransport(handler=handler)
        result = self.compact(transport, expand=False)
        self.assertEqual(len(transport.chats), 5)
        self.assertEqual(transport.chats[0], transport.chats[1])
        original = [set(q['question'] for q in task['questions'])
                    for task in input_data(transport.chats[0])['tasks']]
        self.assertCountEqual(original, [set(q['question'] for q in input_data(p)['questions'])
                                         for p in transport.chats[2:]])
        self.assertEqual((result.after, result.llm_batches), (3, 4))
        self.assertEqual(sum(e['event'] == 'compact_pack_fallback' for e in self.trace.events), 1)

    def test_journal_recovers_packed_acceptance_from_initial_snapshot(self):
        for name in ['a', 'b']:
            self.series(name, 3, [name])
        save, emit = compaction._Run.save, Trace.emit
        saves = []

        def save_initial(run):
            if saves:
                raise KeyboardInterrupt('checkpoint unavailable')
            saves.append(True)
            save(run)

        def interrupt(trace, event, **fields):
            emit(trace, event, **fields)
            if event == 'compact_task_accepted':
                raise KeyboardInterrupt('WAL already appended')

        transport = ScriptedTransport(handler=lambda p: reply(p, synonymous=True))
        with patch.object(compaction._Run, 'save', save_initial), patch.object(Trace, 'emit', interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.compact(transport, expand=False)
        self.assertEqual(len(transport.chats), 1)
        self.assertEqual(self.trace.load('compact_state')['journal_sequence'], 0)
        self.assertEqual(len(self.store.entries), 6)
        self.trace = Trace(self.root / 'trace')
        resumed = ScriptedTransport()
        result = self.compact(resumed, expand=False)
        self.assertFalse(resumed.requests)
        self.assertEqual((result.after, result.metrics['known_total_tokens']), (2, 7))

    def test_recover_accepted_packed_api_response_after_receipt_crash(self):
        for name in ['a', 'b']:
            self.series(name, 3, [name])
        original = Trace.save

        def interrupted(trace, name, value):
            if name == 'accepted':
                raise KeyboardInterrupt('receipt not saved')
            original(trace, name, value)

        transport = ScriptedTransport(handler=lambda p: reply(p, synonymous=True))
        with patch.object(Trace, 'save', interrupted), self.assertRaises(KeyboardInterrupt):
            self.compact(transport, expand=False)
        self.trace = Trace(self.root / 'trace')
        resumed = ScriptedTransport()
        result = self.compact(resumed, expand=False)
        self.assertFalse(resumed.requests)
        self.assertEqual((result.after, result.metrics['known_total_tokens']), (2, 7))
        self.assertTrue(any(e.get('replay') for e in self.trace.events if e['event'] == 'compact_task_accepted'))

    def test_pending_pack_fallback_is_preserved_after_wal_restart(self):
        for name in ['a', 'b']:
            self.series(name, 3, [name])
        original = Trace.emit

        def interrupt(trace, event, **fields):
            original(trace, event, **fields)
            if event == 'compact_pack_fallback':
                raise KeyboardInterrupt

        transport = ScriptedTransport(handler=lambda _: completion({}))
        with patch.object(Trace, 'emit', interrupt), self.assertRaises(KeyboardInterrupt):
            self.compact(transport, expand=False)
        self.assertEqual(len(transport.chats), 2)
        self.trace = Trace(self.root / 'trace')
        resumed = ScriptedTransport(handler=lambda p: reply(p, synonymous=True))
        result = self.compact(resumed, expand=False)
        self.assertEqual(result.after, 2)
        self.assertEqual(len(resumed.chats), 2)
        self.assertTrue(all('tasks' not in input_data(p) for p in resumed.chats))

    def test_periodic_checkpoint_at_1000_journal_updates(self):
        self.add('a', ['a'])
        run = compaction._Run(self.store, self.graph, ScriptedTransport().client(), self.trace, {'expand': False}, None)
        run.save()
        for _ in range(999):
            run.update()
        self.assertEqual(self.trace.load('compact_state')['journal_sequence'], 0)
        run.update()
        self.assertEqual(self.trace.load('compact_state')['journal_sequence'], 1000)

    def test_atomic_commit_and_restart_without_model(self):
        self.series('a', 3, ['a'])
        before_commit = self.store.delete_many
        calls = []

        def checked(*args, **kwargs):
            journal = self.trace.load('compact_state')
            self.assertEqual(journal['deleted'], ['a01', 'a02'])
            calls.append(kwargs['compaction_id'])
            before_commit(*args, **kwargs)
            raise KeyboardInterrupt('database committed before graph repair')

        with patch.object(self.store, 'delete_many', checked), self.assertRaises(KeyboardInterrupt):
            self.compact(ScriptedTransport(handler=lambda p: reply(p, synonymous=True)), expand=False)
        self.assertEqual(len(calls), 1)
        self.trace = Trace(self.root / 'trace')
        transport = ScriptedTransport()
        result = self.compact(transport, expand=False)
        self.assertEqual(list(self.graph.question_node), ['a00'])
        self.assertFalse(transport.requests)
        self.assertEqual(asdict(result), asdict(self.compact(transport, expand=False)))

    def test_thirty_request_slots_and_no_embedding_calls(self):
        for n in range(31):
            self.series(f'{n}-', 13, [str(n)])
        lock, barrier = Lock(), Barrier(30)
        started = 0

        def handler(payload):
            nonlocal started
            with lock:
                started += 1
                first_wave = started <= 30
            if first_wave:
                barrier.wait(timeout=5)
            return reply(payload)

        transport = ScriptedTransport(handler=handler)
        self.compact(transport, expand=False)
        self.assertEqual(len(transport.requests), 31)
        self.assertEqual(len(transport.requests), len(transport.chats))
        with self.assertRaisesRegex(ValueError, '30'):
            self.compact(ScriptedTransport(), workers=29)

    def test_empty_store_replays_without_requests_and_rejects_changed_options(self):
        transport = ScriptedTransport()
        result = self.compact(transport, expand=False)
        self.assertEqual((result.before, result.after), (0, 0))
        self.trace = Trace(self.root / 'trace')
        self.assertEqual(asdict(self.compact(transport, expand=False)), asdict(result))
        with self.assertRaisesRegex(ValueError, 'different configuration'):
            self.compact(transport, expand=True)
        self.assertFalse(transport.requests)

    def test_usage_change_from_another_connection_prevents_commit(self):
        from contextlib import closing

        self.series('q', 3, ['a'])

        def respond(payload):
            with closing(CacheStore(self.root / 'copy.sqlite3', embedding_identity={},
                                    corpus_id='offline-fixture')) as other:
                other.usage.record_helpful('concurrent-query', ['q02'], 2)
            return reply(payload, synonymous=True)

        with self.assertRaisesRegex(ValueError, 'changed during compaction'):
            self.compact(ScriptedTransport(handler=respond), expand=False)
        self.assertEqual(set(self.store.entries), {'q00', 'q01', 'q02'})

    def test_service_entrypoint_uses_recent_200_of_400_and_keeps_one(self):
        for index in range(400):
            self.add(f'q{index:03}', ['pair' if index in (0, 399) else f'isolated{index}'])
        self.assertEqual(self.store.usage.snapshot(self.store.entries)['n'], 200)
        transport = ScriptedTransport(handler=lambda p: reply(p, synonymous=True))
        service = RAGCache(self.store, None, transport.client())
        result = service.compact(expand=False)
        self.assertEqual((result.before, result.after), (400, 399))
        self.assertEqual(result.deleted_ids, ['q000'])
        self.assertEqual(self.store.usage.snapshot(self.store.entries)['n'], 200)

    def test_compact_only_the_working_copy(self):
        from contextlib import closing

        self.series('q', 3, ['a'])
        source_path = self.root / 'copy.sqlite3'
        copy_path = self.root / 'work.sqlite3'
        with closing(sqlite3.connect(source_path.as_uri() + '?mode=ro', uri=True)) as source, \
                closing(sqlite3.connect(copy_path)) as copy:
            source.backup(copy)
        source_data = source_path.read_bytes()
        with closing(CacheStore(copy_path, embedding_identity={}, corpus_id='offline-fixture')) as working:
            service = RAGCache(working, None, ScriptedTransport(handler=lambda p: reply(p, synonymous=True)).client())
            result = service.compact(expand=False)
        self.assertEqual(result.after, 1)
        self.assertEqual(source_path.read_bytes(), source_data)
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM entries').fetchone()[0], 3)

    def test_failed_single_task_requires_explicit_new_window(self):
        self.series('a', 3, ['a'])
        transport = ScriptedTransport(handler=lambda _: completion({}))
        with self.assertRaises(CompactionFailed):
            self.compact(transport, expand=False)
        self.assertEqual(len(transport.chats), 4)
        self.assertTrue(all(p == transport.chats[0] for p in transport.chats))
        self.assertEqual(len(self.store.entries), 3)
        self.trace = Trace(self.root / 'trace')
        resumed = ScriptedTransport(handler=lambda p: reply(p, synonymous=True))
        with self.assertRaises(CompactionFailed):
            self.compact(resumed, expand=False)
        self.assertFalse(resumed.requests)
        self.assertEqual(self.compact(resumed, expand=False, retry_failed=True).after, 1)
        self.assertEqual(len(resumed.chats), 1)
