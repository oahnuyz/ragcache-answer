"""LNG v4: vector-pruned, bounded requests with snapshot-isolated edge settlement."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
import hashlib
import heapq
import json
import struct
import time
from uuid import uuid4

from .compaction_planning import (
    REQUEST_LIMIT, THRESHOLD, balanced_chunks, cross_batches, node_components,
    packed_messages, validate_groups, validate_packed_groups, VectorSimilarity,
)
from .models import InvalidOutput
from .prompts import COMPACT_SYSTEM, COMPACT_EDGE_SYSTEM
from .scoring import KEEP_COUNT, WINDOW_SIZE, rank_group
from .trace import Trace, implementation_signature

WORKERS = 30
SNAPSHOT_INTERVAL = 1_000
PACK_FORMAT_ATTEMPTS = 2
TASK_ATTEMPTS = 4
TERMINAL = {'done', 'skipped'}
CROSS = {'edge_plan', 'merge_plan', 'edge', 'merge'}
PLANNERS = {'edge_plan', 'merge_plan'}


@dataclass
class CompactionResult:
    before: int
    after: int
    deleted_ids: list[str]
    groups: int  # Final known equivalence classes; not scheduling barriers.
    llm_batches: int  # Logical requests, excluding transport retries.
    failed_centers: list[str]  # Compatibility field: failed task IDs.
    skipped_centers: list[str]  # Compatibility field: no-request task IDs.
    metrics: dict


class CompactionFailed(RuntimeError):
    """No physical deletions committed. Resume needs an explicit retry window."""


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class _UnionFind:
    def __init__(self, classes):
        self.members = {group[0]: set(group) for group in classes}
        self.parent = {member: root for root, group in self.members.items() for member in group}

    def root(self, member):
        while self.parent[member] != member:
            self.parent[member] = self.parent[self.parent[member]]
            member = self.parent[member]
        return member

    def join(self, group):
        roots = sorted({self.root(member) for member in group})
        leader = max(roots, key=lambda root: len(self.members[root]))
        for root in roots:
            if root != leader:
                self.parent[root] = leader
                self.members[leader].update(self.members.pop(root))
        return leader


def _task(kind, nodes, parts=(), dependencies=(), **fields):
    return {'kind': kind, 'nodes': nodes, 'parts': list(parts), 'dependencies': list(dependencies),
            'status': 'pending', 'attempts': 0, 'window_attempts': 0, 'not_before': 0, **fields}


class _ReadyQueue:
    """Release barriers incrementally and rank ready work in two dispatch pools."""

    def __init__(self, run):
        self.run, self.tasks = run, run.tasks
        self.successors = defaultdict(list)
        self.remaining = {}
        self.ready, self.versions = set(), Counter()
        self.heaps, self.delayed = {False: [], True: []}, []
        self.finished = {key for key, task in self.tasks.items() if task['status'] in TERMINAL}
        self.edge_readers = defaultdict(set)
        for key in self.tasks:
            self.register(key)
        for key in self.tasks:
            self.enqueue(key)

    def register(self, key):
        task = self.tasks[key]
        deps = [dep for dep in task['dependencies'] if dep not in self.finished]
        self.remaining[key] = len(deps)
        for dep in deps:
            self.successors[dep].append(key)
        if task['kind'] == 'edge_plan':
            for node in task['nodes']:
                self.edge_readers[node].add(key)

    def enqueue(self, key):
        task = self.tasks[key]
        if self.remaining[key] or key in self.finished:
            return
        if task['kind'] == 'barrier' or task['status'] == 'waiting_children':
            self.run.update(tasks={key: {'status': 'done'}})
            self.finish(key)
        elif task['status'] == 'pending':
            self.ready.add(key)
            self.refresh(key)

    def finish(self, key):
        self.ready.discard(key)
        if key in self.finished:
            return
        self.finished.add(key)
        for child in self.successors.pop(key, ()):
            self.remaining[child] -= 1
            self.enqueue(child)

    def expand(self, key, children):
        self.register(key)
        for child in children:
            self.register(child)
            self.enqueue(child)

    def refresh(self, key):
        task = self.tasks[key]
        self.versions[key] += 1
        version = self.versions[key]
        if task['not_before'] > time.time():
            heapq.heappush(self.delayed, (task['not_before'], key, version))
            return
        snapshot = task.get('snapshot')
        size = len(snapshot['mapping']) if snapshot else sum(
            sum(entry in self.run.active for entry in part) for part in task['parts'])
        heapq.heappush(self.heaps[task['kind'] in CROSS], (-min(REQUEST_LIMIT, size), key, version))

    def invalidate(self, nodes):
        keys = set().union(*(self.edge_readers[node] for node in nodes))
        for key in sorted(keys & self.ready):
            self.refresh(key)
        for cross, heap in self.heaps.items():
            if len(heap) > 2 * len(self.ready) + 64:
                self.heaps[cross] = [item for item in heap if self.valid(item[1:])]
                heapq.heapify(self.heaps[cross])

    def valid(self, item):
        key, version = item
        return key in self.ready and self.versions[key] == version

    def deadline(self):
        while self.delayed and not self.valid(self.delayed[0][1:]):
            heapq.heappop(self.delayed)
        return self.delayed[0][0] if self.delayed else None

    def next_pool(self):
        while (deadline := self.deadline()) is not None and deadline <= time.time():
            _, key, _ = heapq.heappop(self.delayed)
            self.refresh(key)
        available = []
        for cross, heap in self.heaps.items():
            while heap and not self.valid(heap[0][1:]):
                heapq.heappop(heap)
            if heap:
                available.append((heap[0], cross))
        return min(available)[1] if available else None

    def take(self, cross, capacity, leased, *, seed=False):
        heap = self.heaps[cross]
        deferred = []
        try:
            # A bounded search avoids repeatedly scanning thousands of siblings
            # whose leases intersect the seed. Every item can still seed a pack.
            while heap and (seed or len(deferred) < 64):
                item = heapq.heappop(heap)
                _, key, version = item
                if not self.valid((key, version)):
                    continue
                task = self.tasks[key]
                if leased.intersection(task['nodes']) or (not seed and task.get('solo')):
                    deferred.append(item)
                    continue
                if task['kind'] in PLANNERS:
                    self.ready.remove(key)
                    self.run.materialize(key, self)
                    heap = self.heaps[cross]
                    continue
                if -item[0] > capacity:
                    deferred.append(item)
                    continue
                snapshot = task.get('snapshot') or self.run.snapshot(task, task['parts'])
                if leased.intersection(snapshot['lease_nodes']):
                    deferred.append(item)
                    continue
                self.ready.remove(key)
                return key, snapshot
        finally:
            for item in deferred:
                if self.valid(item[1:]):
                    heapq.heappush(self.heaps[cross], item)
        return None

    def pack(self):
        while (cross := self.next_pool()) is not None:
            first = self.take(cross, REQUEST_LIMIT, set(), seed=True)
            if first is None:
                continue
            key, snapshot = first
            pack = {key: snapshot}
            if not self.tasks[key].get('solo'):
                leased = set(snapshot['lease_nodes'])
                size = len(snapshot['mapping'])
                while size + 2 <= REQUEST_LIMIT:
                    item = self.take(cross, REQUEST_LIMIT - size, leased)
                    if item is None:
                        break
                    key, snapshot = item
                    pack[key] = snapshot
                    size += len(snapshot['mapping'])
                    leased.update(snapshot['lease_nodes'])
            return pack
        return {}


class _PackedFormatError(RuntimeError):
    pass


def _is_format_error(exc):
    while exc is not None:
        if isinstance(exc, (InvalidOutput, json.JSONDecodeError)):
            return True
        exc = exc.__cause__
    return False


class _Run:
    def __init__(self, store, graph, client, trace, configuration, state):
        self.store, self.graph, self.client, self.trace = store, graph, client, trace
        self.similarity = VectorSimilarity(store.vectors, threshold=configuration.get('embedding_threshold', THRESHOLD))
        self.children = getattr(trace, '_compact_v4_children', {})
        trace._compact_v4_children = self.children
        if state is None:
            tasks = self.plan(graph, configuration['expand'])
            state = {'configuration': configuration, 'run_id': uuid4().hex,
                     'identity': self.identity(), 'revision': store.revision,
                     'usage': store.usage.snapshot(store.entries, window_size=WINDOW_SIZE),
                     'owners': dict(graph.question_node), 'before': len(store.entries),
                     'active': sorted(store.entries), 'classes': [[i] for i in sorted(store.entries)],
                     'deleted': [], 'tasks': tasks, 'requests': {}, 'journal_sequence': 0}
            trace.emit('compact_plan', configuration=configuration, usage_snapshot=state['usage'],
                       nodes=len(graph.nodes), tasks=len(tasks))
            for key, task in tasks.items():
                if task['status'] == 'skipped':
                    trace.emit('compact_task_skipped', task=key, reason=task['skip_reason'])
        self.state = state
        self.tasks, self.requests, self.owner = state['tasks'], state['requests'], state['owners']
        self.classes = _UnionFind(state['classes'])
        self.active, self.deleted = set(state['active']), set(state['deleted'])
        self.dirty = {root for root, group in self.classes.members.items() if len(group & self.active) > KEEP_COUNT}
        self.leases, self.pending = Counter(), {}
        self.completed_nodes = set()
        for key, task in self.tasks.items():
            self.index_task(key, task, 1)
        self.restore()

    def identity(self):
        vectors = hashlib.sha256()
        for _, vector in sorted(self.store.vectors.items()):
            vectors.update(struct.pack(f'<{len(vector)}f', *vector))
        return _fingerprint({'revision': self.store.revision, 'vectors': vectors.hexdigest(),
                             'entries': [asdict(v) for _, v in sorted(self.store.entries.items())]})

    def plan(self, graph, expand):
        tasks = {}
        nodes = {node: sorted(value.questions) for node, value in sorted(graph.nodes.items())}
        for node, ids in nodes.items():
            dependencies = []
            for index, component in enumerate(node_components(ids, self.similarity.pairs)):
                key = f'component:{node}:{index}'
                dependencies.append(key)
                if len(component) == 1:
                    tasks[key] = _task('node', [node], [component], status='skipped',
                                       skip_reason='isolated_embedding_component')
                elif len(component) <= REQUEST_LIMIT:
                    tasks[key] = _task('node', [node], [component])
                else:
                    chunks = balanced_chunks(component, REQUEST_LIMIT)
                    keys = [f'{key}:chunk:{i}' for i in range(len(chunks))]
                    tasks.update({k: _task('chunk', [node], [chunk]) for k, chunk in zip(keys, chunks)})
                    tasks[key] = _task('merge_plan', [node], chunks, keys)
            status = 'done' if all(tasks[key]['status'] == 'skipped' for key in dependencies) else 'pending'
            tasks['node:' + node] = _task('barrier', [node], dependencies=dependencies, status=status)
        if expand:
            for a, b in sorted(tuple(sorted((n, c))) for n, v in graph.nodes.items() for c in v.children):
                delta = abs(len(graph.nodes[a].evidence) - len(graph.nodes[b].evidence))
                key = f'edge:{a}:{b}'
                tasks[key] = _task('edge_plan', [a, b], [nodes[a], nodes[b]], ['node:' + a, 'node:' + b],
                                   evidence_count_delta=delta)
                if delta != 1:
                    tasks[key].update(status='skipped', skip_reason='evidence_count_delta_not_one')
        return tasks

    def index_task(self, key, task, sign):
        if task['status'] not in TERMINAL and 'snapshot' in task:
            for node in task['snapshot']['lease_nodes']:
                self.leases[node] += sign
                if not self.leases[node]:
                    del self.leases[node]
        if task.get('pending_unions'):
            if sign == 1:
                self.pending[key] = task['pending_unions']
            else:
                del self.pending[key]
        if task['kind'] == 'barrier' and task['status'] in TERMINAL:
            if sign == 1:
                self.completed_nodes.add(task['nodes'][0])
            else:
                self.completed_nodes.remove(task['nodes'][0])

    def save(self):
        self.state.update(active=sorted(self.active), deleted=sorted(self.deleted),
                          classes=sorted(sorted(group) for group in self.classes.members.values()))
        self.trace.save('compact_state', self.state)
        self.last_snapshot = self.state['journal_sequence']

    def restore(self):
        self.last_snapshot = self.state['journal_sequence']
        for event in self.trace.events:
            if event['event'] != 'compact_state_update':
                continue
            if event['run_id'] != self.state['run_id']:
                raise ValueError('Compaction journal belongs to another run')
            if event['sequence'] <= self.last_snapshot:
                continue
            if event['sequence'] != self.state['journal_sequence'] + 1:
                raise ValueError('Compaction journal has a sequence gap')
            self.apply(event)

    def apply(self, event):
        for key, task in event['new_tasks'].items():
            self.tasks[key] = dict(task)
            self.index_task(key, self.tasks[key], 1)
        for key, patch in event['tasks'].items():
            task = self.tasks[key]
            self.index_task(key, task, -1)
            task.update(patch)
            self.index_task(key, task, 1)
        self.requests.update(event['requests'])
        for group in event['unions']:
            self.dirty.add(self.classes.join(group))
        self.active.difference_update(event['deleted'])
        self.deleted.update(event['deleted'])
        self.state['journal_sequence'] = event['sequence']

    def update(self, *, tasks=None, new_tasks=None, requests=None, unions=(), deleted=()):
        event = {'run_id': self.state['run_id'], 'sequence': self.state['journal_sequence'] + 1,
                 'tasks': tasks or {}, 'new_tasks': new_tasks or {}, 'requests': requests or {},
                 'unions': unions, 'deleted': deleted}
        self.trace.emit('compact_state_update', **event)
        self.apply(event)
        if event['sequence'] - self.last_snapshot >= SNAPSHOT_INTERVAL:
            self.save()

    def rank(self, members):
        return rank_group(members, self.state['usage'], window_size=WINDOW_SIZE, keep=KEEP_COUNT)

    def proxies(self, parts):
        """Choose the highest-ranked active member in each represented partition."""
        priority = {}
        representatives = []
        for part in parts:
            local = defaultdict(set)
            for entry in part:
                if entry in self.active:
                    local[self.classes.root(entry)].add(entry)
            proxies = []
            for root, allowed in sorted(local.items()):
                if root not in priority:
                    members = self.classes.members[root] & self.active
                    priority[root] = self.rank(members)['ranked'] if len(members) > 1 else list(members)
                proxies.append(next(i for i in priority[root] if i in allowed))
            representatives.append(sorted(proxies))
        return representatives

    def snapshot(self, task, parts):
        rows, mapping, partitions = [], {}, {}
        for partition, part in enumerate(parts):
            for proxy in part:
                i = len(rows) + 1
                rows.append({'id': i, 'question': self.store.entries[proxy].question})
                members = sorted(self.classes.members[self.classes.root(proxy)] & self.active)
                mapping[str(i)] = {'proxy': proxy, 'members': members}
                partitions[str(i)] = [partition]
        if not 2 <= len(rows) <= REQUEST_LIMIT:
            raise RuntimeError('Invalid LNG v4 snapshot size')
        payload = {'questions': rows}
        cross = task['kind'] in CROSS
        if cross:
            payload['partitions'] = [
                {'id': j, 'question_ids': [int(i) for i, part in partitions.items() if part == [j]]}
                for j in range(len(parts))
            ]
        value = {'messages': [{'role': 'system', 'content': COMPACT_EDGE_SYSTEM if cross else COMPACT_SYSTEM},
                              {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
                 'mapping': mapping, 'partitions': partitions if cross else None,
                 'lease_nodes': sorted(set(task['nodes']) | {
                     self.owner[i] for row in mapping.values() for i in row['members']
                 })}
        return {**value, 'fingerprint': _fingerprint(value)}

    def materialize(self, key, queue):
        task = self.tasks[key]
        parts = self.proxies(task['parts'])
        roots = {p: self.classes.root(p) for part in parts for p in part}

        batches, oversized = cross_batches(parts, self.similarity.pairs, lambda a, b: roots[a] != roots[b])
        children = {}
        for index, batch in enumerate(batches):
            child = _task(task['kind'].removesuffix('_plan'), task['nodes'])
            child['snapshot'] = self.snapshot(child, batch)
            children[f'{key}:part:{index:06d}'] = child
        if not children:
            has_comparison = sum(bool(part) for part in parts) >= 2 and len(set(roots.values())) >= 2
            why = 'embedding_below_threshold' if has_comparison else 'no_comparison_required'
            self.update(tasks={key: {'status': 'skipped', 'skip_reason': why}})
            self.trace.emit('compact_task_skipped', task=key, reason=why)
            queue.finish(key)
            queue.invalidate(self.settle())
            return
        # Freeze sibling inputs together. Pending siblings lease their endpoints
        # until the full split comparison has finished, just like in-flight work.
        self.update(new_tasks=children, tasks={key: {'status': 'waiting_children', 'matrix_components': oversized,
                                                     'dependencies': task['dependencies'] + list(children)}})
        queue.expand(key, children)

    def projected(self):
        """Project only committed roots connected by staged edge results."""
        task_groups = {
            key: [[self.classes.root(entry) for entry in group] for group in groups]
            for key, groups in self.pending.items()
        }
        involved = {root for groups in task_groups.values() for group in groups for root in group}
        projection = _UnionFind(([root] for root in sorted(involved)))
        for groups in task_groups.values():
            for group in groups:
                projection.join(group)
        components = {
            root: set().union(*(self.classes.members[member] for member in members))
            for root, members in projection.members.items()
        }
        response_components = {
            key: {projection.root(root) for group in groups for root in group}
            for key, groups in task_groups.items()
        }
        return involved, components, response_components

    def blocked(self, members):
        nodes = {self.owner[i] for i in members if i in self.active}
        return not nodes <= self.completed_nodes or any(self.leases[n] for n in nodes)

    def settle(self):
        if not self.pending and not self.dirty:
            return set()
        involved, projected, responses = self.projected()
        dirty = {self.classes.root(root) for root in self.dirty}
        separate = {root: self.classes.members[root] for root in sorted(dirty - involved)}
        blocked = {root for root, members in projected.items() if self.blocked(members)}
        readers = defaultdict(set)
        for key, roots in responses.items():
            for root in roots:
                readers[root].add(key)
        # One edge response remains staged as a whole. Blocking one group also
        # blocks its other groups, then every connected response.
        waiting, visited = list(blocked), set()
        while waiting:
            for key in readers[waiting.pop()] - visited:
                visited.add(key)
                added = responses[key] - blocked
                blocked.update(added)
                waiting.extend(added)
        safe = [group for root, group in projected.items() if root not in blocked]
        safe.extend(group for group in separate.values() if not self.blocked(group))
        applied = {key: self.pending[key] for key, roots in responses.items() if not roots & blocked}
        patches = {key: {'pending_unions': [], 'result_applied': True} for key in applied}
        affected, deleted, audits = set(), set(), []
        for group in safe:
            affected.update(self.owner[i] for i in group)
            members = group & self.active
            if len(members) > KEEP_COUNT:
                ranking = self.rank(members)
                drop = sorted(members - set(ranking['retained']))
                deleted.update(drop)
                audits.append({'ranking': ranking, 'deleted': drop})
        if patches or deleted:
            self.update(tasks=patches, unions=[g for groups in applied.values() for g in groups],
                        deleted=sorted(deleted))
            if patches:
                self.trace.emit('compact_results_applied', tasks=sorted(patches), unions=applied)
            for audit in audits:
                self.trace.emit('compact_logical_delete', **audit)
        # Dirty roots are derived state. After recovery, all still-live duplicate
        # classes are marked dirty again before the next settlement.
        self.dirty = {self.classes.root(root) for root in self.dirty}
        self.dirty.difference_update(self.classes.root(next(iter(group))) for group in safe)
        return affected

    def make_request(self, keys, snaps):
        if sum(len(snap['mapping']) for snap in snaps) > REQUEST_LIMIT:
            raise RuntimeError('LNG v4 request exceeds its 25-question limit')
        if len(keys) == 1:
            snap = snaps[0]

            def validate(message):
                return [validate_groups(message, snap['mapping'], snap['partitions'])]

            return snap['messages'], validate
        leased = set()
        for snap in snaps:
            if leased.intersection(snap['lease_nodes']):
                raise RuntimeError('LNG v4 pack contains intersecting leases')
            leased.update(snap['lease_nodes'])
        messages, remaps = packed_messages(snaps)
        return messages, lambda message: validate_packed_groups(message, remaps)

    def child(self, request_id):
        if request_id not in self.children:
            directory = self.trace.directory / 'tasks' / _fingerprint(request_id) if self.trace.directory else None
            self.children[request_id] = Trace(directory)
        return self.children[request_id]

    def dispatch(self, pack):
        request_id = f'request:{self.state["journal_sequence"] + 1}'
        keys = list(pack)
        request = {'keys': keys, 'status': 'running'}
        tasks = {}
        for key, snapshot in pack.items():
            task = self.tasks[key]
            patch = {'status': 'running', 'attempts': task['attempts'] + 1,
                     'window_attempts': task['window_attempts'] + 1}
            if 'snapshot' not in task:
                patch['snapshot'] = snapshot
            tasks[key] = patch
        self.update(tasks=tasks, requests={request_id: request})
        messages, validate = self.make_request(keys, list(pack.values()))
        return request_id, messages, validate, self.child(request_id)

    def attempt(self, packed, messages, validate, trace):
        for attempt in range(PACK_FORMAT_ATTEMPTS if packed else 1):
            try:
                _, groups = self.client.chat(messages, [], validate, trace=trace, stage='compact_llm', retries=0)
            except Exception as exc:
                if not packed or not _is_format_error(exc):
                    raise
                if attempt + 1 == PACK_FORMAT_ATTEMPTS:
                    raise _PackedFormatError('Packed response failed format validation') from exc
            else:
                trace.save('accepted', {'fingerprint': _fingerprint(messages), 'groups': groups})
                return groups

    def accept(self, key, groups):
        task = self.tasks[key]
        mapping = task['snapshot']['mapping']
        unions = []
        for group in groups:
            members = set().union(*(set(mapping[str(i)]['members']) for i in group)) & self.active
            if members:
                unions.append(sorted(members))
        fields = {'status': 'done', 'equivalent_groups': groups}
        if task['kind'] == 'edge':
            fields.update(pending_unions=unions, result_applied=not unions)
            unions = []
        return fields, unions

    def accept_request(self, request_id, results, *, replay=False):
        request = self.requests[request_id]
        assert len(request['keys']) == len(results)
        patches, unions = {}, []
        for key, groups in zip(request['keys'], results):
            patches[key], added = self.accept(key, groups)
            unions.extend(added)
        self.update(tasks=patches, unions=unions, requests={request_id: {**request, 'status': 'done'}})
        for key, groups in zip(request['keys'], results):
            self.trace.emit('compact_task_accepted', task=key, request=request_id, groups=groups, replay=replay,
                            snapshot_fingerprint=self.tasks[key]['snapshot']['fingerprint'])

    def replay(self, request_id, request):
        keys = request['keys']
        snaps = [self.tasks[key]['snapshot'] for key in keys]
        messages, validate = self.make_request(keys, snaps)
        trace = self.child(request_id)
        receipt = trace.load('accepted')
        if receipt is not None:
            if receipt['fingerprint'] != _fingerprint(messages):
                raise ValueError('Accepted response belongs to a different request')
            groups = receipt['groups']
            if len(groups) != len(keys):
                raise ValueError('Accepted response has the wrong number of subtasks')
            for group, snap in zip(groups, snaps):
                validate_groups({'content': json.dumps({'equivalent_groups': group})},
                                snap['mapping'], snap['partitions'])
            return groups
        # A streaming adapter can persist a validated transport response
        # before the engine checkpoints its equivalent groups. No I/O to a
        # model is allowed during replay.
        restore = getattr(self.client, 'restore_compaction_response', None)
        if restore is not None:
            groups = restore(messages, validate, trace)
            if groups is not None:
                trace.save('accepted', {'fingerprint': _fingerprint(messages), 'groups': groups})
                return groups
        starts = {e['call_id']: e for e in trace.events if e['event'] == 'api_start'}
        decisions = {e['call_id']: e['accepted'] for e in trace.events if e['event'] == 'api_decision'}
        config = self.client.config
        expected = {'model': config.chat_model, 'messages': messages,
                    'temperature': config.temperature, 'max_tokens': config.max_tokens}
        endpoint = config.base_url.rstrip('/') + config.chat_path
        for event in reversed(trace.events):
            if event['event'] != 'api_response' or decisions.get(event['call_id']) is False:
                continue
            call = starts.get(event['call_id'], {})
            if call.get('request') != expected or call.get('endpoint') != endpoint:
                continue
            try:
                _, groups = self.client.parse_chat(event['response'], [], validate)
            except (InvalidOutput, ValueError):
                continue
            if event['call_id'] not in decisions:
                trace.emit('api_decision', call_id=event['call_id'], accepted=True, recovered=True)
            trace.save('accepted', {'fingerprint': _fingerprint(messages), 'groups': groups})
            return groups
        return None

    def fail(self, request_id, exc):
        request = self.requests[request_id]
        error = f'{type(exc).__name__}: {exc}'
        patches = {}
        for key in request['keys']:
            attempts = self.tasks[key]['window_attempts']
            if isinstance(exc, _PackedFormatError):
                patch = {'status': 'pending', 'solo': True, 'window_attempts': 0, 'not_before': 0}
            elif attempts >= TASK_ATTEMPTS:
                patch = {'status': 'failed'}
            else:
                patch = {'status': 'pending', 'not_before': time.time() +
                         self.client.config.retry_delay_seconds * 2 ** (attempts - 1)}
            patches[key] = {**patch, 'error': error}
        self.update(tasks=patches, requests={request_id: {**request, 'status': 'failed', 'error': error}})
        self.trace.emit('compact_pack_fallback' if isinstance(exc, _PackedFormatError) else
                        'compact_attempt_failed', request=request_id, tasks=request['keys'], error=error)
        return any(patch['status'] == 'failed' for patch in patches.values())

    def recover(self, retry_failed):
        for request_id, request in list(self.requests.items()):
            if request['status'] != 'running':
                continue
            groups = self.replay(request_id, request)
            if groups is not None:
                self.accept_request(request_id, groups, replay=True)
            else:
                child = self.child(request_id)
                invalid = sum(e['event'] == 'api_decision' and not e['accepted'] and
                              e.get('error', '').startswith(('InvalidOutput:', 'JSONDecodeError:'))
                              for e in child.events)
                error = (_PackedFormatError('Recovered format failures') if len(request['keys']) > 1 and
                         invalid >= PACK_FORMAT_ATTEMPTS else RuntimeError('Interrupted request'))
                self.fail(request_id, error)
        failed = [key for key, task in self.tasks.items() if task['status'] == 'failed']
        if failed and not retry_failed:
            raise CompactionFailed('Retry window exhausted; explicit retry_failed required: ' + ', '.join(failed))
        if failed:
            self.update(tasks={k: {'status': 'pending', 'window_attempts': 0, 'not_before': 0} for k in failed})
            self.trace.emit('compact_recovery_window', tasks=failed)

    def execute(self, retry_failed):
        futures, stopped = {}, False
        # The initial snapshot must exist before any journal transition.
        if not self.state['journal_sequence']:
            self.save()
        try:
            self.recover(retry_failed)
            queue = _ReadyQueue(self)
            queue.invalidate(self.settle())
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                while True:
                    while not stopped and len(futures) < WORKERS:
                        pack = queue.pack()
                        if not pack:
                            break
                        request, messages, validate, child = self.dispatch(pack)
                        future = pool.submit(self.attempt, len(pack) > 1, messages, validate, child)
                        futures[future] = request
                    deadline = queue.deadline()
                    if not futures:
                        if stopped or len(queue.finished) == len(self.tasks):
                            break
                        if deadline is None:
                            raise RuntimeError('Unfinished compaction work has no runnable dependency')
                        time.sleep(max(0, min(deadline - time.time(), 1.0)))
                        continue
                    timeout = (max(0, deadline - time.time()) if deadline is not None and
                               len(futures) < WORKERS and not stopped else None)
                    done, _ = wait(futures, timeout=timeout, return_when=FIRST_COMPLETED)
                    for future in sorted(done, key=lambda f: futures[f]):
                        request = futures.pop(future)
                        keys = self.requests[request]['keys']
                        try:
                            groups = future.result()
                        except Exception as exc:
                            stopped |= self.fail(request, exc)
                            for key in keys:
                                queue.enqueue(key)
                        else:
                            self.accept_request(request, groups)
                            for key in keys:
                                queue.finish(key)
                    queue.invalidate(self.settle())
        finally:
            self.save()
        if stopped:
            raise CompactionFailed('Compaction stopped with preserved snapshots; no physical deletion committed')
        if self.pending or self.dirty or any(task['status'] not in TERMINAL for task in self.tasks.values()):
            raise RuntimeError('Unsettled compaction work prevents physical commit')
        if self.identity() != self.state['identity'] or self.store.usage.revision != self.state['usage']['revision']:
            raise ValueError('Cache or usage changed during compaction')
        self.store.delete_many(self.deleted, expected_revision=self.state['revision'],
                               expected_usage_revision=self.state['usage']['revision'],
                               compaction_id=self.state['run_id'])
        self.repair_graph()

    def repair_graph(self):
        for entry in sorted(self.deleted):
            if entry in self.graph.question_node:
                self.graph.remove(entry)

    def result(self):
        combined = Trace()
        combined.events = list(self.trace.events)
        for request in self.requests:
            combined.events.extend(self.child(request).events)
        summaries = combined.summary()
        summaries.update(packed_dispatches=sum(len(r['keys']) > 1 for r in self.requests.values()),
                         single_dispatches=sum(len(r['keys']) == 1 for r in self.requests.values()))
        return CompactionResult(self.state['before'], len(self.active), sorted(self.deleted),
                                len(self.classes.members),
                                len({tuple(r['keys']) for r in self.requests.values()}), [],
                                [key for key, t in self.tasks.items() if t['status'] == 'skipped'], summaries)


def compact(store, graph, client, *, expand=True, workers=WORKERS, trace=None, retry_failed=False,
            compaction_similarity_threshold=THRESHOLD):
    """Compact an independent writable copy of the initial store with 30 workers."""
    if type(workers) is not int or workers != WORKERS:
        raise ValueError(f'LNG v4 requires exactly {WORKERS} workers')
    trace = trace or Trace()
    configuration = {'algorithm': 'lng_v4', 'expand': expand, 'workers': workers,
                     'embedding_threshold': compaction_similarity_threshold, 'request_limit': REQUEST_LIMIT,
                     'keep': KEEP_COUNT, 'window_size': WINDOW_SIZE, 'prompt_sha256': hashlib.sha256(COMPACT_SYSTEM.encode()).hexdigest(),
                     'model': asdict(client.config), 'implementation': implementation_signature()}
    state = trace.load('compact_state')
    if state and state['configuration'] != configuration:
        raise ValueError('Compaction checkpoint belongs to a different configuration')
    run = _Run(store, graph, client, trace, configuration, state)
    if run.state.get('result'):
        return CompactionResult(**run.state['result'])
    with trace.span('compact_wall'):
        if store.compaction_revision(run.state['run_id']) is not None:
            run.repair_graph()
            trace.emit('compact_commit_recovered', run_id=run.state['run_id'])
        else:
            if run.identity() != run.state['identity'] or store.usage.revision != run.state['usage']['revision']:
                raise ValueError('Cache or usage changed since compaction snapshot')
            run.execute(retry_failed)
    result = run.result()
    run.state['result'] = asdict(result)
    run.save()
    return result
