"""Fixed-edge LNG compaction with one shared request pool and durable snapshots."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
import hashlib
import heapq
import json
import time
from uuid import uuid4

from .lng import LNG
from .models import InvalidOutput, ModelClient, json_content
from .prompts import COMPACT_SYSTEM, PROMPT_VERSION
from .scoring import CHUNK_SIZE, KEEP_COUNT, rank_group
from .store import CacheStore
from .trace import Trace, implementation_signature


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


def validate_groups(message, mapping, partitions=None):
    value = json_content(message)
    if not isinstance(value, dict) or set(value) != {"equivalent_groups"}:
        raise InvalidOutput("Expected only equivalent_groups")
    groups = value["equivalent_groups"]
    if not isinstance(groups, list):
        raise InvalidOutput("equivalent_groups must be an array")
    seen = set()
    for group in groups:
        if not isinstance(group, list) or len(group) < 2:
            raise InvalidOutput("Each equivalence group needs at least two input IDs")
        if any(type(i) is not int or str(i) not in mapping for i in group):
            raise InvalidOutput("Use exact integer IDs from this request")
        if len(set(group)) != len(group) or seen.intersection(group):
            raise InvalidOutput("An ID cannot occur twice or in multiple groups")
        if partitions and len(set().union(*(set(partitions[str(i)]) for i in group))) < 2:
            raise InvalidOutput("Only cross-partition groups are requested")
        seen.update(group)
    return groups


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _merged_classes(classes, unions):
    """Build a projection without publishing it to subsequent requests."""
    classes = [set(g) for g in classes]
    for ids in unions:
        members = set(ids)
        if not members:
            continue
        matched = [g for g in classes if g.intersection(members)]
        members.update(set().union(*matched))
        classes = [g for g in classes if not g.intersection(members)] + [members]
    return sorted(sorted(g) for g in classes)


def _apply_update(state, update):
    """Replay a coordinator transition in its original order, without model calls."""
    for key, fields in update.get('tasks', {}).items():
        state['tasks'][key].update(fields)
    if update.get('unions'):
        state['classes'] = _merged_classes(state['classes'], update['unions'])
    state.update(update.get('fields', {}))
    state['journal_sequence'] = update['sequence']


def _restore_updates(state, events):
    for event in events:
        if event['event'] != 'compact_state_update':
            continue
        if event['run_id'] != state['run_id']:
            raise ValueError('Compaction journal belongs to another run')
        if event['sequence'] <= state['journal_sequence']:
            continue
        if event['sequence'] != state['journal_sequence'] + 1:
            raise ValueError('Compaction journal has a sequence gap')
        _apply_update(state, event)


class _ReadyQueue:
    """Dependency notifications and versioned, exact displayed-size priorities."""

    def __init__(self, run):
        self.run, self.tasks = run, run.state['tasks']
        self.successors = {key: [] for key in self.tasks}
        self.remaining, self.edge_readers = {}, {}
        self.notified = {k for k, t in self.tasks.items() if t['status'] in ('done', 'skipped')}
        self.ready, self.versions = set(), {}
        self.heap, self.delayed = [], []
        for key, task in self.tasks.items():
            self.remaining[key] = sum(d not in self.notified for d in task['dependencies'])
            for dep in task['dependencies']:
                self.successors[dep].append(key)
            if task['kind'] == 'edge':
                for node in task['nodes']:
                    self.edge_readers.setdefault(node, set()).add(key)
        for key in self.tasks:
            if not self.remaining[key]:
                self.enqueue(key)

    def enqueue(self, key):
        if self.tasks[key]['status'] != 'pending' or self.remaining[key]:
            return
        self.ready.add(key)
        self.refresh(key)

    def refresh(self, key):
        if key not in self.ready:
            return
        task = self.tasks[key]
        version = self.versions[key] = self.versions.get(key, 0) + 1
        if task['not_before'] > time.time():
            heapq.heappush(self.delayed, (task['not_before'], key, version))
            return
        size = self.run.display_size(task)
        if not size:
            self.run.skip(key)
            self.finish(key)
        else:
            heapq.heappush(self.heap, (-size, key, version))

    def finish(self, key):
        self.ready.discard(key)
        if key in self.notified:
            return
        self.notified.add(key)
        for child in self.successors[key]:
            self.remaining[child] -= 1
            if not self.remaining[child]:
                self.enqueue(child)

    def invalidate(self, nodes):
        # A class can span more than the two input endpoints. Callers supply
        # owners of every affected member, including hidden representatives.
        affected = set().union(*(self.edge_readers.get(n, set()) for n in nodes))
        for key in sorted(affected & self.ready):
            if 'snapshot' not in self.tasks[key]:  # Retry inputs are immutable.
                self.refresh(key)
        if len(self.heap) > 2 * len(self.ready) + 64:
            self.heap = [v for v in self.heap if self.valid(v[1], v[2])]
            heapq.heapify(self.heap)

    def valid(self, key, version):
        return key in self.ready and self.versions[key] == version

    def deadline(self):
        while self.delayed and not self.valid(self.delayed[0][1], self.delayed[0][2]):
            heapq.heappop(self.delayed)
        return self.delayed[0][0] if self.delayed else None

    def pop(self):
        while self.deadline() is not None and self.deadline() <= time.time():
            _, key, _ = heapq.heappop(self.delayed)
            self.refresh(key)
        while self.heap:
            _, key, version = heapq.heappop(self.heap)
            if self.valid(key, version):
                self.ready.remove(key)
                return key
        return None


class _Run:
    def __init__(self, store, graph, client, trace, config, state):
        self.store, self.graph, self.client, self.trace = store, graph, client, trace
        self.config = config
        if state is None:
            nodes = {n: sorted(v.questions) for n, v in sorted(graph.nodes.items())}
            edges = sorted({tuple(sorted((n, c))) for n, v in graph.nodes.items() for c in v.children})
            tasks = {}
            for n, ids in nodes.items():
                chunks = [ids[k:k + CHUNK_SIZE] for k in range(0, len(ids), CHUNK_SIZE)]
                if len(chunks) <= 1:
                    tasks['node:' + n] = self.new_task('node', [n], [ids])
                else:
                    children = []
                    for j, chunk in enumerate(chunks):
                        key = f'chunk:{n}:{j:06d}'
                        tasks[key] = self.new_task('chunk', [n], [chunk])
                        children.append(key)
                    tasks['node:' + n] = self.new_task('merge', [n], chunks, children)
            if config['expand']:
                for a, b in edges:
                    task = self.new_task('edge', [a, b], [nodes[a], nodes[b]], ['node:' + a, 'node:' + b])
                    task['evidence_count_delta'] = abs(len(graph.nodes[a].evidence) - len(graph.nodes[b].evidence))
                    if task['evidence_count_delta'] != 1:
                        task.update(status='skipped', skip_reason='evidence_count_delta_not_one')
                    tasks[f'edge:{a}:{b}'] = task
            # Deterministic no-request work is completed in memory as one batch.
            # Its audit events are small; no full checkpoint per skipped task.
            for key, task in tasks.items():
                if task['kind'] in ('node', 'chunk') and len(task['parts'][0]) < 2:
                    task.update(status='skipped', skip_reason='no_comparison_required')
            state = {'configuration': config, 'run_id': uuid4().hex, 'revision': store.revision,
                     'identity': self.identity(), 'usage': store.usage.snapshot(store.entries),
                     'nodes': nodes, 'edges': edges, 'before': len(store.entries),
                     'active': sorted(store.entries), 'classes': [[i] for i in sorted(store.entries)],
                     'tasks': tasks, 'deleted': [], 'recoveries': 0, 'journal_sequence': 0}
            trace.emit('compact_plan', nodes=nodes, edges=edges, configuration=config,
                       usage_snapshot=state['usage'])
            for key, task in tasks.items():
                if task['status'] == 'skipped':
                    trace.emit('compact_task_skipped', task=key, reason=task['skip_reason'])
        self.state = state
        self._unsaved_updates = 0
        self._class_source = None
        self._class_index = {}
        self._active_source = None
        self._active = set()
        self.owner = {i: n for n, ids in state['nodes'].items() for i in ids}
        self.children = getattr(trace, '_compact_children', {})
        trace._compact_children = self.children

    @staticmethod
    def new_task(kind, nodes, parts, dependencies=()):
        return {'kind': kind, 'nodes': nodes, 'parts': parts, 'dependencies': list(dependencies),
                'status': 'pending', 'attempts': 0, 'window_attempts': 0, 'not_before': 0}

    def identity(self):
        return _fingerprint({'revision': self.store.revision,
                             'entries': [asdict(e) for e in sorted(self.store.entries.values(), key=lambda e: e.id)]})

    def save(self):
        self.trace.save('compact_state', self.state)
        self._unsaved_updates = 0

    def update(self, *, tasks=None, unions=(), **fields):
        # Write-ahead delta. Recovery replays transitions in coordinator order,
        # so asynchronous group merges/deletions never get reordered on restart.
        event = {'run_id': self.state['run_id'], 'sequence': self.state['journal_sequence'] + 1,
                 'tasks': tasks or {}, 'unions': unions, 'fields': fields}
        self.trace.emit('compact_state_update', **event)
        _apply_update(self.state, event)
        self._unsaved_updates += 1
        if self._unsaved_updates >= 128:
            self.save()

    def skip(self, key):
        self.update(tasks={key: {'status': 'skipped', 'skip_reason': 'no_comparison_required'}})
        self.trace.emit('compact_task_skipped', task=key, reason='no_comparison_required')

    def child(self, key):
        if key not in self.children:
            directory = self.trace.directory / 'tasks' / _fingerprint(key) if self.trace.directory else None
            self.children[key] = Trace(directory)
        return self.children[key]

    def summary(self):
        combined = Trace()
        combined.events = list(self.trace.events)
        for key, task in self.state['tasks'].items():
            if 'snapshot' in task:
                combined.events.extend(self.child(key).events)
        return combined.summary()

    def selection(self, task):
        if self._active_source is not self.state['active']:
            self._active = set(self.state['active'])
            self._active_source = self.state['active']
        active = self._active
        parts = [set(p) & active for p in task['parts']]
        if task['kind'] == 'edge' and any(not p for p in parts):
            return parts, []
        allowed = set().union(*parts)
        if self._class_source is not self.state['classes']:
            self._class_index = {i: tuple(g) for g in self.state['classes'] for i in g}
            self._class_source = self.state['classes']
        relevant = sorted({self._class_index[i] for i in allowed})
        if len(relevant) < 2 or (task['kind'] in ('edge', 'merge') and sum(bool(p) for p in parts) < 2):
            relevant = []
        # On an edge each endpoint supplies its own proxy. A globally known
        # class spanning both endpoints can have one local proxy in each part.
        # If there is only one known class in total, no comparison is needed.
        if task['kind'] == 'edge':
            displays = [(g, j) for j, p in enumerate(parts) for g in relevant if p.intersection(g)]
        else:
            displays = [(g, None) for g in relevant]
        return parts, displays

    def display_size(self, task):
        if 'snapshot' in task:
            return len(task['snapshot']['mapping'])
        return len(self.selection(task)[1])

    def snapshot(self, task):
        parts, relevant = self.selection(task)
        if not relevant:
            return None
        active = self._active
        rows, mapping, partitions = [], {}, {}
        for group, endpoint in relevant:
            members = set(group) & active
            # Keep the full class for expansion/ranking, but never borrow an
            # edge's displayed text from another endpoint or an outside node.
            ranked = rank_group(members, self.state['usage'])
            eligible = members if endpoint is None else members & parts[endpoint]
            proxy = next(i for i in ranked['ranked'] if i in eligible)
            idx = len(rows) + 1
            rows.append({'id': idx, 'question': self.store.entries[proxy].question})
            mapping[str(idx)] = {'proxy': proxy, 'members': sorted(members)}
            partitions[str(idx)] = ([endpoint] if endpoint is not None else
                                    [j for j, p in enumerate(parts) if p.intersection(members)])
        if len(rows) < 2:
            return None
        cross = task['kind'] in ('edge', 'merge')
        if cross and len(set().union(*(set(p) for p in partitions.values()))) < 2:
            return None
        data = {'questions': rows}
        if cross:
            data['partitions'] = [{'id': j, 'question_ids': [int(i) for i, p in partitions.items() if j in p]}
                                  for j in range(len(parts))]
        messages = [{'role': 'system', 'content': COMPACT_SYSTEM},
                    {'role': 'user', 'content': json.dumps(data, ensure_ascii=False)}]
        value = {'messages': messages, 'mapping': mapping, 'partitions': partitions if cross else None,
                 'lease_nodes': sorted({self.owner[i] for v in mapping.values() for i in v['members']})}
        value['fingerprint'] = _fingerprint(value)
        return value

    def accept(self, key, groups, *, replay=False):
        task = self.state['tasks'][key]
        if task['status'] == 'done':
            return set()
        mapping = task['snapshot']['mapping']
        active = set(self.state['active'])
        unions, touched = [], set()
        for group in groups:
            members = set().union(*(set(mapping[str(i)]['members']) for i in group)) & active
            unions.append(sorted(members))
            touched.update(members)
        affected = {self.owner[i] for g in self.state['classes'] if touched.intersection(g) for i in g}
        fields = {'status': 'done', 'equivalent_groups': groups}
        if task['kind'] == 'edge':
            # Acceptance is durable, but it must not change any future input
            # until all overlapping snapshot leases permit joint settlement.
            fields.update(pending_unions=unions, result_applied=not unions)
            self.update(tasks={key: fields})
            affected = set()
        else:
            self.update(tasks={key: fields}, unions=unions)
        self.trace.emit('compact_task_accepted', task=key, groups=groups, replay=replay,
                        snapshot_fingerprint=task['snapshot']['fingerprint'])
        return affected

    def replay(self, key):
        task = self.state['tasks'][key]
        if 'snapshot' not in task or task['status'] in ('done', 'skipped'):
            return False
        child, snap = self.child(key), task['snapshot']
        receipt = child.load('accepted')
        if receipt:
            if receipt['fingerprint'] != snap['fingerprint']:
                raise ValueError('Accepted response belongs to another snapshot')
            groups = validate_groups({'content': json.dumps({'equivalent_groups': receipt['groups']})},
                                     snap['mapping'], snap['partitions'])
            self.accept(key, groups, replay=True)
            return True
        # Covers a crash after the complete HTTP response but before saving its
        # validated receipt. Only the same immutable request may be reused.
        starts = {e['call_id']: e for e in child.events if e['event'] == 'api_start'}
        for event in reversed(child.events):
            if event['event'] != 'api_response':
                continue
            start = starts.get(event['call_id'], {})
            expected = {'model': self.client.config.chat_model, 'messages': snap['messages'],
                        'temperature': self.client.config.temperature, 'max_tokens': self.client.config.max_tokens}
            endpoint = self.client.config.base_url.rstrip('/') + self.client.config.chat_path
            if start.get('request') != expected or start.get('endpoint') != endpoint:
                continue
            try:
                _, groups = self.client.parse_chat(event['response'], [],
                    lambda m: validate_groups(m, snap['mapping'], snap['partitions']))
            except (InvalidOutput, ValueError):
                continue
            child.save('accepted', {'fingerprint': snap['fingerprint'], 'groups': groups})
            self.accept(key, groups, replay=True)
            return True
        return False

    def settle(self):
        # Whole-node internal processing finishes before any pruning of its
        # chunk results. Edge pruning waits for all intersecting snapshot leases.
        tasks = self.state['tasks']
        completed = {n for n in self.state['nodes'] if tasks['node:' + n]['status'] in ('done', 'skipped')}
        leases = set().union(*(set(t['snapshot']['lease_nodes']) for t in tasks.values()
                             if 'snapshot' in t and t['status'] in ('pending', 'running', 'failed')))
        active = set(self.state['active'])
        pending = {k: t['pending_unions'] for k, t in tasks.items() if t.get('pending_unions')}
        projected = _merged_classes(self.state['classes'],
                                    [g for groups in pending.values() for g in groups]) if pending else self.state['classes']
        # Connect all overlapping staged results through the already committed
        # classes. A blocked component stays entirely invisible; do not prune
        # one of its subgroups while another overlapping result is waiting.
        component = {i: j for j, g in enumerate(projected) for i in g}
        result_components = {k: {component[i] for g in groups for i in g} for k, groups in pending.items()}
        readers = {}
        for key, components in result_components.items():
            for j in components:
                readers.setdefault(j, set()).add(key)
        blocked = set()
        for j, group in enumerate(projected):
            nodes = {self.owner[i] for i in set(group) & active}
            if not nodes <= completed or nodes.intersection(leases):
                blocked.add(j)
        # One response stays staged as a whole. Propagate a blocked component
        # through overlapping pending responses, without declaring their
        # separate semantic groups equivalent to each other.
        waiting, visited = list(blocked), set()
        while waiting:
            for key in readers.get(waiting.pop(), ()):
                if key in visited:
                    continue
                visited.add(key)
                added = result_components[key] - blocked
                blocked.update(added)
                waiting.extend(added)
        affected, deletions = set(), []
        for j, group in enumerate(projected):
            if j in blocked:
                continue
            members = set(group) & active
            if len(members) <= KEEP_COUNT:
                continue
            ranking = rank_group(members, self.state['usage'])
            deleted = members - set(ranking['retained'])
            active.difference_update(deleted)
            affected.update(self.owner[i] for i in group)
            deletions.append({'ranking': ranking, 'deleted': sorted(deleted)})
        patches, applied = {}, []
        for key, groups in pending.items():
            if not result_components[key].intersection(blocked):
                applied.extend(groups)
                patches[key] = {'pending_unions': [], 'result_applied': True}
        if applied:
            touched = set().union(*(set(g) for g in applied))
            affected.update(self.owner[i] for g in projected if touched.intersection(g) for i in g)
        fields = {}
        if active != set(self.state['active']):
            fields = {'active': sorted(active), 'deleted': sorted(set(self.owner) - active)}
        if patches or fields:
            # One journal transition publishes classes, final retained members
            # and applied receipts together. Replay cannot observe half of it.
            self.update(tasks=patches, unions=applied, **fields)
            if patches:
                self.trace.emit('compact_results_applied', tasks=sorted(patches), unions=applied)
            for deletion in deletions:
                self.trace.emit('compact_logical_delete', **deletion)
        return affected

    def attempt(self, key):
        snap = self.state['tasks'][key]['snapshot']
        child = self.child(key)
        _, groups = self.client.chat(snap['messages'], [],
            lambda m: validate_groups(m, snap['mapping'], snap['partitions']),
            trace=child, stage='compact_llm', retries=0)
        child.save('accepted', {'fingerprint': snap['fingerprint'], 'groups': groups})
        return groups

    def execute(self, workers, retry_failed):
        tasks = self.state['tasks']
        recovered = {}
        for key, task in tasks.items():
            if self.replay(key):
                continue
            if task['status'] == 'running':
                recovered[key] = {'status': 'failed' if task['window_attempts'] >= 4 else 'pending'}
        if recovered:
            self.update(tasks=recovered)
        failed = [k for k, t in tasks.items() if t['status'] == 'failed']
        if failed and not retry_failed:
            self.save()
            raise CompactionFailed('Retry window exhausted; explicit retry_failed required: ' + ', '.join(failed))
        if failed:
            recovery = self.state['recoveries'] + 1
            self.update(tasks={key: {'status': 'pending', 'window_attempts': 0, 'not_before': 0}
                               for key in failed}, recoveries=recovery)
            self.trace.emit('compact_recovery_window', tasks=failed, recovery=recovery)
        self.settle()
        queue = _ReadyQueue(self)
        # All deterministic initial skips, plus any newly released no-op work,
        # are captured together before the first request is dispatched.
        self.save()
        futures, stopped = {}, False
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                while True:
                    while not stopped and len(futures) < workers:
                        key = queue.pop()
                        if key is None:
                            break
                        task = tasks[key]
                        fields = {'status': 'running', 'attempts': task['attempts'] + 1,
                                  'window_attempts': task['window_attempts'] + 1}
                        if 'snapshot' not in task:
                            fields['snapshot'] = self.snapshot(task)
                            if fields['snapshot'] is None:
                                raise RuntimeError('Ready input changed without invalidating its priority')
                        # Persist the exact input and attempt budget before any
                        # network call. Retrying never rebuilds this snapshot.
                        self.update(tasks={key: fields})
                        futures[pool.submit(self.attempt, key)] = key
                    deadline = queue.deadline()
                    if not futures:
                        if stopped or len(queue.notified) == len(tasks):
                            break
                        if deadline is None:
                            raise RuntimeError('Unfinished compaction tasks have no runnable dependencies')
                        time.sleep(max(0, min(deadline - time.time(), 1.0)))
                        continue
                    timeout = (max(0, deadline - time.time())
                               if deadline is not None and len(futures) < workers and not stopped else None)
                    done, _ = wait(futures, timeout=timeout, return_when=FIRST_COMPLETED)
                    completed, affected = [], set()
                    for future in sorted(done, key=lambda f: futures[f]):
                        key = futures.pop(future)
                        task = tasks[key]
                        try:
                            groups = future.result()
                        except Exception as exc:
                            error = type(exc).__name__ + ': ' + str(exc)
                            fields = {'error': error}
                            if task['window_attempts'] >= 4:
                                fields['status'] = 'failed'
                                stopped = True
                            else:
                                fields.update(status='pending', not_before=time.time() +
                                              self.client.config.retry_delay_seconds * 2 ** (task['window_attempts'] - 1))
                            self.update(tasks={key: fields})
                            self.trace.emit('compact_attempt_failed', task=key, error=error,
                                            window_attempts=task['window_attempts'])
                            queue.enqueue(key)
                        else:
                            affected.update(self.accept(key, groups))
                            completed.append(key)
                    affected.update(self.settle())
                    # Staged edge results do not invalidate priorities. Only
                    # applied merges/deletions may change future request inputs.
                    queue.invalidate(affected)
                    for key in completed:
                        queue.finish(key)
        finally:
            self.save()
        self.settle()
        if any(t['status'] == 'failed' for t in tasks.values()):
            raise CompactionFailed('Compaction stopped with preserved snapshots; no physical deletion committed')
        if any(t.get('pending_unions') for t in tasks.values()):
            raise RuntimeError('Unsettled edge results prevent physical commit')
        if self.identity() != self.state['identity'] or self.store.usage.revision != self.state['usage']['revision']:
            raise ValueError('Cache or usage changed during compaction')
        self.save()  # Durable logical result precedes the atomic physical commit.
        self.store.delete_many(self.state['deleted'], expected_revision=self.state['revision'],
                               expected_usage_revision=self.state['usage']['revision'], compaction_id=self.state['run_id'])
        self.repair_graph()

    def repair_graph(self):
        for i in self.state['deleted']:
            if i in self.graph.question_node:
                self.graph.remove(i)


def compact(store: CacheStore, graph: LNG, client: ModelClient, *, expand: bool = True,
            workers: int = 10, trace: Trace | None = None, retry_failed: bool = False) -> CompactionResult:
    """Run between workloads; no concurrent query/put. Physical commit is atomic."""
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer')
    trace = trace or Trace()
    configuration = {'algorithm': 'fixed_edges_v3', 'scheduler': 'dependency_heap_v1',
                     'checkpoint': 'ordered_journal_v2', 'edge_evidence_delta': 1,
                     'edge_results': 'staged_until_safe_v1', 'edge_proxies': 'per_endpoint_v1',
                     'expand': expand, 'workers': workers,
                     'chunk_size': CHUNK_SIZE, 'keep': KEEP_COUNT, 'prompt': PROMPT_VERSION,
                     'model': asdict(client.config), 'implementation': implementation_signature()}
    state = trace.load('compact_state')
    if state and state['configuration'] != configuration:
        raise ValueError('Compaction checkpoint belongs to a different configuration')
    if state:
        _restore_updates(state, trace.events)
    if state and state.get('result'):
        return CompactionResult(**state['result'])
    run = _Run(store, graph, client, trace, configuration, state)
    committed = store.compaction_revision(run.state['run_id']) is not None
    with trace.span('compact_wall'):
        if committed:
            run.repair_graph()
            trace.emit('compact_commit_recovered', run_id=run.state['run_id'])
        else:
            if run.identity() != run.state['identity'] or store.usage.revision != run.state['usage']['revision']:
                raise ValueError('Cache or usage changed since compaction snapshot')
            run.execute(workers, retry_failed)
    tasks = run.state['tasks']
    result = CompactionResult(run.state['before'], len(run.state['active']), run.state['deleted'],
                              len(run.state['classes']), sum('snapshot' in t for t in tasks.values()), [],
                              [k for k, t in tasks.items() if t['status'] == 'skipped'], run.summary())
    run.state['result'] = asdict(result)
    run.save()
    return result
