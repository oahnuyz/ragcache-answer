"""Fixed-edge LNG compaction with one shared request pool and durable snapshots."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
import hashlib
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
                    tasks[f'edge:{a}:{b}'] = self.new_task('edge', [a, b], [nodes[a], nodes[b]],
                                                        ['node:' + a, 'node:' + b])
            state = {'configuration': config, 'run_id': uuid4().hex, 'revision': store.revision,
                     'identity': self.identity(), 'usage': store.usage.snapshot(store.entries),
                     'nodes': nodes, 'edges': edges, 'before': len(store.entries),
                     'active': sorted(store.entries), 'classes': [[i] for i in sorted(store.entries)],
                     'tasks': tasks, 'deleted': [], 'recoveries': 0}
            trace.emit('compact_plan', nodes=nodes, edges=edges, configuration=config,
                       usage_snapshot=state['usage'])
        self.state = state
        self._class_source = None
        self._class_index = {}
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

    def snapshot(self, task):
        active = set(self.state['active'])
        parts = [set(p) & active for p in task['parts']]
        if task['kind'] == 'edge' and any(not p for p in parts):
            return None
        allowed = set().union(*parts)
        rows, mapping, partitions = [], {}, {}
        if self._class_source is not self.state['classes']:
            self._class_index = {i: tuple(g) for g in self.state['classes'] for i in g}
            self._class_source = self.state['classes']
        relevant = sorted({self._class_index[i] for i in allowed})
        for group in relevant:
            members = set(group) & active
            if not members.intersection(allowed):
                continue
            # A known class appears only once, including on an edge. Its other
            # surviving members are hidden, never lost from the expansion map.
            ranked = rank_group(members, self.state['usage'])
            proxy = ranked['ranked'][0]
            idx = len(rows) + 1
            rows.append({'id': idx, 'question': self.store.entries[proxy].question})
            mapping[str(idx)] = {'proxy': proxy, 'members': sorted(members)}
            partitions[str(idx)] = [j for j, p in enumerate(parts) if p.intersection(members)]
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
            return
        mapping = task['snapshot']['mapping']
        classes = [set(g) for g in self.state['classes']]
        active = set(self.state['active'])
        for group in groups:
            members = set().union(*(set(mapping[str(i)]['members']) for i in group)) & active
            matched = [g for g in classes if g.intersection(members)]
            members.update(set().union(*matched))
            classes = [g for g in classes if not g.intersection(members)] + [members]
        self.state['classes'] = sorted([sorted(g) for g in classes])
        task.update(status='done', equivalent_groups=groups)
        self.trace.emit('compact_task_accepted', task=key, groups=groups, replay=replay,
                        snapshot_fingerprint=task['snapshot']['fingerprint'])
        self.save()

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
        for group in self.state['classes']:
            members = set(group) & active
            nodes = {self.owner[i] for i in members}
            if len(members) <= KEEP_COUNT or not nodes <= completed or nodes.intersection(leases):
                continue
            ranking = rank_group(members, self.state['usage'])
            deleted = members - set(ranking['retained'])
            active.difference_update(deleted)
            self.trace.emit('compact_logical_delete', ranking=ranking, deleted=sorted(deleted))
        if active != set(self.state['active']):
            self.state['active'] = sorted(active)
            self.state['deleted'] = sorted(set(self.owner) - active)
            self.save()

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
        for key, task in tasks.items():
            if self.replay(key):
                continue
            if task['status'] == 'running':
                task['status'] = 'failed' if task['window_attempts'] >= 4 else 'pending'
        failed = [k for k, t in tasks.items() if t['status'] == 'failed']
        if failed and not retry_failed:
            self.save()
            raise CompactionFailed('Retry window exhausted; explicit retry_failed required: ' + ', '.join(failed))
        if failed:
            self.state['recoveries'] += 1
            for key in failed:
                tasks[key].update(status='pending', window_attempts=0, not_before=0)
            self.trace.emit('compact_recovery_window', tasks=failed, recovery=self.state['recoveries'])
        self.save()
        futures, stopped = {}, False
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                self.settle()
                ready = []
                if not stopped and len(futures) < workers:
                    for key, task in tasks.items():
                        if task['status'] != 'pending' or task['not_before'] > time.time():
                            continue
                        if not all(tasks[d]['status'] in ('done', 'skipped') for d in task['dependencies']):
                            continue
                        snap = task.get('snapshot') or self.snapshot(task)
                        if snap is None:
                            task['status'] = 'skipped'
                            self.trace.emit('compact_task_skipped', task=key, reason='no_comparison_required')
                            self.save()
                            continue
                        ready.append((-len(snap['mapping']), key))
                    for _, key in sorted(ready):
                        if len(futures) >= workers:
                            break
                        task = tasks[key]
                        # Construct snapshots at dispatch, never cache a stale
                        # ready-queue candidate list across a logical deletion.
                        task.setdefault('snapshot', self.snapshot(task))
                        task.update(status='running', attempts=task['attempts'] + 1,
                                    window_attempts=task['window_attempts'] + 1)
                        self.save()
                        futures[pool.submit(self.attempt, key)] = key
                if not futures:
                    if stopped or all(t['status'] in ('done', 'skipped') for t in tasks.values()):
                        break
                    # Backoff uses no worker slot. Dependencies are re-evaluated
                    # immediately after singleton/empty tasks have completed.
                    deadlines = [t['not_before'] for t in tasks.values() if t['status'] == 'pending']
                    delay = max(0, min(deadlines) - time.time()) if deadlines else 0
                    if delay:
                        time.sleep(min(delay, 0.1))
                    continue
                # Wake for a completion or the next eligible retry, never poll
                # a full pool and rewrite its large checkpoint while it waits.
                deadlines = [t['not_before'] for t in tasks.values()
                             if t['status'] == 'pending' and t['not_before'] > time.time()
                             and all(tasks[d]['status'] in ('done', 'skipped') for d in t['dependencies'])]
                timeout = (max(0, min(deadlines) - time.time())
                           if deadlines and len(futures) < workers and not stopped else None)
                done, _ = wait(futures, timeout=timeout, return_when=FIRST_COMPLETED)
                for future in sorted(done, key=lambda f: futures[f]):
                    key = futures.pop(future)
                    task = tasks[key]
                    try:
                        groups = future.result()
                    except Exception as exc:
                        task['error'] = type(exc).__name__ + ': ' + str(exc)
                        if task['window_attempts'] >= 4:
                            task['status'] = 'failed'
                            stopped = True
                        else:
                            task.update(status='pending', not_before=time.time() +
                                        self.client.config.retry_delay_seconds * 2 ** (task['window_attempts'] - 1))
                        self.trace.emit('compact_attempt_failed', task=key, error=task['error'],
                                        window_attempts=task['window_attempts'])
                        self.save()
                    else:
                        # Coordinator/storage failures are not model retries.
                        self.accept(key, groups)
        self.settle()
        if any(t['status'] == 'failed' for t in tasks.values()):
            raise CompactionFailed('Compaction stopped with preserved snapshots; no physical deletion committed')
        if self.identity() != self.state['identity'] or self.store.usage.revision != self.state['usage']['revision']:
            raise ValueError('Cache or usage changed during compaction')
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
    configuration = {'algorithm': 'fixed_edges_v1', 'expand': expand, 'workers': workers,
                     'chunk_size': CHUNK_SIZE, 'keep': KEEP_COUNT, 'prompt': PROMPT_VERSION,
                     'model': asdict(client.config), 'implementation': implementation_signature()}
    state = trace.load('compact_state')
    if state and state['configuration'] != configuration:
        raise ValueError('Compaction checkpoint belongs to a different configuration')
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
