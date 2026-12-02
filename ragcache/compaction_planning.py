"""Deterministic vector pruning, request sizing and packed response validation."""
from __future__ import annotations

from itertools import combinations, product
import json
import math

try:
    import numpy as np
except ImportError:
    np = None

from .models import InvalidOutput, json_content
from .prompts import COMPACT_SYSTEM

THRESHOLD = 0.35
REQUEST_LIMIT = 25
PAIR_PART_LIMIT = 12

_FLAT_RULE = "没有 partitions 时正常比较全部输入问题。"
_PARTITION_RULE = (
    "如果输入包含 partitions，各分组内部已经处理过，已确认的同义问题只展示一个代表；\n"
    "仅寻找跨分组的重复，不重复进行分组内部比较。" + _FLAT_RULE + "\n\n"
)
_CORE = COMPACT_SYSTEM.split("\n只输出 JSON", 1)[0]
_PACKED_RESULTS = """
只输出 JSON {"results":[{"task_id":1,"equivalent_groups":[[1,4]]}]}，不输出解释。
每个输入 task_id 必须恰好返回一次。仅使用本子任务中的整数问题 ID，禁止跨 task_id 合并。
每组至少两个不同 ID，同一 ID 不得出现在多个组。没有确认重复时返回空数组。
"""
PACKED_FLAT_SYSTEM = _CORE.replace(_PARTITION_RULE, "") + """
输入为 {"tasks":[{"task_id":1,"questions":[...]}]}，每个子任务相互独立。
在该子任务的全部问题中寻找等价组。""" + _PACKED_RESULTS
PACKED_PARTITIONED_SYSTEM = _CORE.replace(_FLAT_RULE, "") + """
输入为 {"tasks":[{"task_id":1,"questions":[...],"partitions":[...]}]}，每个子任务相互独立。
每个子任务的分组内部已处理，只找该子任务内跨分组的重复。""" + _PACKED_RESULTS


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


class VectorSimilarity:
    """Enumerate qualifying pairs with bounded float64 matrix products when available."""

    TILE_SIZE = 256

    def __init__(self, vectors, *, use_numpy=True):
        self.vectors = vectors
        self.numpy = np if use_numpy else None

    def above(self, a, b):
        return math.fsum(x * y for x, y in zip(self.vectors[a], self.vectors[b])) >= THRESHOLD

    def pairs(self, left, right=None):
        symmetric = right is None
        right = left if symmetric else right
        if not left or not right or (symmetric and len(left) < 2):
            return
        if self.numpy is None:
            candidates = combinations(left, 2) if symmetric else product(left, right)
            yield from ((a, b) for a, b in candidates if self.above(a, b))
            return

        array = self.numpy
        x = array.asarray([self.vectors[i] for i in left], dtype=array.float64)
        y = x if symmetric else array.asarray([self.vectors[i] for i in right], dtype=array.float64)
        tile = self.TILE_SIZE
        # BLAS and fsum can round differently. Recheck values within a
        # conservative float64 error interval for these normalized inputs.
        margin = 8 * array.finfo(array.float64).eps * max(1, x.shape[1])
        for i in range(0, len(left), tile):
            for j in range(i if symmetric else 0, len(right), tile):
                scores = x[i:i + tile] @ y[j:j + tile].T
                hits = scores >= THRESHOLD - margin
                if symmetric and i == j:
                    hits = array.triu(hits, 1)
                for u, v in zip(*array.nonzero(hits)):
                    a, b = left[i + u], right[j + v]
                    if scores[u, v] > THRESHOLD + margin or self.above(a, b):
                        yield a, b


def balanced_chunks(ids, cap):
    """Keep order and split into the fewest blocks whose sizes differ by at most one."""
    if not ids:
        return []
    count = (len(ids) + cap - 1) // cap
    quotient, remainder = divmod(len(ids), count)
    ends, start = [], 0
    for index in range(count):
        stop = start + quotient + (index < remainder)
        ends.append(ids[start:stop])
        start = stop
    return ends


def connected_components(neighbors):
    unseen = set(neighbors)
    for first in neighbors:
        if first not in unseen:
            continue
        unseen.remove(first)
        stack, component = [first], {first}
        while stack:
            new = neighbors[stack.pop()] & unseen
            unseen.difference_update(new)
            component.update(new)
            stack.extend(new)
        yield component


def node_components(ids, pairs):
    neighbors = {entry: set() for entry in ids}
    for left, right in pairs(ids):
        neighbors[left].add(right)
        neighbors[right].add(left)
    return [sorted(component) for component in connected_components(neighbors)]


def cross_batches(parts, pairs, comparable):
    """Compare cross-partition pairs only, and cover every qualifying pair."""
    neighbors = {}
    for left, right in combinations(parts, 2):
        for a, b in pairs(left, right):
            if comparable(a, b):
                neighbors.setdefault(a, set()).add(b)
                neighbors.setdefault(b, set()).add(a)
    batches, oversized = [], 0
    for component in connected_components(dict(sorted(neighbors.items()))):
        local = [sorted(component.intersection(part)) for part in parts]
        local = [part for part in local if part]
        if len(component) <= REQUEST_LIMIT:
            batches.append(local)
            continue
        oversized += 1
        chunks = [balanced_chunks(part, PAIR_PART_LIMIT) for part in local]
        for left, right in combinations(chunks, 2):
            for a, b in product(left, right):
                right_ids = set(b)
                if any(neighbors[entry] & right_ids for entry in a):
                    batches.append([a, b])
    return batches, oversized


def packed_messages(snapshots):
    """Build one payload and a separate global-to-local ID map for each result."""
    cross = snapshots[0]['partitions'] is not None
    tasks, remaps, offset = [], {}, 0
    for task_id, snapshot in enumerate(snapshots, 1):
        if (snapshot['partitions'] is not None) != cross:
            raise RuntimeError('LNG v4 pack mixes comparison pools')
        payload = json.loads(snapshot['messages'][1]['content'])
        questions = payload['questions']
        tasks.append({'task_id': task_id, 'questions': [
            {**question, 'id': offset + question['id']} for question in questions
        ]})
        ids = {str(offset + question['id']): question['id'] for question in questions}
        parts = None
        if cross:
            tasks[-1]['partitions'] = [
                {**part, 'question_ids': [offset + i for i in part['question_ids']]}
                for part in payload['partitions']
            ]
            parts = {global_id: snapshot['partitions'][str(local)] for global_id, local in ids.items()}
        remaps[task_id] = (ids, parts)
        offset += len(questions)
    if offset > REQUEST_LIMIT:
        raise RuntimeError('LNG v4 request exceeds its 25-question limit')
    prompt = PACKED_PARTITIONED_SYSTEM if cross else PACKED_FLAT_SYSTEM
    return [{'role': 'system', 'content': prompt},
            {'role': 'user', 'content': json.dumps({'tasks': tasks}, ensure_ascii=False)}], remaps


def validate_packed_groups(message, remaps):
    """Validate the entire envelope before returning any subtask result."""
    value = json_content(message)
    if not isinstance(value, dict) or set(value) != {'results'} or not isinstance(value['results'], list):
        raise InvalidOutput('Expected only a results array')
    validated = {}
    for result in value['results']:
        if not isinstance(result, dict) or set(result) != {'task_id', 'equivalent_groups'}:
            raise InvalidOutput('Expected task_id and equivalent_groups for each result')
        task_id = result['task_id']
        if type(task_id) is not int or task_id not in remaps or task_id in validated:
            raise InvalidOutput('Each input task ID must appear exactly once')
        ids, parts = remaps[task_id]
        groups = validate_groups({'content': json.dumps({'equivalent_groups': result['equivalent_groups']})},
                                 ids, parts)
        validated[task_id] = [[ids[str(i)] for i in group] for group in groups]
    if validated.keys() != remaps.keys():
        raise InvalidOutput('Missing subtask result')
    return [validated[task_id] for task_id in remaps]
