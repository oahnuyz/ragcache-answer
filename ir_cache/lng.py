"""A Hasse diagram of evidence sets, with questions attached to its nodes.

Edges go from a set to its minimal proper supersets. One-hop neighborhoods
include both parents and children. No model calls happen during maintenance.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
from typing import Iterable


@dataclass
class EvidenceNode:
    id: str
    evidence: frozenset[str]
    questions: set[str] = field(default_factory=set)
    parents: set[str] = field(default_factory=set)
    children: set[str] = field(default_factory=set)


class LNG:
    def __init__(self):
        self.nodes: dict[str, EvidenceNode] = {}
        self.by_evidence: dict[frozenset[str], str] = {}
        self.question_node: dict[str, str] = {}
        self.by_document: dict[str, set[str]] = defaultdict(set)
        self.by_size: dict[int, set[str]] = defaultdict(set)

    def add(self, question_id: str, evidence: Iterable[str]) -> str:
        evidence = frozenset(evidence)
        if not evidence:
            raise ValueError("An LNG node needs evidence")
        if question_id in self.question_node:
            raise ValueError("Question is already in LNG")
        existing = self.by_evidence.get(evidence)
        if existing is not None:
            self.nodes[existing].questions.add(question_id)
            self.question_node[question_id] = existing
            return existing

        encoded = json.dumps(sorted(evidence), ensure_ascii=False).encode("utf-8")
        node_id = hashlib.sha256(encoded).hexdigest()
        # A nonempty subset shares a document; supersets must contain every one.
        postings = [self.by_document.get(doc, set()) for doc in evidence]
        smaller = set().union(*(v for k, v in self.by_size.items() if k < len(evidence)))
        larger = set().union(*(v for k, v in self.by_size.items() if k > len(evidence)))
        subsets = set().union(*postings) & smaller
        supersets = set.intersection(*(set(p) for p in postings)) & larger
        subsets = {i for i in subsets if self.nodes[i].evidence < evidence}
        supersets = {i for i in supersets if evidence < self.nodes[i].evidence}
        parents = self._extremal(subsets, maximal=True)
        children = self._extremal(supersets, maximal=False)

        self.nodes[node_id] = EvidenceNode(node_id, evidence, {question_id}, parents, children)
        self.by_evidence[evidence] = node_id
        self.question_node[question_id] = node_id
        self.by_size[len(evidence)].add(node_id)
        for doc in evidence:
            self.by_document[doc].add(node_id)
        for parent in parents:
            for child in children:
                self.nodes[parent].children.discard(child)
                self.nodes[child].parents.discard(parent)
            self.nodes[parent].children.add(node_id)
        for child in children:
            self.nodes[child].parents.add(node_id)
        return node_id

    def _extremal(self, candidates: set[str], *, maximal: bool) -> set[str]:
        kept: list[str] = []
        for node_id in sorted(candidates, key=lambda i: (len(self.nodes[i].evidence), i), reverse=maximal):
            evidence = self.nodes[node_id].evidence
            covered = any((evidence < self.nodes[i].evidence if maximal else self.nodes[i].evidence < evidence)
                          for i in kept)
            if not covered:
                kept.append(node_id)
        return set(kept)

    def remove(self, question_id: str) -> None:
        node_id = self.question_node.pop(question_id)
        node = self.nodes[node_id]
        node.questions.remove(question_id)
        if node.questions:
            return
        # Delete first; reachability must include paths outside this neighborhood.
        for parent in node.parents:
            self.nodes[parent].children.remove(node_id)
        for child in node.children:
            self.nodes[child].parents.remove(node_id)
        del self.nodes[node_id]
        del self.by_evidence[node.evidence]
        self.by_size[len(node.evidence)].remove(node_id)
        if not self.by_size[len(node.evidence)]:
            del self.by_size[len(node.evidence)]
        for doc in node.evidence:
            self.by_document[doc].remove(node_id)
            if not self.by_document[doc]:
                del self.by_document[doc]
        for parent in sorted(node.parents):
            for child in sorted(node.children):
                if not self.reaches(parent, child):
                    self.nodes[parent].children.add(child)
                    self.nodes[child].parents.add(parent)

    def reaches(self, source: str, target: str) -> bool:
        pending = [source]
        visited = set()
        while pending:
            current = pending.pop()
            if current == target:
                return True
            if current not in visited:
                visited.add(current)
                pending.extend(self.nodes[current].children)
        return False

    def candidates(self, center: str, expand: bool) -> set[str]:
        node = self.nodes[center]
        nodes = {center} | (node.parents | node.children if expand else set())
        return set().union(*(self.nodes[i].questions for i in nodes))

    def snapshot(self, expand: bool) -> dict[str, set[str]]:
        return {center: self.candidates(center, expand) for center in sorted(self.nodes)}


def parallel_groups(candidates: dict[str, set[str]]) -> list[list[str]]:
    """Greedy coloring via question membership; preserve no original serial order."""
    groups: list[list[str]] = []
    question_groups: dict[str, set[int]] = defaultdict(set)
    for center in sorted(candidates):
        forbidden = set().union(*(question_groups[q] for q in candidates[center]))
        group = next((i for i in range(len(groups)) if i not in forbidden), len(groups))
        if group == len(groups):
            groups.append([])
        groups[group].append(center)
        for question in candidates[center]:
            question_groups[question].add(group)
    return groups
