import itertools
import random
import unittest

from ir_cache.lng import LNG, parallel_groups


class LNGTests(unittest.TestCase):
    def assert_hasse(self, graph):
        nodes = graph.nodes
        for node_id, node in nodes.items():
            expected = {other_id for other_id, other in nodes.items()
                        if node.evidence < other.evidence and not any(
                            node.evidence < between.evidence < other.evidence for between in nodes.values())}
            self.assertEqual(node.children, expected)
            for child in node.children:
                self.assertIn(node_id, nodes[child].parents)
        self.assertEqual(set(graph.question_node), set().union(*(n.questions for n in nodes.values())))

    def test_incremental_insert_delete_matches_subset_oracle(self):
        evidence_sets = [tuple(s) for n in range(1, 5) for s in itertools.combinations("abcd", n)]
        for seed in range(12):
            rng = random.Random(seed)
            rng.shuffle(evidence_sets)
            graph = LNG()
            for i, evidence in enumerate(evidence_sets):
                graph.add(str(i), evidence)
                self.assert_hasse(graph)
            ids = list(graph.question_node)
            rng.shuffle(ids)
            for question in ids:
                graph.remove(question)
                self.assert_hasse(graph)
            self.assertFalse(graph.by_document)
            self.assertFalse(graph.by_size)

    def test_same_evidence_uses_one_node(self):
        graph = LNG()
        a = graph.add("q1", ["a", "b", "a"])
        b = graph.add("q2", ["b", "a"])
        self.assertEqual(a, b)
        graph.remove("q1")
        self.assertEqual(graph.nodes[a].questions, {"q2"})

    def test_diamond_deletion_does_not_add_transitive_edge(self):
        graph = LNG()
        a = graph.add("a", ["a"])
        graph.add("b", ["a", "b"])
        c = graph.add("c", ["a", "c"])
        d = graph.add("d", ["a", "b", "c"])
        graph.remove("b")
        self.assertEqual(graph.nodes[a].children, {c})
        self.assertNotIn(d, graph.nodes[a].children)
        self.assert_hasse(graph)

    def test_one_hop_includes_both_directions(self):
        graph = LNG()
        graph.add("a", ["a"])
        b = graph.add("b", ["a", "b"])
        graph.add("c", ["a", "b", "c"])
        self.assertEqual(graph.candidates(b, True), {"a", "b", "c"})
        self.assertEqual(graph.candidates(b, False), {"b"})

    def test_groups_have_disjoint_candidate_ids(self):
        candidates = {"a": {"1", "2"}, "b": {"2", "3"}, "c": {"4"}, "d": {"3", "4"}}
        groups = parallel_groups(candidates)
        self.assertEqual(sorted(itertools.chain.from_iterable(groups)), sorted(candidates))
        for group in groups:
            for a, b in itertools.combinations(group, 2):
                self.assertFalse(candidates[a] & candidates[b])
        self.assertEqual(groups[0], ["a", "c"])
