from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import random
import struct
import tempfile
import unittest
from unittest.mock import patch

from ragcache import CacheEntry
from ragcache.store import CacheStore
from ragcache.vectors import VectorIndex, np


class VectorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "vectors.sqlite3"
        self.store = self.open()

    def open(self, **options):
        store = CacheStore(self.path, embedding_identity={}, corpus_id="vectors", **options)
        self.addCleanup(store.close)
        return store

    def add(self, key, values):
        return self.store.put(CacheEntry(key, key, ("doc",), "answer"), values)

    def keys(self, **options):
        return [e.id for e, _ in self.store.search([1., 0.], **options)]

    def test_little_endian_readonly_views_and_lazy_tuple_compatibility(self):
        values = [0.1, -0.25, 1.e-8, -0.0]
        self.add("v", values)
        packed = struct.pack("<4f", *values)
        for s in [self.store, self.open(read_only=True)]:
            v = s.vector_views["v"]
            self.assertEqual((v.format, v.itemsize, v.readonly), ("f", 4, True))
            self.assertEqual(struct.pack("<4f", *v), packed)
            self.assertEqual(s.vectors["v"], struct.unpack("<4f", packed))
            self.assertEqual(s.db.execute("SELECT vector FROM entries").fetchone()[0], packed)
            with self.assertRaises(TypeError):
                v[0] = 0.2
            with self.assertRaises(TypeError):
                s.vector_views["v"] = [1.]

    def test_mutations_after_search_and_failed_delete(self):
        self.assertEqual(self.keys(), [])
        self.add("z", [1., 0.])
        self.assertEqual(self.keys(), ["z"])
        self.add("a", [1., 0.])
        self.assertEqual(self.keys(limit=1), ["a"])
        self.assertFalse(self.add("a", [0., 1.]))
        self.assertEqual(self.keys(threshold=1.), ["a", "z"])
        with self.assertRaises(RuntimeError):
            self.store.delete_many(["a"], expected_revision=0)
        self.assertEqual(self.keys(), ["a", "z"])
        self.store.delete_many(["a"])
        self.assertEqual(self.keys(), ["z"])
        self.store.delete_many(["z"])
        self.assertEqual(self.keys(), [])
        self.add("first_new", [1.])
        with self.assertRaises(ValueError):
            self.keys()

    def test_hidden_candidate_across_insert_and_rebuild(self):
        for n in range(120):
            self.add(f"q{119-n:03}", [1., 0.])
        before = self.keys(limit=121)
        self.assertEqual(before, sorted(before))
        self.assertEqual(len(before), 120)
        self.add("a", [1., 0.])
        self.assertEqual(self.keys(limit=121), ["a"] + before)
        for i in range(VectorIndex.REBUILD_AT):
            self.add(f"b{i:03}", [0., 1.])
        self.assertEqual(self.keys(limit=181, threshold=0.30), ["a"] + before)
        self.assertEqual(self.keys(limit=0), [])
        self.store.vectors["a"] = [0., 1.]
        self.assertEqual(self.keys(limit=121, threshold=0.30), before)

    def test_scalar_and_default_on_quantized_values(self):
        rng = random.Random(421)
        query = [rng.uniform(-1., 1.) for _ in range(31)]
        query = [x / math.hypot(*query) for x in query]
        for i in range(130):
            a = [rng.uniform(-1., 1.) for _ in query]
            self.add(str(i), [x / math.hypot(*a) for x in a])
        with patch("ragcache.vectors.np", None):
            expected = self.store.search(query, limit=121, threshold=0.05)
        actual = self.store.search(query, limit=121, threshold=0.05)
        self.assertEqual([e for e, _ in actual], [e for e, _ in expected])
        for (_, x), (_, y) in zip(actual, expected):
            self.assertAlmostEqual(x, y, places=14)

    def test_float64_product_and_stable_order(self):
        for key, v in [("z", [0.5, 0.5]), ("b", [0.5, -0.5]), ("a", [0.5, -0.5])]:
            self.add(key, v)
        self.assertEqual(self.store.vectors.matrix_bytes, 0)
        # Casting this dot product to float32 would create a false three-way tie.
        query = [1., 1.e-10]
        hits = self.store.search(query, threshold=.5)
        self.assertEqual([e.id for e, _ in hits], ["z"])
        self.assertAlmostEqual(hits[0][1], .50000000005, places=15)
        self.assertEqual(self.keys(), ["a", "b", "z"])
        self.assertEqual(self.store.vectors.matrix_bytes, 48 if np is not None else 0)
        self.store.close()
        self.assertEqual(self.store.vectors.matrix_bytes, 0)

    def test_readers_share_first_matrix_and_write_failure_does_not_publish(self):
        self.add("a", [1., 0.])
        self.add("b", [0., 1.])
        with patch.object(self.store.vectors, "_block", wraps=self.store.vectors._block) as build:
            with ThreadPoolExecutor(max_workers=6) as pool:
                rows = list(pool.map(lambda _: self.keys(threshold=.30), range(24)))
        self.assertEqual(rows, [["a"]] * 24)
        self.assertEqual(build.call_count, 1 if np is not None else 0)
        with patch.object(self.store.usage, "_append", side_effect=RuntimeError("interrupt")):
            with self.assertRaises(RuntimeError):
                self.add("missing", [1., 0.])
        self.assertEqual(self.keys(threshold=.30), ["a"])
        self.assertNotIn("missing", self.open(read_only=True).vectors)
