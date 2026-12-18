from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from ragcache.store import CacheStore
from ragcache.types import CacheEntry


class StoreWindowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "cache #1.sqlite3"

    def open(self, **kwargs):
        return closing(CacheStore(self.path, embedding_identity={}, corpus_id="fixture", **kwargs))

    def test_query_window_is_separate_persistent_and_idempotent_after_expiry(self):
        with self.open() as store:
            self.assertIsNone(store.fallback_stats()["recent_fallback_rate"])
            store.put(CacheEntry("a", "question", ("doc",)), [1])
            for index in range(205):
                self.assertTrue(store.record_query_completion(str(index), index < 105, 2))
            self.assertEqual(store.usage.snapshot(store.entries)["fifo"], ["a"])
        with self.open() as store:
            self.assertFalse(store.record_query_completion("0", True, 2))
            with self.assertRaisesRegex(ValueError, "different outcome"):
                store.record_query_completion("0", False, 2)
            self.assertEqual(store.fallback_stats(), {"k_window_queries": 200, "recent_query_count": 200,
                                                     "recent_fallback_rate": .5, "mean_pages": 2, "L": 1, "D": 1, "K": .5,
                                                     "legacy_pages_missing": False})
            store.db.execute("PRAGMA query_only=ON")
            self.assertFalse(store.record_query_completion("evaluation", True, 1))
            self.assertEqual(store.fallback_stats()["recent_fallback_rate"], .5)

    def test_explicit_and_unversioned_legacy_are_readable_and_never_written(self):
        root = self.path.parent
        for tagged in (True, False):
            with self.subTest(tagged=tagged):
                self.path = root / f"builder-{tagged}.sqlite"
                with self.open() as store:
                    store.put(CacheEntry("a", "question", ("doc",)), [1])
                    with store.db:
                        if tagged:
                            store.db.execute("UPDATE metadata SET value='400' WHERE key='usage_window_size'")
                        else:
                            store.db.execute("DELETE FROM metadata WHERE key='usage_window_size'")
                        store.db.execute("DROP TABLE query_completion_receipts")
                    store.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                original = self.path.read_bytes()
                self.path = root / f"sealed-{tagged}" / "cache #1.sqlite3"
                self.path.parent.mkdir()
                self.path.write_bytes(original)
                with self.assertRaisesRegex(ValueError, "W=400"):
                    with self.open():
                        self.fail("Opened legacy cache for writing")
                self.assertEqual(list(self.path.parent.iterdir()), [self.path])
                with self.open(read_only=True, immutable=True) as store:
                    self.assertTrue(store.query_only)
                    self.assertEqual(store.usage.snapshot(store.entries)["window_size"], 400)
                    self.assertEqual(store.fallback_stats()["recent_query_count"], 0)
                    self.assertFalse(store.record_query_completion("q", True, 1))
                    with self.assertRaises(sqlite3.OperationalError):
                        store.db.execute("DELETE FROM entries")
                self.assertEqual(self.path.read_bytes(), original)
                self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_read_only_live_wal_sees_committed_entries(self):
        with self.open() as writer:
            writer.put(CacheEntry("a", "question", ("doc",)), [1])
            with self.open(read_only=True) as reader:
                self.assertIn("a", reader.entries)
                self.assertTrue(reader.query_only)
            with self.assertRaisesRegex(ValueError, "sealed"):
                with self.open(read_only=True, immutable=True):
                    self.fail("Immutable mode would have omitted pending WAL records")

    def test_readonly_open_does_not_create_a_database(self):
        with self.assertRaises(FileNotFoundError):
            with self.open(read_only=True):
                pass
        self.assertFalse(self.path.exists())

    def test_schema_one_200_is_inspection_only(self):
        with self.open() as store:
            store.db.execute("UPDATE metadata SET value='1' WHERE key='schema_version'")
            store.db.commit()
        data = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "Legacy store"):
            with self.open():
                self.fail("opened schema 1 for writes")
        with self.open(read_only=True) as store:
            self.assertTrue(store.fallback_stats()["legacy_pages_missing"])
        self.assertEqual(data, self.path.read_bytes())

    def test_schema_two_with_disk_fifo_is_inspection_only(self):
        with self.open() as store:
            store.put(CacheEntry("a", "question", ("doc",)), [1])
            store.usage.record_helpful("hit", ["a"], 2)
            expected = store.usage.snapshot(store.entries)
        db = sqlite3.connect(self.path)
        db.executescript("""
            UPDATE metadata SET value='2' WHERE key='schema_version';
            DROP TABLE usage_checkpoint;
            DROP TABLE usage_events;
            ALTER TABLE usage_counts ADD COLUMN recent INTEGER NOT NULL DEFAULT 2;
            CREATE TABLE usage_fifo (seq INTEGER PRIMARY KEY, id TEXT NOT NULL);
            INSERT INTO usage_fifo VALUES (1,'a'),(2,'a');
            INSERT INTO usage_meta VALUES ('revision','2');
        """)
        db.close()
        original = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "Legacy store"):
            with self.open():
                self.fail("Opened old disk FIFO for writing")
        with self.open(read_only=True, immutable=True) as reader:
            self.assertFalse(reader.legacy_pages_missing)
            self.assertEqual(reader.usage.snapshot(reader.entries), expected)
        self.assertEqual(original, self.path.read_bytes())

    def test_nested_metadata_and_vectors_round_trip(self):
        from dataclasses import asdict
        import json
        from ragcache.types import Document
        entry = CacheEntry("a", "问题", ("doc",), metadata={"evidence": [Document("doc", "文档")]})
        with self.open() as store:
            store.put(entry, [0.25, -0.5])
            raw, = store.db.execute("SELECT record FROM entries").fetchone()
            self.assertEqual(raw, json.dumps(asdict(entry), ensure_ascii=False))
        with self.open(read_only=True) as reader:
            self.assertEqual(reader.entries["a"].metadata, asdict(entry)["metadata"])
            self.assertEqual(reader.vectors["a"], (0.25, -0.5))
