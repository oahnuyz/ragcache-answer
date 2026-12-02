"""SQLite is the source of truth; vectors and the LNG are rebuildable views."""
from __future__ import annotations

from dataclasses import asdict
import heapq
import json
import math
from pathlib import Path
import sqlite3
import struct
from typing import Iterable

from .types import CacheEntry
from .usage import UsageLedger


class CacheStore:
    def __init__(self, path: str | Path, *, embedding_identity: dict, corpus_id: str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS entries (
                id TEXT PRIMARY KEY, record TEXT NOT NULL, vector BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS compaction_commits (
                run_id TEXT PRIMARY KEY, revision INTEGER NOT NULL
            );
        """)
        self._bind("schema_version", 1)
        self._bind("embedding_identity", embedding_identity)
        self._bind("corpus_id", corpus_id)
        self.usage = UsageLedger(self.db)
        self.entries: dict[str, CacheEntry] = {}
        self.vectors: dict[str, tuple[float, ...]] = {}
        for entry_id, record, packed in self.db.execute("SELECT id, record, vector FROM entries ORDER BY id"):
            data = json.loads(record)
            data["evidence"] = tuple(data["evidence"])
            self.entries[entry_id] = CacheEntry(**data)
            self.vectors[entry_id] = struct.unpack("<" + "f" * (len(packed) // 4), packed)

    def close(self) -> None:
        self.db.close()

    def _metadata(self, key: str):
        row = self.db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def _bind(self, key: str, value) -> None:
        existing = self._metadata(key)
        if existing is not None and existing != value:
            raise ValueError(f"Cache configuration changed: {key}; use a new cache database")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES (?,?)", (key, json.dumps(value, sort_keys=True)))

    def bind_embedding(self, vector: list[float], response_model: str) -> None:
        self._bind("embedding_output", {"dimensions": len(vector), "response_model": response_model})

    @property
    def corpus_id(self) -> str:
        return self._metadata("corpus_id")

    def bind_corpus_manifest(self, sha256: str) -> None:
        self._bind("corpus_manifest_sha256", sha256)

    @property
    def revision(self) -> int:
        return self._metadata("revision") or 0

    def _bump_revision(self) -> None:
        self.db.execute("INSERT OR REPLACE INTO metadata VALUES ('revision', ?)", (json.dumps(self.revision + 1),))

    def put(self, entry: CacheEntry, vector: list[float]) -> bool:
        """Return False when replaying a previously committed request ID."""
        existing = self.entries.get(entry.id)
        if existing is not None:
            if (existing.question, existing.evidence) != (entry.question, entry.evidence):
                raise ValueError("Cache ID was reused for a different question or evidence set")
            return False
        if self.vectors and len(vector) != len(next(iter(self.vectors.values()))):
            raise ValueError("Vector dimension differs from stored entries")
        packed = struct.pack("<" + "f" * len(vector), *vector)
        with self.db:
            self.db.execute("INSERT INTO entries VALUES (?,?,?)",
                            (entry.id, json.dumps(asdict(entry), ensure_ascii=False), packed))
            self.usage._append("admission:" + entry.id, [entry.id], "admission", {"entry_id": entry.id})
            self._bump_revision()
        self.entries[entry.id] = entry
        self.vectors[entry.id] = struct.unpack("<" + "f" * len(vector), packed)
        return True

    def compaction_revision(self, run_id: str) -> int | None:
        row = self.db.execute("SELECT revision FROM compaction_commits WHERE run_id=?", (run_id,)).fetchone()
        return row[0] if row else None

    def delete_many(self, entry_ids: Iterable[str], *, expected_revision: int | None = None,
                    compaction_id: str | None = None, expected_usage_revision: int | None = None) -> None:
        ids = sorted(set(entry_ids))
        with self.db:
            # Acquire the writer lock before checking the snapshot revision.
            self.db.execute("BEGIN IMMEDIATE")
            if expected_revision is not None and self.revision != expected_revision:
                raise RuntimeError("Cache changed during compaction; discard this compaction result")
            if expected_usage_revision is not None and self.usage.revision != expected_usage_revision:
                raise RuntimeError("Usage changed during compaction; discard this compaction result")
            self.db.executemany("DELETE FROM entries WHERE id=?", ((i,) for i in ids))
            self.usage._purge(ids)
            if ids:
                self._bump_revision()
            if compaction_id is not None:
                self.db.execute("INSERT INTO compaction_commits VALUES (?,?)", (compaction_id, self.revision))
        for entry_id in ids:
            self.entries.pop(entry_id)
            self.vectors.pop(entry_id)

    def search(self, vector: list[float], *, limit: int = 50,
               threshold: float | None = None) -> list[tuple[CacheEntry, float]]:
        """Exact cosine ranking of normalized vectors; stable ID tie-breaking."""
        if self.vectors and len(vector) != len(next(iter(self.vectors.values()))):
            raise ValueError("Query vector dimension differs from the cache")

        def scores():
            for entry_id, stored in self.vectors.items():
                score = max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(vector, stored))))
                if threshold is None or score >= threshold:
                    yield entry_id, score

        best = heapq.nsmallest(limit, scores(), key=lambda item: (-item[1], item[0]))
        return [(self.entries[entry_id], score) for entry_id, score in best]
