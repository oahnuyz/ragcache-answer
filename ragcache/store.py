"""SQLite is the source of truth; vectors and the LNG are rebuildable views."""
from __future__ import annotations

from dataclasses import fields, is_dataclass
import heapq
import json
import math
from pathlib import Path
import sqlite3
import struct
from typing import Iterable

from .scoring import WINDOW_SIZE
from .types import CacheEntry
from .usage import UsageLedger


K_WINDOW_QUERIES = 200
SCHEMA_VERSION = 3


def _record_fields(obj):
    # Serialize declared fields without a deep copy of the answer and metadata.
    if is_dataclass(obj) and not isinstance(obj, type):
        return {field.name: getattr(obj, field.name) for field in fields(obj)}
    raise TypeError(f"Cannot serialize {type(obj).__name__}")


def _read_connection(path: Path, *, immutable: bool):
    """Use SQLite locking for live reads and sidecar-free reads for sealed snapshots."""
    if not path.is_file():
        raise FileNotFoundError(path)
    wal = Path(str(path) + "-wal")
    journal = Path(str(path) + "-journal")
    if immutable:
        if any(sidecar.exists() and sidecar.stat().st_size for sidecar in (wal, journal)):
            raise ValueError("Immutable cache must be a sealed, checkpointed database without pending journals")
    uri = path.resolve().as_uri() + "?mode=ro" + ("&immutable=1" if immutable else "")
    db = sqlite3.connect(uri, uri=True)
    db.execute("PRAGMA query_only=ON")
    return db


def _stored_window(db) -> int | None:
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not tables:
        return None
    if "metadata" not in tables:
        raise ValueError("Missing cache metadata")
    row = db.execute("SELECT value FROM metadata WHERE key='usage_window_size'").fetchone()
    if row is None:
        # The release before window size was bound to metadata always used 400.
        return 400
    size = json.loads(row[0])
    if type(size) is not int or size < 1:
        raise ValueError("Invalid usage_window_size in cache metadata")
    if "usage_fifo" in tables and db.execute(
            "SELECT 1 FROM usage_fifo LIMIT 1 OFFSET ?", (size,)).fetchone():
        raise ValueError("Usage FIFO exceeds its bound usage_window_size; inspect or rebuild a separate cache")
    return size


class CacheStore:
    def __init__(self, path: str | Path, *, embedding_identity: dict, corpus_id: str,
                 read_only: bool = False, immutable: bool = False):
        if immutable and not read_only:
            raise ValueError("immutable=True requires read_only=True")
        if read_only and str(path) == ":memory:":
            raise ValueError("A read-only cache requires an existing database file")
        self.read_only = read_only
        self._closed = False
        file = Path(path)
        if read_only:
            sealed = not file.stat().st_mode & 0o222 and not Path(str(file) + "-wal").exists()
            self.db = _read_connection(file, immutable=immutable or sealed)
        else:
            if str(path) != ":memory:":
                if file.exists() and file.stat().st_size:
                    # Even opening an old WAL database to inspect its metadata
                    # can create sidecars. Probe before opening a writable handle.
                    wal = Path(str(file) + "-wal")
                    probe = _read_connection(file, immutable=not wal.exists())
                    try:
                        self._require_current_window(_stored_window(probe))
                        if probe.execute("SELECT 1 FROM sqlite_master WHERE name='metadata'").fetchone():
                            stored = probe.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()
                            if stored != (str(SCHEMA_VERSION),):
                                raise ValueError("Legacy store is inspection-only; rebuild a separate cache")
                    finally:
                        probe.close()
                file.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(str(path))
        try:
            self._open(embedding_identity, corpus_id)
        except BaseException:
            self.db.close()
            raise

    @staticmethod
    def _require_current_window(size):
        if size is not None and size != WINDOW_SIZE:
            raise ValueError(f"Cache usage window is W={size}; open read_only for inspection "
                             f"or rebuild a separate W={WINDOW_SIZE} cache from audited events")

    def _open(self, embedding_identity, corpus_id):
        window = _stored_window(self.db)
        if not self.read_only:
            self._require_current_window(window)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.executescript("""
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS entries (
                id TEXT PRIMARY KEY, record TEXT NOT NULL, vector BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS compaction_commits (
                run_id TEXT PRIMARY KEY, revision INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS query_completion_receipts (
                seq INTEGER PRIMARY KEY, request_id TEXT UNIQUE NOT NULL, pages_viewed INTEGER NOT NULL,
                exhausted_page_cap INTEGER NOT NULL CHECK (exhausted_page_cap IN (0, 1))
            );
            """)
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('usage_window_size', ?)",
                                (json.dumps(WINDOW_SIZE),))
                self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('schema_version', ?)",
                                (json.dumps(SCHEMA_VERSION),))
        schema = self._metadata("schema_version")
        self.legacy_pages_missing = self.read_only and schema in (None, 1)
        if schema != SCHEMA_VERSION and not (self.read_only and schema in (None, 1, 2)):
            raise ValueError("Unsupported cache schema")
        if not self.legacy_pages_missing:
            self._bind("scoring_version", "page-utility-v1")
        self._bind("embedding_identity", embedding_identity)
        self._bind("corpus_id", corpus_id)
        self.usage = UsageLedger(self.db, window_size=window or WINDOW_SIZE, read_only=self.read_only)
        self.entries: dict[str, CacheEntry] = {}
        self.vectors: dict[str, tuple[float, ...]] = {}
        for entry_id, record, packed in self.db.execute("SELECT id, record, vector FROM entries ORDER BY id"):
            data = json.loads(record)
            data["evidence"] = tuple(data["evidence"])
            self.entries[entry_id] = CacheEntry(**data)
            self.vectors[entry_id] = struct.unpack("<" + "f" * (len(packed) // 4), packed)

    def close(self) -> None:
        if self._closed:
            return
        try:
            if not self.query_only:
                self.usage.checkpoint()
        finally:
            self.db.close()
            self._closed = True

    def _metadata(self, key: str):
        row = self.db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def _bind(self, key: str, value) -> None:
        existing = self._metadata(key)
        if existing is not None:
            if existing != value:
                raise ValueError(f"Cache configuration changed: {key}; use a new cache database")
            return
        if self.query_only:
            if key == "embedding_output" and not self.entries:
                return
            raise ValueError(f"Read-only cache is missing metadata binding: {key}")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES (?,?)", (key, json.dumps(value, sort_keys=True)))

    def bind_embedding(self, vector: list[float], response_model: str) -> None:
        self._bind("embedding_output", {"dimensions": len(vector), "response_model": response_model})

    @property
    def query_only(self) -> bool:
        return self.read_only or bool(self.db.execute("PRAGMA query_only").fetchone()[0])

    def record_query_completion(self, request_id: str, exhausted_page_cap: bool, pages_viewed: int) -> bool:
        """Record a successful query once in completion order, independently of usage events."""
        if not isinstance(request_id, str) or not request_id or type(exhausted_page_cap) is not bool:
            raise ValueError("A query completion needs a nonempty request ID and a boolean flag")
        if type(pages_viewed) is not int or pages_viewed < 0 or (exhausted_page_cap and not pages_viewed):
            raise ValueError("Invalid page count")
        if self.query_only:
            return False
        with self.db:
            inserted = self.db.execute(
                "INSERT INTO query_completion_receipts(request_id, exhausted_page_cap, pages_viewed) VALUES (?, ?, ?) "
                "ON CONFLICT(request_id) DO NOTHING", (request_id, exhausted_page_cap, pages_viewed))
            if inserted.rowcount:
                return True
            previous = self.db.execute(
                "SELECT exhausted_page_cap,pages_viewed FROM query_completion_receipts WHERE request_id=?",
                (request_id,)).fetchone()
            if previous != (exhausted_page_cap, pages_viewed):
                raise ValueError("Query completion receipt reused with a different outcome")
            return False

    def fallback_stats(self) -> dict:
        """Read the most recent completed queries; keep old receipts for replay idempotence."""
        count, rate, extra, deep, pages = 0, None, None, None, None
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                           "AND name='query_completion_receipts'").fetchone():
            page = "NULL" if self.legacy_pages_missing else "pages_viewed"
            count, rate, extra, deep, pages = self.db.execute(
                "SELECT COUNT(*), AVG(exhausted_page_cap), AVG(max(p-1,0)), AVG(p>=2), AVG(p) FROM "
                f"(SELECT exhausted_page_cap, {page} AS p FROM query_completion_receipts ORDER BY seq DESC LIMIT ?)",
                (K_WINDOW_QUERIES,)).fetchone()
        return {"k_window_queries": K_WINDOW_QUERIES, "recent_query_count": count, "recent_fallback_rate": rate,
                "mean_pages": pages, "L": extra, "D": deep, "K": rate, "legacy_pages_missing": self.legacy_pages_missing}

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
        record = json.dumps(entry, default=_record_fields, ensure_ascii=False)
        with self.db:
            self.db.execute("INSERT INTO entries VALUES (?,?,?)", (entry.id, record, packed))
            change = self.usage._append("admission:" + entry.id, [entry.id], "admission", {"entry_id": entry.id})
            self._bump_revision()
        self.entries[entry.id] = entry
        self.vectors[entry.id] = struct.unpack("<" + "f" * len(vector), packed)
        self.usage._publish(change)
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
            change = self.usage._purge(ids)
            if ids:
                self._bump_revision()
            if compaction_id is not None:
                self.db.execute("INSERT INTO compaction_commits VALUES (?,?)", (compaction_id, self.revision))
        self.usage._publish(change)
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
