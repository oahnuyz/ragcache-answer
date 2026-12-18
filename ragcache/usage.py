"""Durable usage receipts and a bounded, rebuildable recent-use window."""
from __future__ import annotations

from collections import Counter, deque
import hashlib
import json
import logging
import sqlite3

from .scoring import WINDOW_SIZE


_CHECKPOINT_INTERVAL = 1000


class _Window:
    """A view of the journal through seq. Purges never refill expired slots."""

    def __init__(self, size, seq=0, revision=0, ids=()):
        self.size = size
        self.seq = seq
        self.revision = revision
        self.fifo = deque(ids)
        self.recent = Counter(ids)

    def apply(self, seq, source, ids, revision):
        if seq != self.seq + 1:
            raise ValueError("Gap in usage journal")
        if source == "purge":
            deleted = set(ids)
            self.fifo = deque(i for i in self.fifo if i not in deleted)
            self.recent = Counter(self.fifo)
        elif source in ("admission", "helpful", "backfill_helpful"):
            for i in ids:
                if len(self.fifo) == self.size:
                    oldest = self.fifo.popleft()
                    self.recent[oldest] -= 1
                    if not self.recent[oldest]:
                        del self.recent[oldest]
                self.fifo.append(i)
                self.recent[i] += 1
        else:
            raise ValueError("Unknown usage journal event")
        self.seq = seq
        self.revision = revision


class UsageLedger:
    def __init__(self, db, *, window_size=WINDOW_SIZE, read_only=False):
        self.db = db
        self.window_size = window_size
        self._read_only = read_only
        self._legacy = read_only and bool(db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='usage_fifo'").fetchone())
        if self._legacy:
            return
        if not read_only:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS usage_counts (
                    id TEXT PRIMARY KEY, historical INTEGER NOT NULL CHECK(historical >= 1),
                    page_utility_sum REAL NOT NULL CHECK(page_utility_sum >= 0));
                CREATE TABLE IF NOT EXISTS usage_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE,
                    source TEXT NOT NULL, ids TEXT NOT NULL, provenance TEXT NOT NULL,
                    revision INTEGER NOT NULL, CHECK((event_id IS NULL) = (source='purge')));
                CREATE TABLE IF NOT EXISTS usage_checkpoint (
                    slot INTEGER PRIMARY KEY CHECK(slot=1), data BLOB NOT NULL, checksum TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS usage_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)
        self._window = self._load_checkpoint()
        self._saved = self._window.seq
        for seq, source, ids, rev in db.execute(
                "SELECT seq,source,ids,revision FROM usage_events WHERE seq>? ORDER BY seq", (self._saved,)):
            self._window.apply(seq, source, json.loads(ids), rev)
        self._check(self._window)

    def _head(self):
        return self.db.execute("SELECT seq,revision FROM usage_events ORDER BY seq DESC LIMIT 1").fetchone() or (0, 0)

    @property
    def revision(self):
        if self._legacy:
            return int(self.db.execute("SELECT value FROM usage_meta WHERE key='revision'").fetchone()[0])
        return self._head()[1]

    def _check(self, window):
        if self._head() != (window.seq, window.revision):
            raise RuntimeError("Usage journal changed in another connection; reopen the cache")

    def _load_checkpoint(self):
        row = self.db.execute("SELECT data,checksum FROM usage_checkpoint WHERE slot=1").fetchone()
        if row and isinstance(row[0], bytes) and hashlib.sha256(row[0]).hexdigest() == row[1]:
            size, seq, rev, ids = json.loads(row[0])
            if (size == self.window_size and len(ids) <= size and
                    self.db.execute("SELECT revision FROM usage_events WHERE seq=?", (seq,)).fetchone() == (rev,)):
                return _Window(size, seq, rev, ids)
        return _Window(self.window_size)

    def checkpoint(self):
        """Only the window is checkpointed. Lifetime counters are already durable."""
        if self._read_only:
            return
        window = self._window
        if window.seq == self._saved or self.db.in_transaction:
            return
        data = json.dumps([window.size, window.seq, window.revision, list(window.fifo)],
                          separators=(",", ":"), ensure_ascii=False).encode()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self._head() != (window.seq, window.revision):
                return  # A newer writer owns the checkpoint.
            self.db.execute("INSERT OR REPLACE INTO usage_checkpoint VALUES (1,?,?)",
                            (data, hashlib.sha256(data).hexdigest()))
        self._saved = window.seq

    def _publish(self, change):
        """Called only after the transaction containing the receipt has committed."""
        if change is None:
            return
        self._window.apply(*change)
        if self._window.seq - self._saved >= _CHECKPOINT_INTERVAL:
            try:
                self.checkpoint()
            except sqlite3.Error:
                # A failed accelerator must not turn a successful admission into an error.
                logging.getLogger(__name__).warning("Usage checkpoint deferred", exc_info=True)

    def _append(self, event_id, ids, source, provenance, *, window=None):
        """Write one receipt and its lifetime deltas inside the caller's transaction."""
        window = self._window if window is None else window
        self._check(window)
        ids = sorted(set(ids))
        if not isinstance(event_id, str) or not event_id or not ids or any(not isinstance(i, str) or not i for i in ids):
            raise ValueError("Usage events require a stable event ID and question IDs")
        if source not in ("admission", "helpful", "backfill_helpful"):
            raise ValueError("Unknown usage event source")
        page = provenance.get("hit_page")
        if source != "admission" and (type(page) is not int or page < 1):
            raise ValueError("Missing or invalid helpful hit page")
        encoded = json.dumps(ids)
        detail = json.dumps(provenance, sort_keys=True, ensure_ascii=False)
        previous = self.db.execute("SELECT source, ids, provenance FROM usage_events WHERE event_id=?", (event_id,)).fetchone()
        if previous:
            if previous != (source, encoded, detail):
                raise ValueError("Usage receipt reused with different contents")
            if source == "admission":
                raise ValueError("An admitted ID cannot be reused after deletion")
            return None
        if source == "admission":
            if len(ids) != 1 or not self.db.execute(
                    "INSERT OR IGNORE INTO usage_counts VALUES (?,1,0.0)", (ids[0],)).rowcount:
                raise ValueError("Admission must be the first event for exactly one entry")
        else:
            for i in ids:
                if not self.db.execute("UPDATE usage_counts SET historical=historical+1, "
                                       "page_utility_sum=page_utility_sum+? WHERE id=?", (1.0 / page, i)).rowcount:
                    raise ValueError("Helpful use precedes its admission event")
        rev = window.revision + 1
        seq = self.db.execute("INSERT INTO usage_events(event_id,source,ids,provenance,revision) VALUES (?,?,?,?,?)",
                              (event_id, source, encoded, detail, rev)).lastrowid
        return seq, source, ids, rev

    def record_helpful(self, request_id, ids, hit_page):
        ids = sorted(set(ids))
        if not ids:
            return False
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if any(not self.db.execute("SELECT 1 FROM entries WHERE id=?", (i,)).fetchone() for i in ids):
                raise ValueError("Helpful entry was deleted during the query")
            change = self._append("helpful:" + request_id, ids, "helpful", {"request_id": request_id, "hit_page": hit_page})
        self._publish(change)
        return change is not None

    def _purge(self, ids, *, window=None):
        window = self._window if window is None else window
        self._check(window)
        if not ids:
            return None
        rev = window.revision + int(any(i in window.recent for i in ids))
        seq = self.db.execute("INSERT INTO usage_events(source,ids,provenance,revision) VALUES ('purge',?,'{}',?)",
                              (json.dumps(sorted(ids)), rev)).lastrowid
        return seq, "purge", ids, rev

    def snapshot(self, active_ids, *, window_size: int | None = None):
        size = self.window_size if window_size is None else window_size
        active = set(active_ids)
        if self._legacy:
            # Inspection only. Older ledgers have no purge history to replay.
            fifo = [r[0] for r in self.db.execute("SELECT id FROM usage_fifo ORDER BY seq")]
            fields = {c[1] for c in self.db.execute("PRAGMA table_info(usage_counts)")}
            expr = "page_utility_sum" if "page_utility_sum" in fields else "NULL"
            rows = self.db.execute("SELECT id,historical,recent," + expr + " FROM usage_counts")
            revision = self.revision
        else:
            window = self._window
            fifo = list(window.fifo)
            rows = ((i, h, window.recent[i], u) for i, h, u in self.db.execute(
                "SELECT id,historical,page_utility_sum FROM usage_counts"))
            revision = window.revision
        counts = {i: {"historical": h, "recent": r, "page_utility_sum": u} for i, h, r, u in rows}
        if not self._legacy:
            self._check(window)
        if active - counts.keys():
            raise ValueError("Usage initialization required for legacy entries")
        observed = Counter(fifo)
        if len(fifo) > size or set(fifo) - active or any(
                r["recent"] != observed[i] or not 0 <= r["recent"] <= r["historical"]
                for i, r in counts.items()) or any(counts[i]["historical"] < 1 for i in active):
            raise ValueError("Usage ledger/FIFO consistency failure")
        return {"window_size": size, "n": len(fifo), "fifo": fifo,
                "counts": {i: counts[i] for i in sorted(active)}, "revision": revision}

    def initialize(self, events, *, provenance: dict):
        """Import audited chronological events. The window stays private until commit."""
        events = list(events)
        fingerprint = hashlib.sha256(json.dumps({"events": events, "provenance": provenance},
                                               sort_keys=True).encode()).hexdigest()
        window = _Window(self.window_size)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            imported = self.db.execute("SELECT value FROM usage_meta WHERE key='initialization'").fetchone()
            if imported:
                if imported[0] != fingerprint:
                    raise ValueError("Usage initialization already committed with different contents")
                return False
            if not provenance or self._head()[0] or self.db.execute("SELECT 1 FROM usage_counts LIMIT 1").fetchone():
                raise ValueError("Initialization requires provenance and an empty usage ledger")
            for event in events:
                source = event["source"]
                if source not in ("admission", "backfill_helpful"):
                    raise ValueError("Legacy import requires admission or audited backfill events")
                ids = event["ids"]
                if source == "backfill_helpful":
                    if (event.get("route") != "cache" or event.get("success") is not True
                            or not event.get("attribution_reference")
                            or not set(ids) <= set(event.get("read_ids", []))):
                        raise ValueError("Unverified helpful-use backfill")
                change = self._append(event["event_id"], ids, source, event.get("provenance", event), window=window)
                if change is not None:
                    window.apply(*change)
            active = {r[0] for r in self.db.execute("SELECT id FROM entries")}
            all_ids = {r[0] for r in self.db.execute("SELECT id FROM usage_counts")}
            if active - all_ids:
                raise ValueError("Usage initialization missing admissions")
            if all_ids - active:
                window.apply(*self._purge(all_ids - active, window=window))
            self.db.execute("INSERT INTO usage_meta VALUES ('initialization',?)", (fingerprint,))
            self.db.execute("INSERT INTO usage_meta VALUES ('initialization_provenance',?)", (json.dumps(provenance, sort_keys=True),))
        self._window = window
        return True
