"""Transactional usage events, a bounded ID FIFO, and explicit legacy import.

Opening a legacy database never invents historical usage or admission order.
Its caller must supply an audited, chronological import before compaction.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

from .scoring import WINDOW_SIZE


class UsageLedger:
    def __init__(self, db, *, window_size=WINDOW_SIZE, read_only=False):
        self.db = db
        self.window_size = window_size
        if read_only:
            return
        db.executescript("""
            CREATE TABLE IF NOT EXISTS usage_counts (
                id TEXT PRIMARY KEY, historical INTEGER NOT NULL CHECK(historical >= 0),
                recent INTEGER NOT NULL CHECK(recent >= 0 AND recent <= historical),
                page_utility_sum REAL NOT NULL DEFAULT 0 CHECK(page_utility_sum >= 0));
            CREATE TABLE IF NOT EXISTS usage_events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE NOT NULL,
                source TEXT NOT NULL, ids TEXT NOT NULL, provenance TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS usage_fifo (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS usage_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT OR IGNORE INTO usage_meta VALUES ('revision', '0');
        """)

    @property
    def revision(self):
        return int(self.db.execute("SELECT value FROM usage_meta WHERE key='revision'").fetchone()[0])

    def _bump(self):
        self.db.execute("UPDATE usage_meta SET value=? WHERE key='revision'", (str(self.revision + 1),))

    def _append(self, event_id, ids, source, provenance):
        """Caller owns the SQLite transaction. IDs are unique within an event."""
        ids = sorted(set(ids))
        if not isinstance(event_id, str) or not event_id or not ids or any(not isinstance(i, str) or not i for i in ids):
            raise ValueError("Usage events require a stable event ID and question IDs")
        if source not in ("admission", "helpful", "backfill_helpful"):
            raise ValueError("Unknown usage event source")
        page = provenance.get("hit_page")
        if source != "admission" and (type(page) is not int or page < 1):
            raise ValueError("Missing or invalid helpful hit page")
        utility = 0.0 if source == "admission" else 1.0 / page
        encoded = json.dumps(ids)
        detail = json.dumps(provenance, sort_keys=True, ensure_ascii=False)
        previous = self.db.execute("SELECT source, ids, provenance FROM usage_events WHERE event_id=?", (event_id,)).fetchone()
        if previous:
            if previous != (source, encoded, detail):
                raise ValueError("Usage receipt reused with different contents")
            return False
        if source == "admission" and (len(ids) != 1 or self.db.execute(
                "SELECT 1 FROM usage_counts WHERE id=?", (ids[0],)).fetchone()):
            raise ValueError("Admission must be the first event for exactly one entry")
        if source != "admission" and any(not self.db.execute(
                "SELECT 1 FROM usage_counts WHERE id=?", (i,)).fetchone() for i in ids):
            raise ValueError("Helpful use precedes its admission event")
        self.db.execute("INSERT INTO usage_events(event_id,source,ids,provenance) VALUES (?,?,?,?)",
                        (event_id, source, encoded, detail))
        for i in ids:
            self.db.execute("INSERT OR IGNORE INTO usage_counts(id,historical,recent) VALUES (?,0,0)", (i,))
            self.db.execute("UPDATE usage_counts SET historical=historical+1,recent=recent+1, "
                            "page_utility_sum=page_utility_sum+? WHERE id=?", (utility, i))
            self.db.execute("INSERT INTO usage_fifo(id) VALUES (?)", (i,))
        excess = max(0, self.db.execute("SELECT COUNT(*) FROM usage_fifo").fetchone()[0] - self.window_size)
        for seq, i in self.db.execute("SELECT seq,id FROM usage_fifo ORDER BY seq LIMIT ?", (excess,)).fetchall():
            self.db.execute("DELETE FROM usage_fifo WHERE seq=?", (seq,))
            self.db.execute("UPDATE usage_counts SET recent=recent-1 WHERE id=?", (i,))
        self._bump()
        return True

    def record_helpful(self, request_id, ids, hit_page):
        ids = sorted(set(ids))
        if not ids:
            return False
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if any(not self.db.execute("SELECT 1 FROM entries WHERE id=?", (i,)).fetchone() for i in ids):
                raise ValueError("Helpful entry was deleted during the query")
            return self._append("helpful:" + request_id, ids, "helpful", {"request_id": request_id, "hit_page": hit_page})

    def _purge(self, ids):
        """Delete FIFO records, not lifetime counts; do not refill old records."""
        changed = False
        for i in sorted(set(ids)):
            count = self.db.execute("SELECT COUNT(*) FROM usage_fifo WHERE id=?", (i,)).fetchone()[0]
            if count:
                self.db.execute("DELETE FROM usage_fifo WHERE id=?", (i,))
                self.db.execute("UPDATE usage_counts SET recent=recent-? WHERE id=?", (count, i))
                changed = True
        if changed:
            self._bump()

    def snapshot(self, active_ids, *, window_size: int | None = None):
        window_size = self.window_size if window_size is None else window_size
        active = set(active_ids)
        fifo = [r[0] for r in self.db.execute("SELECT id FROM usage_fifo ORDER BY seq")]
        fields = {c[1] for c in self.db.execute("PRAGMA table_info(usage_counts)")}
        expr = "page_utility_sum" if "page_utility_sum" in fields else "NULL"
        rows = {i: {"historical": h, "recent": r, "page_utility_sum": u}
                for i, h, r, u in self.db.execute("SELECT id,historical,recent," + expr + " FROM usage_counts")}
        if active - rows.keys():
            raise ValueError("Usage initialization required for legacy entries")
        observed = Counter(fifo)
        if len(fifo) > window_size or set(fifo) - active or any(
                r["recent"] != observed[i] or not 0 <= r["recent"] <= r["historical"]
                for i, r in rows.items()) or any(rows[i]["historical"] < 1 for i in active):
            raise ValueError("Usage ledger/FIFO consistency failure")
        return {"window_size": window_size, "n": len(fifo), "fifo": fifo,
                "counts": {i: rows[i] for i in sorted(active)}, "revision": self.revision}

    def initialize(self, events, *, provenance: dict):
        """Import audited events in caller-supplied chronological order, atomically.

        Backfill events require successful cache routing, actual read IDs and an
        attribution reference. This validates provenance structure, not semantics.
        No model call or experiment-specific parsing is hidden in this API.
        """
        events = list(events)
        fingerprint = hashlib.sha256(json.dumps({"events": events, "provenance": provenance},
                                               sort_keys=True).encode()).hexdigest()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            imported = self.db.execute("SELECT value FROM usage_meta WHERE key='initialization'").fetchone()
            if imported:
                if imported[0] != fingerprint:
                    raise ValueError("Usage initialization already committed with different contents")
                return False
            if not provenance or self.db.execute("SELECT COUNT(*) FROM usage_events").fetchone()[0]:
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
                self._append(event["event_id"], ids, source, event.get("provenance", event))
            active = {r[0] for r in self.db.execute("SELECT id FROM entries")}
            all_ids = {r[0] for r in self.db.execute("SELECT id FROM usage_counts")}
            self._purge(all_ids - active)
            self.snapshot(active)
            self.db.execute("INSERT INTO usage_meta VALUES ('initialization',?)", (fingerprint,))
            self.db.execute("INSERT INTO usage_meta VALUES ('initialization_provenance',?)", (json.dumps(provenance, sort_keys=True),))
        return True
