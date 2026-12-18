"""Lossless views of SQLite vectors and an optional exact search matrix."""
from __future__ import annotations

from collections.abc import MutableMapping
import heapq
import math
import struct
import sys
import threading
from types import MappingProxyType

try:
    import numpy as np
except ImportError:
    np = None


def _view(packed: bytes) -> memoryview:
    if sys.byteorder != "little":
        from array import array
        native = array("f")
        native.frombytes(packed)
        native.byteswap()
        packed = native.tobytes()
    return memoryview(packed).cast("f")


class VectorIndex(MutableMapping):
    """The legacy mapping exposes tuples on demand. Search and LNG use views."""

    # Online admissions stay in a small second block until the next rebuild.
    # A frozen evaluation bank always uses one ID-sorted matrix.
    REBUILD_AT = 256

    def __init__(self):
        self._views = {}
        self.views = MappingProxyType(self._views)
        self._build_lock = threading.Lock()
        self._pending = []
        self._matrix = None

    def __len__(self):
        return len(self._views)

    def __iter__(self):
        return iter(self._views)

    def __getitem__(self, key):
        return tuple(self._views[key])

    def __setitem__(self, key, values):
        self.attach(key, struct.pack(f"<{len(values)}f", *values))

    def __delitem__(self, key):
        del self._views[key]
        self.clear_matrix()

    def clear_matrix(self):
        self._matrix = None
        self._pending.clear()

    def attach(self, key, packed: bytes):
        view = _view(packed)
        if self._matrix is not None:
            if key in self._views or len(self._pending) + 1 >= self.REBUILD_AT:
                self.clear_matrix()
            else:
                self._pending.append(key)
        self._views[key] = view

    @property
    def matrix_bytes(self):
        return 0 if self._matrix is None else self._matrix[1].nbytes

    def _block(self, keys):
        ids = sorted(keys)
        values = np.asarray([self._views[k] for k in ids], dtype=np.float64)
        values.flags.writeable = False
        return ids, values

    def prepare(self):
        """Optionally prewarm the same matrix that the first search would build."""
        if np is not None and self._views and self._matrix is None:
            with self._build_lock:
                if self._matrix is None:
                    self._matrix = self._block(self._views)

    def search(self, vector, limit, threshold):
        if not self._views or limit <= 0:
            return []
        if len(vector) != len(next(iter(self._views.values()))):
            raise ValueError("Query vector dimension differs from the cache")

        def rank(row):
            return -row[1], row[0]

        if np is None:
            scores = ((key, math.fsum(a * b for a, b in zip(vector, stored)))
                      for key, stored in self._views.items())
            if threshold is not None:
                scores = (row for row in scores if row[1] >= threshold)
            return heapq.nsmallest(limit, scores, key=rank)

        query = np.asarray(vector, dtype=np.float64)
        if query.ndim != 1:
            raise ValueError("Expected one query vector")
        self.prepare()

        def best(block):
            ids, matrix = block
            scores = matrix @ query
            order = np.argsort(-scores, kind="stable")
            count = len(ids) if threshold is None else int(np.count_nonzero(scores >= threshold))
            return [(ids[i], float(scores[i])) for i in order[:min(limit, count)]]

        rows = best(self._matrix)
        if self._pending:
            rows.extend(best(self._block(self._pending)))
            rows.sort(key=rank)
        return rows[:limit]
