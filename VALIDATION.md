# Validation

Run the offline suite from the checkout root.

```sh
python3 -m unittest discover
python3 -m ragcache demo --directory /tmp/ragcache_demo_check
```

Use a fresh demo directory and remove it after checking the output. The demo reports a RAG-backed cold query, a Cache hit with a verbatim answer and LNG v4 compaction from five entries to two. Its two duplicate groups exercise the packed response envelope.

Run the suite again in a Python environment with NumPy to exercise the vectorized path. The same scalar threshold tests run on a standard-library installation. Coverage includes configurable paging, one-way question selection and page utility, empty and malformed responses, usage and query resume, the Hasse graph, independent retrieval and compaction thresholds, legacy unfiltered retrieval, scalar and vectorized pruning, pack validation, WAL recovery and the RISE adapter.

The configuration tests check that a miss calls the configured RISE backend, a later hit bypasses it and a local-only miss raises `CacheMiss`. They also check that obsolete settings fail before the store opens. These checks use offline fixtures. To use a real model, supply your own gateway settings and, for RISE, a matching document manifest and index. See the [gateway protocol](README.md#model-gateway-protocol) and [adapter setup](README.md#live-rise-fallback).

The offline fixtures cover query-local short IDs across pages, hidden overflow candidates, read-only evaluation, legacy store protection, and the separate 200-use-event and 200-completed-query windows.

Compaction tests force two incident edges to run sequentially and check that both see the same temporary representative. They also verify that a different original member can win after final group scoring and that recovery after joining edges reuses all accepted decisions.

The V2 storage tests also interrupt a child process between commit and publication of the in-memory window. They check replay across a purge, checkpoint checksum failure, deduplication of retried hits, transaction rollback, stale writers, and read-only access to previous database layouts.

The vector tests check byte-for-byte float32 storage, immutable views, tuple compatibility, float64 scoring, stable ID order and the hidden candidate beyond the page cap. They exercise successful and failed deletion, incremental admission, matrix rebuild and scalar fallback. For a production comparison, use identical sealed databases and queries, and compare the ordered IDs, overflow flags and request payloads. Measure loaded and search-ready memory in fresh processes. Keep the cost of warming the retrieval matrix separate from per-query latency.
