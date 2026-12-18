# Validation

Run the offline suite from the checkout root.

```sh
python3 -m unittest discover
python3 -m ragcache demo --directory /tmp/ragcache_demo_check
```

Use a fresh demo directory and remove it after checking the output. The demo reports a RAG-backed cold query, a Cache hit with a verbatim answer and LNG v4 compaction from five entries to two. Its two duplicate groups exercise the packed response envelope.

Run the suite again in a Python environment with NumPy to exercise the vectorized path. The same scalar threshold tests run on a standard-library installation. Coverage includes configurable paging, one-way question selection and page utility, empty and malformed responses, usage and query resume, the Hasse graph, independent retrieval and compaction thresholds, legacy unfiltered retrieval, scalar and vectorized pruning, pack validation, WAL recovery, and the RISE and reference adapters.

These checks use deterministic offline fixtures. To use a real model, supply your own gateway settings and, for RISE, a matching document manifest and index. See the [gateway protocol](README.md#model-gateway-protocol) and [adapter setup](README.md#rise-and-frozen-baselines).

The offline fixtures cover query-local short IDs across pages, hidden overflow candidates, read-only evaluation, legacy store protection, and the separate 200-use-event and 200-completed-query windows.

The V2 storage tests also interrupt a child process between commit and publication of the in-memory window. They check replay across a purge, checkpoint checksum failure, deduplication of retried hits, transaction rollback, stale writers, and read-only access to previous database layouts.
