# RAGCache

English · [简体中文](README.zh-CN.md)

RAGCache reuses an answer when a cached question asks for the same information. It searches questions one page at a time, calls a retrieval-augmented generation (RAG) backend on a miss, and periodically compacts duplicate entries using their evidence sets. Compaction is an explicit maintenance operation.

## Offline walkthrough

Run from the checkout root with Python 3.9 or newer. The core works with the standard library. Use an environment with NumPy for the paper's exact retrieval path. Pick a fresh demo directory.

```sh
python3 -m ragcache demo --directory runs/demo
python3 -m unittest discover
```

The demo uses fixtures for both models and RAG. It exercises a cold miss, a cache hit and compaction from five entries to two. [Validation notes](VALIDATION.md).

## Model gateway protocol

Copy [the RISE configuration](configs/rise.example.json) locally as `configs/rise.json`. Set the gateway base URL, corpus ID, manifest, RISE repository and BM25 index. Paths are relative to the config file. Set `RAGCACHE_API_KEY` in the environment. Keep credentials out of files, URLs and Git. Use a private run directory because traces include question and answer text.

| Component | Default |
|---|---|
| Chat | `gpt-6-sol`, `xhigh`, `/v1/responses` |
| Embedding | `doubao-embedding-vision-251215`, 2048-D, L2, `/v1/embeddings` |
| Paging | `page_size=30`, `max_pages=4`, cosine ≥ 0.30 |
| LNG | P2, direct neighbors, cosine ≥ 0.30, 30 workers, `keep=1` |

The gateway must return a completed response with matching model, reasoning effort and token usage. For a compatible Chat Completions endpoint set the model, expected response model, effort and path explicitly. [Local config](configs/local.example.json) provides sample documents for preloading without a live fallback.

## Live RISE fallback

With `rise` configured, a new query calls RISE only when the cache has no eligible candidates or the model finishes the last page without selecting an answer. A cache hit returns the stored answer directly. Without `rise`, a miss raises `CacheMiss`. Invalid model responses follow the retry policy.

If you are upgrading, remove the old `baseline` section from your configuration. The CLI rejects it before opening the cache to prevent unexpected live requests.

Native RISE needs Linux, a compatible RISE-BM25 checkout with its runtime, `bwrap`, `rg`, a prepared index and a matching [JSONL manifest](examples/documents.jsonl). Use actual document IDs and paths under the prepared `corpus/`. RISE has 100 tool rounds and a forced final answer if exhausted. With an empty database, run the following sequence.

```sh
python3 -m ragcache --config configs/rise.json query "When did Project Atlas launch?" --request-id q1
python3 -m ragcache --config configs/rise.json query "What was the launch date of Project Atlas?" --request-id q2
python3 -m ragcache --config configs/rise.json stats
python3 -m ragcache --config configs/rise.json compact --mode one-hop --workers 30 --run-id merge1
python3 -m ragcache --config configs/rise.json stats
```

Replace Atlas with a topic covered by your index. To preload a verified answer using the example manifest, run

```sh
python3 -m ragcache --config configs/local.example.json put "When did Project Atlas launch?" \
  --answer "12 March 2025" --evidence atlas_launch --id atlas-launch
```

Give each new request a fresh ID. Reuse an ID only to resume the same operation with unchanged settings. Compaction deletes entries. Use a writable copy with exclusive access.

## Query and maintenance rules

1. Embed the question and rank by cosine. A hidden extra candidate detects truncation. Each request shows only the current page of questions with query-local ranks. The model calls `select_question` once. An empty ID advances or triggers RAG on the final page. Invalid output is retried.
2. Return the stored answer verbatim. A first-page hit refreshes the selected entry. A deeper hit also inserts the new wording with inherited evidence. A normal miss stores the RAG answer and its evidence.
3. LNG groups equivalent questions within each evidence node. Each local group sends the same temporary representative to every eligible one-hop comparison. Cosine pruning limits the candidate pairs. Once all comparisons finish, LNG joins the confirmed groups and selects one survivor from all original members of each final group. See [planning and recovery](docs/lng_compaction.md).

### Vector storage and retrieval

SQLite stores little-endian float32 vectors. Opening a store or inserting an entry gives it a read-only view of those bytes. The storage schema and vector precision stay unchanged. Use `store.vector_views[key]` for a view or `store.vectors[key]` for a tuple materialized on demand.

With NumPy, the first search builds an ID-sorted float64 matrix. A query uses the matrix–vector product, the inclusive threshold and a stable descending sort. The default 121st candidate only detects overflow. New admissions are searched in a second block and merged by score and ID. A deletion or 256 new admissions invalidate the matrix. Without NumPy, search uses `math.fsum`. Last-bit differences are possible across arithmetic backends.

For repeated read-only queries, keep the store open. Call `store.vectors.prepare()` before timing if the matrix should already be resident. At 2,048 dimensions the stored vector occupies 8 KiB and the optional matrix adds 16 KiB per row, excluding metadata. Measure both the loaded cache and the search-ready cache. LNG reads the float32 views directly without requiring the retrieval matrix.

### Cache writes and recovery (V2)

- **Insert.** SQLite commits the entry, vector, initial usage count and admission receipt together. LNG uses a document index to find candidate subsets and supersets, then checks exact containment.
- **Hit.** One transaction records the request ID, count increment and reciprocal hit page. After commit, an in-memory queue and frequency table track the last 200 entry uses. A repeated request with the same receipt counts once.
- **Recover.** The store checkpoints the window every 1,000 journal records and on clean close. Reopening replays the tail, including deletions. A missing or corrupt checkpoint triggers replay from the start. Deleting an entry clears its window slots without restoring older uses.

Use one writer per database and close the store when done. New databases use SQLite schema 3. Older caches are available for inspection with `read_only=True`. To resume writes, build a fresh database from the original ordered events and their hit pages. Keep the old file intact. Recovery checks the source fingerprint. Finish in-flight work on the original revision or start a new run with fresh IDs after upgrading.

### Which entry survives

Each admission starts the historical count H at one. Every later hit on page j adds one to H and 1/j to U. R counts occurrences in the last 200 usage events, including admissions. Normalize H−R and R within the group to obtain p and q. If only one distribution has mass, use it alone as F. Otherwise use the following rule, with n the current usage-window length.

```text
TV = sum(abs(p - q)) / 2
w  = n / (n + 160 - 80 * TV)
F  = (1 - w) * p + w * q
S  = F * (1 + 0.2 * U / ((H - 1) + 2))
```

Use this rule for both temporary representatives and final retention. Recompute the scores over the entire final group, so a member that never served as a representative can still win. Among scores within 1e−12 of the maximum, prefer a prior hit, larger mean reciprocal hit page, more recent events, then the lexicographically smallest stable ID.

## Metrics and evaluation

- `metrics.end_to_end_tokens` — accepted request tokens, including embeddings and any reported fallback usage. Unknown totals return `null`.
- `metrics.end_to_end_seconds` — elapsed runtime for a query or compaction, including retries. Concurrent durations are never added together.
- `stats.mean_pages` — mean pages read across the last 200 completed queries, including zero-page misses. This window is independent of usage events.

The [judge prompt](prompts/judge.txt) is separate from serving. Replace the three input placeholders literally. Separate gold answers with ` | `. The expected JSON contains an integer score from 0 to 4 and a reason.

### Comparing with the paper

- Keep the question order, model configuration, corpus, embeddings and cache snapshots fixed. Use `CacheConfig(page_size=30, max_pages=n)` for paging and `CacheConfig(page_size=k, max_pages=1)` for fixed Top-k. Compare `--mode node` and `--mode one-hop` on separate copies of the same initial cache.
- The paper's separate evaluation harness uses precomputed query vectors and read-only caches. It times ranking, selection and answer lookup, and uses recorded RISE costs for misses. Live CLI time also includes embedding requests and retries. Scoring is separate. An effective hit requires a cache answer scoring at least the minimum verified RISE score for that question, corpus and model.
- This repository provides the serving and maintenance code. Reconstructing figures also requires the experimental workloads, baseline adapters, frozen responses, scores and timing logs. Resolve any deferred answers in an evaluation copy before serving. The CLI rejects pending answers. The published 20-worker cost measurements used a separate benchmark harness. The public LNG scheduler uses 30 workers.

## Module guide

| [`ragcache/`](ragcache/) | Role |
|---|---|
| `__init__.py`, `types.py` | Public API, entries, documents, answers and query results. |
| `__main__.py`, `cli.py`, `configuration.py` | CLI entry, commands, config validation and component wiring. |
| `documents.py`, `store.py` | Read documents, bind corpus and embedding identity, and persist entries in SQLite. |
| `vectors.py` | Read-only float32 views, optional float64 matrix search and exact scalar search. |
| `service.py`, `agent.py` | Coordinate fallback and admission, validate page-local tool selections. |
| `models.py`, `responses.py`, `prompts.py` | Embedding and model requests, Responses streaming, prompt templates. |
| `adapters/__init__.py`, `adapters/rise.py` | Run the RISE tool loop on a miss and validate the supporting documents. |
| `usage.py`, `scoring.py` | Journal admissions, hits and purges, restore the recent window and rank representatives. |
| `lng.py`, `compaction_planning.py`, `compaction.py` | Evidence graph, vector pruning and packing, parallel judgments and transactional deletion. |
| `trace.py`, `demo.py` | Metrics, checkpoints and a self-contained offline walkthrough. |
