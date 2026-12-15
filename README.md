# RAGCache

RAGCache (`ragcache-answer`) reuses stored answers verbatim for semantically equivalent questions in retrieval-augmented generation (RAG). It limits how much the model reads when related queries compete for a small candidate budget. When reuse is unavailable, the query goes to a RAG backend.

- **Online answer reuse.** The model selects a matching question from a fixed vector ranking. The service resolves its answer locally. Reusing an answer can avoid the retrieval and reasoning cost of a full RAG call.
- **Offline LNG v4 deduplication.** An evidence-set graph, vector pruning and two separate request pools reduce redundant cache entries and bound the number of questions sent to the model per request.

## Quick start

RAGCache runs on **Python 3.9+** with the standard library. NumPy is optional. If available in the active Python environment, it automatically accelerates LNG v4's vector comparisons. The source checkout can be run directly. Installing the project with `python3 -m pip install .` also exposes the `ragcache` command.

### Run the offline demo

```sh
python3 -m ragcache demo --directory runs/my-first-demo
```

The demo uses a small, deterministic Project Atlas fixture. Its JSON output includes a cold query from `rag`, a first-page hit from `cache` that returns `12 March 2025`, and an LNG v4 pass that compresses **5 entries to 2** in one packed request. The output directory contains the SQLite database and traces. Use a fresh directory for each demo. No credentials, external corpus or model calls are needed.

### Connect a model gateway

Copy [the local example](configs/local.example.json) and set its model IDs, gateway URL and embedding format for your provider. The example uses a two-document manifest. Set `RAGCACHE_API_KEY` in the process environment through your credential manager or shell. Keep the local configuration and run directory private.

```sh
cp configs/local.example.json configs/local.json
python3 -m ragcache --config configs/local.json put "When did Project Atlas launch?" \
  --answer "12 March 2025" --evidence atlas_launch --id atlas-launch
python3 -m ragcache --config configs/local.json query "What was Project Atlas's launch date?" \
  --request-id atlas-query-01
python3 -m ragcache --config configs/local.json compact --mode one-hop --workers 30 \
  --run-id atlas-dedup-01
python3 -m ragcache --config configs/local.json stats
```

Paths in the config are relative to the config file. `put` requires document IDs present in the manifest. The Cache can reuse answers with this setup. To answer misses, configure the [RISE adapter](#rise-and-frozen-baselines) or supply a backend through the Python API. `stats` reads local state and needs no gateway credential. Compaction mutates the configured database. Point maintenance runs at an independent writable copy when keeping a frozen input for comparison.

### Use the Python API

```python
from contextlib import closing

from ragcache import RAGAnswer
from ragcache.configuration import open_cache


class AtlasBackend:
    def answer(self, question, *, trace):
        # Replace this fixture with your retriever and answer generator.
        trace.emit("atlas_fixture", question=question)
        return RAGAnswer("12 March 2025", ("atlas_launch",), {"total_tokens": 0})


cache, configured_backend = open_cache("configs/local.json")
with closing(cache.store):
    result = cache.query(
        "What day did Project Atlas launch?",
        rag=configured_backend or AtlasBackend(),
        request_id="atlas-python-01",
    )
    print(result.source, result.answer, result.helpful_history_question_ids)
```

`RAGCache` is the service facade. Pass a `CacheStore`, `DocumentProvider` and `ModelClient` to construct it directly. A custom `RAGBackend.answer(question, *, trace)` returns `RAGAnswer` with a nonempty answer, real supporting document IDs and optional metadata. `put()` validates document IDs through `DocumentProvider.contains()`. On misses with no backend, the service raises `CacheMiss`.

## Online query flow

1. Rank all cached questions by decreasing cosine similarity, breaking ties by stable entry ID. The default configuration uses 30 questions per page, up to four pages. Configure `max_pages` or set an explicit candidate limit. Both modes apply an inclusive cosine floor of 0.30 before truncation. The extra probe counts only if it meets this floor. An empty result explores zero pages. Set `cache.retrieval_similarity_threshold` to `null` to reproduce unfiltered queries. The legacy key `similarity_threshold` remains an alias. Omitted settings use the new defaults. Use fresh run IDs when changing configurations.
2. Each call receives the query and one page of questions. Short string IDs denote absolute ranks. Only `select_question(question_id)` is available. An empty string advances to a fresh page or routes to RAG at the end. Earlier choices expire. The model never sees stored answers, prior turns or prior reasoning.
3. A valid rank returns its stored answer verbatim. Page-one hits refresh usage. Deeper hits first admit a new entry with inherited evidence, then credit the selected entry. An empty cache or a terminal refusal routes to RAG. Invalid tool responses trigger retries and can never authorize fallback.
4. For a one-shot comparison use `CacheConfig(page_size=120, max_pages=1)`. The separate experiment adapter binds the frozen prompts and handles delayed grades. Production rejects unresolved answers.

## Offline LNG v4 compaction

An LNG node represents one exact evidence-ID set. A Hasse edge joins a set to a minimal proper superset among the sets present in the graph. `compact --mode node` compares within nodes. `compact --mode one-hop` also compares across Hasse edges whose endpoints differ by **exactly one document**.

| Mechanism | How it works |
|---|---|
| Within-node pruning | Form connected components using inclusive `cache.compaction_similarity_threshold` (default `0.30`, independent of retrieval). Skip isolated entries and split oversized components into balanced chunks. |
| Cross-node and cross-chunk pruning | Build components from qualifying cross-partition pairs. For components above 25 questions, split each side into groups of at most 12 and compare only subpairs containing a qualifying edge. |
| Bounded request packing | Flat and Partitioned pools are separate. A request contains at most 25 questions across its subtasks, with disjoint `lease_nodes` within each pack. Cross-node unions stay in `pending_unions` until `settle()` can apply them safely. Two format failures on an identical packed request downgrade its subtasks to solo requests with the frozen inputs. |
| Recovery and commit | Incremental union-find tracks equivalence classes. The scheduler writes a journal of state transitions and saves a full snapshot every 1,000 updates. Recovery validates the configuration, replays the journal and reuses compatible accepted receipts before committing deletions and updating the graph. |
| Optional NumPy fast path | `VectorSimilarity` uses tiled float64 matrix products. It recomputes scores in the `8 * eps * dimension` threshold margin with `math.fsum`. Without NumPy it uses the same scalar comparison throughout. |

A compaction run uses **30 workers** and keeps **one entry per confirmed equivalence group**. Similarity only selects comparisons. The P2 compaction prompt asks whether one core answer fully resolves every active request in a group. The model must confirm equivalence before a union is applied. Online question selection uses its own prompt.

### Which entry survives

An admission and a successful answer selection each add a usage event. The usage ledger tracks lifetime count `H_i` and count `R_i` within the most recent **200 use IDs**. Each compaction freezes this ledger. For a group, form the normalized older and recent usage distributions and then mix them as follows.

```text
p_i = (H_i - R_i) / sum_j(H_j - R_j)
q_i = R_i / sum_j(R_j)
D = 0.5 * sum_i(abs(p_i - q_i))
kappa = 160 - 80 * D
lambda = n / (n + kappa)
F_i = (1 - lambda) * p_i + lambda * q_i
U_i = sum(1 / page for each hit)
score_i = F_i * (1 + 0.2 * U_i / (H_i - 1 + 2))
```

Here `n` is the number of use IDs in the frozen recent window. When the window is full and both distributions exist, the recent weight ranges from 55.56% to 71.43%. If only one distribution exists, use it alone. Within 1e-12 of the group maximum prefer entries with hits, then larger mean reciprocal hit page, higher recent count and ascending entry ID. See [LNG v4 design and recovery](docs/lng_compaction.md) for request envelopes and recovery details.

### Page-limit exhaustion

`cache.stats()` and CLI `stats` report two independent windows. `usage_window_events` counts the most recent 200 use IDs for retention. `k_window_queries` counts up to 200 completed online queries in completion order. A query contributes one to the exhaustion numerator when the model reaches the configured page cap, requests fallback, and another eligible candidate exists beyond the cap. The extra candidate is used only for this check. Empty retrieval and natural exhaustion contribute zero. `recent_query_count` is the denominator and `recent_fallback_rate` is the fraction, or `null` for an empty window. Each completed request ID contributes once.

The query window reports mean extra pages L, deep-page fraction D and exhaustion fraction K. These statistics do not trigger compaction. Schema v2 stores a single REAL page utility accumulator per entry. Older snapshots expose missing page history explicitly and must be rebuilt separately. Open frozen stores with `CacheStore(..., read_only=True)` for evaluation. Use `immutable=True` only for a closed, checkpointed snapshot. Read-only queries return their terminal decision and exhaustion flag and leave usage, entries and query statistics untouched. Open older 400-event stores read-only for inspection. Rebuild the event ledger in a separate database when changing window sizes.

## Model gateway protocol

| Operation | Request and response |
|---|---|
| Chat | The default path is `/v1/chat/completions`. The JSON payload contains `model`, `messages`, `temperature`, `max_tokens` and, for cache lookup, one required tool with parallel calls disabled. The response uses `choices[0].message` and `finish_reason`. Return function calls with an ID, a name and JSON-encoded arguments. |
| Embedding | The default path is `/v1/embeddings`. The `multimodal` format uses one `{"type":"text","text":"..."}` item in `input`. The `openai` format uses one text string in an array. Return one finite, nonzero vector in `data[0].embedding`. |
| Model identity and usage | Optional expected response model IDs and embedding dimensions can be set in `models`. Report input, output and total tokens under `usage`. Unknown usage remains distinguishable from zero. |

The built-in transport expects non-streaming JSON responses and uses bearer authentication. It sends `reasoning_effort` when configured. The experiment adapter uses `responses_payload` for streaming Responses requests with one required tool and xhigh effort. A caller can implement a different transport by exposing `post(path, payload)` and returning the same response object.

## RISE and frozen baselines

- [The generic RISE config](configs/rise.example.json) connects the native [RISE-BM25 adapter](ragcache/adapters/rise.py). Supply a local RISE checkout, a matching BM25 index and a JSONL manifest of `id` and `path` records. RISE document paths are relative to `corpus/` in the prepared directory. Native RISE runs on Linux with `bwrap` and `rg`, defaults to 100 regular turns and can request one forced final answer. The adapter records source hashes and validates citations against the retrieved workspace.
- [ReferenceBackend](ragcache/adapters/reference.py) replays frozen fallback results keyed by exact question text and checked against a caller-supplied identity. A compatible record includes `question`, `identity`, `answer`, `evidence`, `score`, `input_tokens`, `output_tokens`, `total_tokens`, `iterations` and `active_seconds`. The CLI's optional `baseline` object takes a `records` JSON file path and an `identity` object. A compatible replay exposes its frozen score and usage in the result metadata. Missing or incompatible records invoke the configured real backend.
- The manifest, cache database and baseline records should use the same document IDs. The service binds database identity to the corpus and embedding configuration, and the CLI binds it to the document manifest hash.

## Trace audit and recovery

Set `run_directory` to persist traces. Each request ID maps to a hashed subdirectory. Query traces under `queries/` include the frozen ranking, tool history, model request, response and validation events, query and agent state, and usage totals. To recover a query, supply the same `--request-id`, question, configuration, database, trace directory and code version. A completed query can return its saved result. Admission and useful-answer credits have idempotent identifiers.

Resume a compaction with the same `--run-id`, database copy, trace directory and configuration. The scheduler validates the snapshot before resuming. If a bounded task retry window is exhausted, `compact --retry-failed` explicitly grants a new window for failed tasks. Cache lookups retry a rejected model turn in place up to three times. Exhausted retries raise a technical failure and preserve the query checkpoint. A running compaction should have exclusive ownership of its writable database copy.

The public trace summary records all actual requests, including retries, and exposes accepted and discarded usage by stage. External baseline usage appears separately. The trace can contain private questions, stored answers and model responses. Treat it as run data.

## Source layout

| Module | Responsibility |
|---|---|
| [`ragcache/service.py`](ragcache/service.py), [`ragcache/agent.py`](ragcache/agent.py), [`ragcache/prompts.py`](ragcache/prompts.py) | Public API, query flow, question selection, versioned model prompts |
| [`ragcache/compaction.py`](ragcache/compaction.py), [`ragcache/compaction_planning.py`](ragcache/compaction_planning.py) | LNG v4 scheduler, journal, vector pruning and packed request validation |
| [`ragcache/lng.py`](ragcache/lng.py), [`ragcache/store.py`](ragcache/store.py) | Evidence-set graph and transactional SQLite storage |
| [`ragcache/scoring.py`](ragcache/scoring.py), [`ragcache/usage.py`](ragcache/usage.py) | Retention score and recent-use ledger |
| [`ragcache/models.py`](ragcache/models.py), [`ragcache/trace.py`](ragcache/trace.py) | Gateway transport, request validation and trace accounting |
| [`ragcache/adapters/`](ragcache/adapters/), [`ragcache/types.py`](ragcache/types.py) | RAG integration protocols, native RISE and reference replay |
| [`ragcache/cli.py`](ragcache/cli.py), [`ragcache/configuration.py`](ragcache/configuration.py), [`ragcache/demo.py`](ragcache/demo.py) | CLI, configuration and offline demo |

Run the offline suite with `python3 -m unittest discover`. See [validation](VALIDATION.md) for the release checks.
