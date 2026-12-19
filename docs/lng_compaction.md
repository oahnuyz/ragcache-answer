# LNG v4 compaction design

LNG v4 compares question texts in a graph of evidence sets. SQLite records the entry, normalized embedding and evidence IDs. Entries with identical evidence belong to one node, regardless of question semantics. The graph has Hasse cover edges among currently present sets. Node mode schedules comparisons within each node. One-hop mode additionally schedules cover edges for which the child adds exactly one evidence ID. The endpoints and their dependencies are fixed during a compaction run.

## Comparison planning

- **Within a node.** Build connected components from vector pairs with cosine at least `compaction_similarity_threshold` (default 0.30, formerly 0.35). A component only defines which pairs are worth comparing. It does not establish semantic equivalence. Isolated entries require no model request. Split a component over 25 entries into balanced chunks, compare inside each, then plan any comparisons across chunks using their temporary representatives.
- **Across partitions.** A cross-node edge waits for both node barriers. A cross-chunk merge waits for all its chunk tasks. Filter cross-partition representative pairs at the same cosine threshold and build connected components of the resulting graph. For two partitions this is a bipartite graph. For an oversized component, split each partition into balanced blocks of at most 12. The matrix fallback includes only pairs of blocks that contain a qualifying cross-partition pair.
- **Vector arithmetic.** `VectorSimilarity` uses stored normalized vectors. With NumPy, it computes float64 tiled dot products and checks scores near the boundary again with `math.fsum`, using a margin of `8 * eps * dimension`. Without NumPy, `math.fsum` implements the inclusive test for every candidate pair.

## Packing and response validation

The scheduler maintains two ready pools, one for flat node or chunk tasks and one for partitioned edge or merge tasks. A packed request never mixes the two pools. It contains at most 25 questions across all subtasks and combines only snapshots with disjoint `lease_nodes`. Snapshots map request-local integer IDs back to cache entries. For cross-node comparisons, each proxy identifies a complete local class in the union-find.

P2 compares the active requests. The same core answer must fully resolve each question in a group. Differences in detail are acceptable when shared context establishes the detail. Keep separate questions whose targets, conditions, directions, independent subquestions or required outputs change the answer.

Flat tasks use `COMPACT_SYSTEM` or `PACKED_FLAT_SYSTEM`. Cross-node and cross-chunk tasks use `COMPACT_EDGE_SYSTEM` or `PACKED_PARTITIONED_SYSTEM` to require groups spanning at least two partitions. All four prompts share the same decision rule. A packed response keeps each task independent.

A single task uses its corresponding prompt and expects an object such as `{"equivalent_groups":[[1,2]]}`. A pack has a `tasks` array and expects a `results` array with exactly one row for each task. For example, one response can accept an equivalence group in one task and return no groups in another.

```json
{"results":[{"task_id":1,"equivalent_groups":[[1,2]]},{"task_id":2,"equivalent_groups":[]}]}
```

The program validates the entire envelope before applying any subtask result. It rejects foreign or repeated IDs, malformed groups and groups that fail a cross-partition requirement. A format failure retries the identical packed payload once. If the second attempt also fails validation, the scheduler falls back to solo subtasks using their frozen inputs.

## One-hop expansion and final retention

Once a node finishes its internal comparisons, each of its local classes has a fixed temporary representative. The frozen usage ledger and the [group-local rank formula](../README.md#which-entry-survives) determine that choice. Every incident edge uses the same representative. Edge results stay in `pending_unions` while other comparisons run. On a path A–B–C, matching A with B leaves the B representative available for B–C, even if A scored higher.

After all tasks finish, `finalize()` joins the accepted edges in one journal transition. It then scores every original member within its final class and records one deletion set. Group membership affects score normalization, so a member that did not represent its node can still survive. The database applies the deletions in one transaction.

## State and recovery

| Record | Use |
|---|---|
| `compact_state.json` | Configuration, input identity, initial graph/task plan, frozen usage, working state and journal sequence. Captured initially, every 1,000 transitions and at completion. |
| `events.jsonl` | Application-level write-ahead journal and task diagnostics. Recovery validates run ID and sequence and replays transitions after the last snapshot. |
| `tasks/<request-hash>/` | Per-request model payloads, decisions and accepted receipts bound to the frozen request fingerprint. |
| SQLite `compaction_commits` | Commit receipt for physical deletion. Recovery after commit repairs the in-memory graph without issuing another model request. |

Use the same `--run-id`, trace directory, database copy, option values and code revision to resume. The checkpoint records `retention=final_full_group`. Older checkpoints require the original code revision. The scheduler replays accepted receipts and can recover a compatible logged response that arrived before the receipt was written. If a task exhausts its retry budget, compaction keeps the checkpoints and the database transaction for deletion is withheld. Use `--retry-failed` to open a new retry window after resolving the failure. Compaction validates the database revision and usage snapshot before committing deletions.

The runtime uses 30 workers, a 25-question request limit, a 200-event recent-use window and one retained entry per confirmed group.

Use the same scoring rule for intermediate representatives and final retention. Scale the frequency score by 1 + 0.2 times the accumulated reciprocal hit page divided by the number of hits plus two. Within 1e-12 of the maximum, prefer any hits, larger average reciprocal page, greater recent count, then ascending ID. When both older and recent usage exist and the 200-event window is full, recent usage carries 55.56% to 71.43% of the score. The separate 200-query fallback window measures online page-limit exhaustion.
