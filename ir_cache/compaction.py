"""Fixed-topology LNG compaction, with parallel independent candidate sets."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
from uuid import uuid4

from .lng import LNG, parallel_groups
from .models import ModelClient, RetryExhausted, json_content, unique_ids
from .prompts import COMPACT_SYSTEM, PROMPT_VERSION
from .store import CacheStore
from .trace import Trace, implementation_signature


@dataclass
class CompactionResult:
    before: int
    after: int
    deleted_ids: list[str]
    groups: int
    llm_batches: int
    failed_centers: list[str]
    skipped_centers: list[str]
    metrics: dict


def compact(store: CacheStore, graph: LNG, client: ModelClient, *, expand: bool = True,
            workers: int = 4, trace: Trace | None = None) -> CompactionResult:
    """The caller schedules this between workloads; puts/queries must be paused."""
    if workers < 1:
        raise ValueError("workers must be positive")
    trace = trace or Trace()
    configuration = {"expand": expand, "workers": workers, "prompt": PROMPT_VERSION,
                     "model": asdict(client.config), "implementation": implementation_signature()}
    state = trace.load("compact_state")
    if state and state["configuration"] != configuration:
        raise ValueError("Compaction checkpoint belongs to a different configuration")
    if state and state.get("result"):
        return CompactionResult(**state["result"])
    with trace.span("compact_wall"):
        state = _run(store, graph, client, expand, workers, trace, configuration, state)
    result = CompactionResult(state["before"], state["before"] - len(state["deleted"]),
                              state["deleted"], state["groups"], state["batches"],
                              state["failed"], state["skipped"], trace.summary())
    state["result"] = asdict(result)
    trace.save("compact_state", state)
    return result


def _run(store: CacheStore, graph: LNG, client: ModelClient, expand: bool, workers: int,
         trace: Trace, configuration: dict, state: dict | None) -> dict:
    # The receipt is committed in the same SQLite transaction as the deletions.
    # It covers a crash after database commit but before checkpoint/graph updates.
    if state and store.compaction_revision(state["run_id"]) is not None:
        with trace.span("compact_graph_update"):
            for entry_id in state["deleted"]:
                if entry_id in graph.question_node:
                    graph.remove(entry_id)
        trace.emit("compact_commit_recovered", run_id=state["run_id"])
        return state
    with trace.span("compact_snapshot"):
        entries = dict(store.entries)
        revision = store.revision
        centers = {i: set(node.questions) for i, node in graph.nodes.items()}
        identity = hashlib.sha256(json.dumps({
            "revision": revision,
            "entries": [(e.id, e.question, e.evidence) for e in sorted(entries.values(), key=lambda e: e.id)],
        }, sort_keys=True).encode()).hexdigest()
    if state and state["identity"] != identity:
        raise ValueError("Cache changed since the compaction checkpoint")
    with trace.span("compact_candidates"):
        candidates = graph.snapshot(expand)
    with trace.span("compact_grouping"):
        groups = parallel_groups(candidates)
    state = state or {"configuration": configuration, "identity": identity, "run_id": uuid4().hex,
                      "before": len(entries), "groups": len(groups), "next_group": 0,
                      "deleted": [], "failed": [], "skipped": [], "batches": 0}
    trace.save("compact_state", state)
    active = set(entries) - set(state["deleted"])

    def deduplicate(center: str, ids: list[str]) -> tuple[str, set[str] | None]:
        with trace.span("compact_prompt", center=center):
            messages = [{"role": "system", "content": COMPACT_SYSTEM},
                        {"role": "user", "content": json.dumps(
                            [{"id": i, "question": entries[i].question} for i in ids], ensure_ascii=False)}]
        allowed = set(ids)

        def validate(message: dict) -> set[str]:
            with trace.span("compact_validation", center=center):
                return set(unique_ids(json_content(message), allowed))

        try:
            _, retained = client.chat(messages, [], validate, trace=trace, stage="compact_llm")
        except RetryExhausted:
            trace.emit("compact_batch_failed", center=center, candidates=ids)
            return center, None
        trace.emit("compact_batch", center=center, candidates=ids,
                   retained=sorted(retained), deleted=sorted(allowed - retained))
        return center, allowed - retained

    trace.emit("compact_plan", expand=expand, workers=workers, revision=revision, groups=groups)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for group_index in range(state["next_group"], len(groups)):
            deleted = set()
            with trace.span("compact_group_wall", group=group_index):
                tasks = []
                for center in groups[group_index]:
                    # Skip an empty center even if its neighbors still survive.
                    ids = sorted(candidates[center] & active)
                    if not centers[center] & active or len(ids) < 2:
                        state["skipped"].append(center)
                        continue
                    tasks.append(pool.submit(deduplicate, center, ids))
                    state["batches"] += 1
                for future in tasks:
                    center, result = future.result()
                    if result is None:
                        state["failed"].append(center)
                    else:
                        deleted.update(result)
            # No member of this group observes another member's deletions.
            active.difference_update(deleted)
            state["deleted"] = sorted(set(entries) - active)
            state["next_group"] = group_index + 1
            trace.save("compact_state", state)
    with trace.span("compact_storage_commit"):
        store.delete_many(state["deleted"], expected_revision=revision, compaction_id=state["run_id"])
    with trace.span("compact_graph_update"):
        for entry_id in state["deleted"]:
            graph.remove(entry_id)
    return state
