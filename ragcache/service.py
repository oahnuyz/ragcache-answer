"""Public facade; RAG integrations implement only answer() and document access."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import time
from uuid import uuid4

from .agent import CacheAgent
from .compaction import WORKERS, CompactionResult, compact
from .compaction_planning import THRESHOLD, cosine_threshold
from .lng import LNG
from .models import ModelClient, RetryExhausted
from .store import CacheStore
from .trace import Trace, implementation_signature
from .types import CacheEntry, DocumentProvider, QueryResult, RAGAnswer, RAGBackend


class CacheMiss(RuntimeError):
    """No answer from cache and no RAG backend was supplied."""


_UNSET = object()


@dataclass(frozen=True, init=False)
class CacheConfig:
    max_candidates: int | None = None
    page_size: int = 30
    retrieval_similarity_threshold: float | None = 0.30
    max_pages: int | None = None
    compaction_similarity_threshold: float = THRESHOLD

    def __init__(self, max_candidates=None, page_size=30, similarity_threshold=_UNSET,
                 max_pages=None, *, retrieval_similarity_threshold=_UNSET,
                 compaction_similarity_threshold=THRESHOLD):
        # Preserve the old third positional argument and explicit unfiltered null.
        retrieval = retrieval_similarity_threshold
        if similarity_threshold is not _UNSET:
            if retrieval is not _UNSET:
                raise ValueError("Specify only one retrieval threshold")
            retrieval = similarity_threshold
        if retrieval is _UNSET:
            retrieval = 0.30
        if retrieval is not None:
            retrieval = cosine_threshold(retrieval)
        object.__setattr__(self, "retrieval_similarity_threshold", retrieval)
        object.__setattr__(self, "compaction_similarity_threshold",
                           cosine_threshold(compaction_similarity_threshold))
        object.__setattr__(self, "max_candidates", max_candidates)
        object.__setattr__(self, "page_size", page_size)
        object.__setattr__(self, "max_pages", max_pages)
        for v in (self.page_size, self.max_candidates, self.max_pages):
            if v is not None and (type(v) is not int or v < 1):
                raise ValueError("Page width, count and candidate limit must be positive integers")
        if self.page_size is None:
            raise ValueError("Expected a page size")
        pages = self.max_pages or 4
        cap = self.max_candidates or self.page_size * pages
        actual = (cap + self.page_size - 1) // self.page_size
        if self.max_pages is not None and actual != pages:
            raise ValueError("Inconsistent page and candidate limits")
        object.__setattr__(self, "max_pages", actual)
        object.__setattr__(self, "max_candidates", cap)

    @property
    def similarity_threshold(self):
        """Legacy name for the online retrieval setting."""
        return self.retrieval_similarity_threshold


class RAGCache:
    """One owner per database. Schedule compact() between query workloads."""

    def __init__(self, store: CacheStore, documents: DocumentProvider, client: ModelClient,
                 *, config: CacheConfig | None = None, run_directory: str | Path | None = None):
        self.store = store
        self.documents = documents
        self.client = client
        self.config = config or CacheConfig()
        self.run_directory = Path(run_directory) if run_directory is not None else None
        self.graph = LNG()
        for entry in store.entries.values():
            self.graph.add(entry.id, entry.evidence)

    def _trace(self, category: str, request_id: str) -> Trace:
        key = hashlib.sha256(request_id.encode()).hexdigest()
        return Trace(self.run_directory / category / key if self.run_directory else None)

    def stats(self) -> dict:
        return {"entries": len(self.store.entries), "evidence_nodes": len(self.graph.nodes),
                "revision": self.store.revision, "usage_window_events": self.store.usage.window_size,
                **self.store.fallback_stats()}

    def put(self, question: str, answer: str | None, evidence: list[str] | tuple[str, ...],
            rag_total_tokens: int | None, *, entry_id: str | None = None, source: str = "rag",
            metadata: dict | None = None, trace: Trace | None = None,
            _embedding: tuple[list[float], str] | None = None) -> CacheEntry:
        if not question.strip() or not evidence:
            raise ValueError("Cache entries require a question and nonempty supporting evidence")
        evidence = tuple(sorted(set(evidence)))
        unknown = [i for i in evidence if not self.documents.contains(i)]
        if unknown:
            raise ValueError("Unknown evidence IDs: " + repr(unknown))
        entry_id = entry_id or uuid4().hex
        existing = self.store.entries.get(entry_id)
        if existing is not None:
            if (existing.question, existing.evidence) != (question, evidence):
                raise ValueError("Cache ID was reused for different data")
            return existing
        trace = trace or self._trace("puts", entry_id)
        with trace.span("put_wall"):
            if _embedding is None:
                with trace.span("put_embedding_wall"):
                    vector, response_model = self.client.embed(question, trace=trace, stage="put_embedding")
            else:
                vector, response_model = _embedding
                trace.emit("embedding_reused", source="query_embedding", target="put_embedding")
            self.store.bind_embedding(vector, response_model)
            entry = CacheEntry(entry_id, question, evidence, answer, source,
                               {**(metadata or {}), "rag_total_tokens": rag_total_tokens})
            with trace.span("put_storage"):
                self.store.put(entry, vector)
            with trace.span("put_lng"):
                self.graph.add(entry.id, entry.evidence)
        trace.emit("put", entry=asdict(entry))
        return entry

    def query(self, question: str, rag: RAGBackend | None = None, *, request_id: str | None = None) -> QueryResult:
        if not question.strip():
            raise ValueError("Question must not be empty")
        request_id = request_id or uuid4().hex
        trace = self._trace("queries", request_id)
        configuration = {"cache": asdict(self.config), "model": asdict(self.client.config),
                         "prompt": CacheAgent.prompt_version, "corpus_id": self.store.corpus_id,
                         "implementation": implementation_signature(), "query_only": self.store.query_only}
        state = trace.load("query_state") or {"question": question, "request_id": request_id,
                                               "configuration": configuration}
        if state["question"] != question or state["configuration"] != configuration:
            raise ValueError("Request ID belongs to a different question or configuration")
        if state.get("result"):
            result = dict(state["result"])
            result["evidence"] = tuple(result["evidence"])
            result["helpful_history_question_ids"] = tuple(result.get("helpful_history_question_ids", []))
            return QueryResult(**result)
        trace.emit("query_start", request_id=request_id, configuration=configuration)
        started = time.perf_counter()
        try:
            self._execute_query(question, request_id, state, trace, rag)
        finally:
            trace.emit("span", stage="query_wall", seconds=time.perf_counter() - started)
        result = QueryResult(state["answer"], state["source"], tuple(state["evidence"]),
                             state["pages"], state.get("cache_entry_id"), trace.summary(), request_id,
                             tuple(state.get("helpful_history_question_ids", [])), state.get("rag_metadata", {}),
                             state["cache_outcome"]["terminal"], state["exhausted_page_cap"])
        state["result"] = asdict(result)
        trace.save("query_state", state)
        return result

    def _lookup_cache(self, question: str, state: dict, trace: Trace) -> None:
        if "embedding" not in state:
            with trace.span("query_embedding_wall"):
                state["embedding"] = self.client.embed(question, trace=trace, stage="query_embedding")
            self.store.bind_embedding(*state["embedding"])
            trace.save("query_state", state)
        if "candidates" not in state:
            with trace.span("cache_vector_search"):
                hits = self.store.search(state["embedding"][0], limit=self.config.max_candidates + 1,
                                         threshold=self.config.retrieval_similarity_threshold)
            state["has_more_after_cap"] = len(hits) > self.config.max_candidates
            hits = hits[:self.config.max_candidates]
            state["candidates"] = [asdict(e) for e, _ in hits]
            trace.emit("cache_ranking", hits=[{"id": e.id, "score": score} for e, score in hits],
                       revision=self.store.revision, has_more_after_cap=state["has_more_after_cap"])
            trace.save("query_state", state)
        if "cache_outcome" not in state:
            candidates = [CacheEntry(**{**r, "evidence": tuple(r["evidence"])}) for r in state["candidates"]]
            agent = CacheAgent(self.client, self.config.page_size)
            with trace.span("cache_agent_wall"):
                try:
                    outcome = agent.run(question, candidates, trace)
                    state["cache_outcome"] = asdict(outcome)
                except RetryExhausted as exc:
                    trace.emit("cache_failed", error=str(exc))
                    raise
            trace.save("query_state", state)

    def _execute_query(self, question: str, request_id: str, state: dict,
                       trace: Trace, rag: RAGBackend | None) -> None:
        # These two cache spans do not overlap each other or the backend call.
        # Their sum remains meaningful when a request resumes from checkpoints.
        with trace.span("cache_lookup_wall"):
            self._lookup_cache(question, state, trace)
        outcome = state["cache_outcome"]
        result = None
        if "answer" not in state and outcome["terminal"] in ("no_reusable_answer", "empty_candidates"):
            if rag is None:
                raise CacheMiss("Cache cannot answer; supply a RAGBackend to enable fallback")
            with trace.span("rag_wall"):
                result = rag.answer(question, trace=trace)
        with trace.span("cache_finalize_wall"):
            self._finalize_query(question, request_id, state, trace, result)

    def _finalize_query(self, question: str, request_id: str, state: dict,
                        trace: Trace, result: RAGAnswer | None) -> None:
        outcome = state["cache_outcome"]
        state["pages"] = outcome["pages_viewed"]
        max_pages = (self.config.max_candidates + self.config.page_size - 1) // self.config.page_size
        state["exhausted_page_cap"] = (outcome["terminal"] == "no_reusable_answer"
                                       and state["pages"] == max_pages and state["has_more_after_cap"])
        if "answer" not in state:
            if outcome["answer"] is not None:
                state.update(answer=outcome["answer"], evidence=outcome["evidence"], source="cache",
                             helpful_history_question_ids=outcome.get("helpful_history_question_ids", []))
            else:
                if not isinstance(result.answer, str) or not result.answer.strip():
                    raise ValueError("RAG must return a nonempty best-effort answer")
                if not result.evidence:
                    raise ValueError("RAG must identify the real documents used for its answer")
                state.update(answer=result.answer, evidence=list(result.evidence), source="rag", rag_metadata=result.metadata)
                has_native_usage = any(e["event"] == "api_start" and e["stage"].startswith("rag_") for e in trace.events)
                if not has_native_usage:
                    trace.emit("external_usage", stage="rag", usage={
                        **result.metadata.get("external_usage", {}),
                        "total_tokens": result.metadata.get("total_tokens")})
            trace.save("query_state", state)
        if self.store.query_only:
            return
        if state["pages"] >= 2 or state["source"] == "rag":
            summary = trace.summary()
            rag_usage = summary["api"].get("rag_llm", {})
            rag_tokens = None if not rag_usage or rag_usage.get("unknown_total_tokens_requests", 0) else rag_usage["known_total_tokens"]
            if state["source"] == "cache":
                rag_tokens = 0
            if state["source"] == "rag" and "total_tokens" in state.get("rag_metadata", {}):
                rag_tokens = state["rag_metadata"]["total_tokens"]
            entry = self.put(question, state["answer"], state["evidence"], rag_tokens,
                             entry_id=hashlib.sha256(("query:" + request_id).encode()).hexdigest(),
                             source=state["source"], metadata={"request_id": request_id, "usage": summary["api"]},
                             trace=trace, _embedding=state["embedding"])
            state["cache_entry_id"] = entry.id
            trace.save("query_state", state)
        if state["source"] == "cache":
            helpful = state.get("helpful_history_question_ids", [])
            recorded = self.store.usage.record_helpful(request_id, helpful, state["pages"])
            if recorded:
                trace.emit("helpful_usage", request_id=request_id, ids=helpful)
        self.store.record_query_completion(request_id, state["exhausted_page_cap"], state["pages"])

    def delete(self, entry_id: str) -> None:
        if entry_id not in self.store.entries:
            raise KeyError(entry_id)
        trace = self._trace("deletions", uuid4().hex)
        with trace.span("delete_storage"):
            self.store.delete_many([entry_id])
        with trace.span("delete_lng"):
            self.graph.remove(entry_id)
        trace.emit("delete", entry_id=entry_id)

    def compact(self, *, expand: bool = True, workers: int = WORKERS,
                run_id: str | None = None, retry_failed: bool = False) -> CompactionResult:
        """Compact a writable store using LNG v4."""
        trace = self._trace("compactions", run_id or uuid4().hex)
        return compact(self.store, self.graph, self.client, expand=expand,
                       workers=workers, trace=trace, retry_failed=retry_failed,
                       compaction_similarity_threshold=self.config.compaction_similarity_threshold)
