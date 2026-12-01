"""Public facade; RAG integrations implement only answer() and document access."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import time
from uuid import uuid4

from .agent import CacheAgent
from .compaction import CompactionResult, compact
from .history_answer import HistoryAnswerAgent
from .lng import LNG
from .models import ModelClient, RetryExhausted
from .store import CacheStore
from .trace import Trace, implementation_signature
from .types import CacheEntry, DocumentProvider, QueryResult, RAGAnswer, RAGBackend


class CacheMiss(RuntimeError):
    """No answer from cache and no RAG backend was supplied."""


@dataclass(frozen=True)
class CacheConfig:
    max_candidates: int = 60
    page_size: int = 10
    similarity_threshold: float | None = None
    reuse_mode: str = "history_answer"

    def __post_init__(self):
        if not 1 <= self.max_candidates <= 60 or not 1 <= self.page_size <= 10:
            raise ValueError("At most 60 candidates and 10 questions per page")
        if self.max_candidates > self.page_size * 6:
            raise ValueError("Candidate paging must fit in at most six pages")
        if self.similarity_threshold is not None and not -1 <= self.similarity_threshold <= 1:
            raise ValueError("Cosine threshold must be in [-1, 1]")


class IRCache:
    """One owner per database. Schedule compact() between query workloads."""

    def __init__(self, store: CacheStore, documents: DocumentProvider, client: ModelClient,
                 *, config: CacheConfig | None = None, run_directory: str | Path | None = None):
        self.store = store
        self.documents = documents
        self.client = client
        self.config = config or CacheConfig()
        if self.config.reuse_mode == "history_answer":
            self._agent_type = HistoryAnswerAgent
        elif self.config.reuse_mode == "evidence":
            self._agent_type = CacheAgent
        else:
            raise ValueError("reuse_mode must be 'evidence' or 'history_answer'")
        self.run_directory = Path(run_directory) if run_directory is not None else None
        self.graph = LNG()
        for entry in store.entries.values():
            self.graph.add(entry.id, entry.evidence)

    def _trace(self, category: str, request_id: str) -> Trace:
        key = hashlib.sha256(request_id.encode()).hexdigest()
        return Trace(self.run_directory / category / key if self.run_directory else None)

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
                         "prompt": self._agent_type.prompt_version, "corpus_id": self.store.corpus_id,
                         "implementation": implementation_signature()}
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
                             tuple(state.get("helpful_history_question_ids", [])), state.get("rag_metadata", {}))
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
                hits = self.store.search(state["embedding"][0], limit=self.config.max_candidates,
                                         threshold=self.config.similarity_threshold)
            state["candidates"] = [asdict(e) for e, _ in hits]
            trace.emit("cache_ranking", hits=[{"id": e.id, "score": score} for e, score in hits],
                       revision=self.store.revision)
            trace.save("query_state", state)
        if "cache_outcome" not in state:
            candidates = [CacheEntry(**{**r, "evidence": tuple(r["evidence"])}) for r in state["candidates"]]
            agent = self._agent_type(self.client, self.documents, self.config.page_size)
            with trace.span("cache_agent_wall"):
                try:
                    outcome = agent.run(question, candidates, trace)
                    state["cache_outcome"] = asdict(outcome)
                except RetryExhausted as exc:
                    saved = trace.load("cache_state") or {}
                    state["cache_outcome"] = {"answer": None, "evidence": [], "pages_viewed": saved.get("pages", 0)}
                    trace.emit("cache_failed", error=str(exc))
            trace.save("query_state", state)
    def _execute_query(self, question: str, request_id: str, state: dict,
                       trace: Trace, rag: RAGBackend | None) -> None:
        # These two cache spans do not overlap each other or the backend call.
        # Their sum remains meaningful when a request resumes from checkpoints.
        with trace.span("cache_lookup_wall"):
            self._lookup_cache(question, state, trace)
        outcome = state["cache_outcome"]
        result = None
        if "answer" not in state and outcome["answer"] is None:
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
            recorded = self.store.usage.record_helpful(request_id, helpful)
            if recorded:
                trace.emit("helpful_usage", request_id=request_id, ids=helpful)

    def delete(self, entry_id: str) -> None:
        if entry_id not in self.store.entries:
            raise KeyError(entry_id)
        trace = self._trace("deletions", uuid4().hex)
        with trace.span("delete_storage"):
            self.store.delete_many([entry_id])
        with trace.span("delete_lng"):
            self.graph.remove(entry_id)
        trace.emit("delete", entry_id=entry_id)

    def compact(self, *, expand: bool = True, workers: int | None = None,
                run_id: str | None = None, retry_failed: bool = False,
                algorithm: str = "fixed_edges_v3") -> CompactionResult:
        """For v4, open this service on an independent writable copy of the initial store."""
        trace = self._trace("compactions", run_id or uuid4().hex)
        if algorithm == "lng_v4":
            from .compaction_v4 import compact as compact_v4, WORKERS
            return compact_v4(self.store, self.graph, self.client, expand=expand,
                              workers=WORKERS if workers is None else workers, trace=trace,
                              retry_failed=retry_failed)
        if algorithm != "fixed_edges_v3":
            raise ValueError(f"Unknown compaction algorithm: {algorithm}")
        return compact(self.store, self.graph, self.client, expand=expand,
                       workers=10 if workers is None else workers, trace=trace, retry_failed=retry_failed)
