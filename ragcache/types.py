from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence


@dataclass(frozen=True)
class CacheEntry:
    id: str
    question: str
    evidence: tuple[str, ...]
    answer: str | None = None
    source: str = "rag"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Document:
    id: str
    text: str


@dataclass(frozen=True)
class RAGAnswer:
    answer: str
    evidence: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryResult:
    answer: str
    source: str
    evidence: tuple[str, ...]
    pages_viewed: int
    cache_entry_id: str | None
    metrics: dict[str, Any]
    request_id: str
    helpful_history_question_ids: tuple[str, ...] = ()
    rag_metadata: dict[str, Any] = field(default_factory=dict)
    cache_terminal: str = ""
    exhausted_page_cap: bool = False


class DocumentProvider(Protocol):
    """Only the adapter knows how IDs resolve to original documents."""

    def contains(self, document_id: str) -> bool: ...

    def read_many(self, document_ids: Sequence[str]) -> list[Document]: ...


class RAGBackend(Protocol):
    def answer(self, question: str, *, trace: Any) -> RAGAnswer: ...
