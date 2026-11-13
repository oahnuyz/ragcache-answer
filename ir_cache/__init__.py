"""Question-to-evidence caching, independent of the underlying RAG system."""

from .types import CacheEntry, Document, RAGAnswer, QueryResult
from .service import IRCache, CacheConfig

__all__ = ["IRCache", "CacheConfig", "CacheEntry", "Document", "RAGAnswer", "QueryResult"]
