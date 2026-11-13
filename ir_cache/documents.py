"""Resolve document IDs without storing another copy of the corpus."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Mapping, Sequence

from .types import Document


class FileDocumentProvider:
    def __init__(self, root: str | Path, paths: Mapping[str, str]):
        self.root = Path(root).resolve()
        self.paths = dict(paths)
        self.manifest_sha256: str | None = None

    @classmethod
    def from_manifest(cls, manifest: str | Path) -> FileDocumentProvider:
        """Paths in the prepared JSONL are relative to its parent, not corpus/."""
        manifest = Path(manifest)
        paths = {}
        digest = hashlib.sha256()
        with manifest.open("rb") as f:
            for line in f:
                digest.update(line)
                row = json.loads(line)
                if row["id"] in paths:
                    raise ValueError("Duplicate document ID: " + row["id"])
                paths[row["id"]] = row["path"]
        provider = cls(manifest.parent, paths)
        provider.manifest_sha256 = digest.hexdigest()
        return provider

    def contains(self, document_id: str) -> bool:
        return document_id in self.paths

    def path(self, document_id: str) -> Path:
        path = (self.root / self.paths[document_id]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Document path escapes corpus root: " + document_id)
        return path

    def read_many(self, document_ids: Sequence[str]) -> list[Document]:
        return [Document(doc_id, self.path(doc_id).read_text(encoding="utf-8"))
                for doc_id in dict.fromkeys(document_ids)]


class MemoryDocumentProvider:
    """Small, explicit fixtures for local demos and tests."""

    def __init__(self, documents: Mapping[str, str]):
        self.documents = dict(documents)

    def contains(self, document_id: str) -> bool:
        return document_id in self.documents

    def read_many(self, document_ids: Sequence[str]) -> list[Document]:
        return [Document(doc_id, self.documents[doc_id]) for doc_id in dict.fromkeys(document_ids)]
