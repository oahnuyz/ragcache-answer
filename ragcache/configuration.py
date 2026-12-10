"""Construct the cache and optional RISE backend from an experiment configuration."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .adapters.reference import ReferenceBackend
from .adapters.rise import RISEBackend, RISEConfig
from .documents import FileDocumentProvider
from .models import HTTPTransport, ModelClient, ModelConfig
from .service import CacheConfig, RAGCache
from .store import CacheStore


def open_cache(config_path: str, *, require_key: bool = True, read_only: bool = False):
    path = Path(config_path).resolve()
    settings = json.loads(path.read_text(encoding="utf-8"))

    def resolve(value: str) -> str:
        return str((path.parent / value).resolve())

    models = ModelConfig(**settings.get("models", {}))
    key_variable = settings.get("api_key_env", "RAGCACHE_API_KEY")
    key = os.environ.get(key_variable, "")
    if require_key and not key:
        raise ValueError("Set the API key environment variable: " + key_variable)
    client = ModelClient(models, HTTPTransport(models.base_url, key, models.timeout_seconds))
    documents = FileDocumentProvider.from_manifest(resolve(settings["manifest"]))
    store = CacheStore(resolve(settings["database"]), corpus_id=settings["corpus_id"], read_only=read_only, embedding_identity={
        "model": models.embedding_model, "format": models.embedding_format, "dimensions": models.dimensions,
        "normalization": "l2", "text_prefix": ""})
    store.bind_corpus_manifest(documents.manifest_sha256)
    cache = RAGCache(store, documents, client, config=CacheConfig(**settings.get("cache", {})),
                    run_directory=resolve(settings["run_directory"]))
    rag = None
    if settings.get("rise"):
        rise = dict(settings["rise"])
        rise["repository"] = resolve(rise["repository"])
        rise["index_directory"] = resolve(rise["index_directory"])
        rag = RISEBackend(client, RISEConfig(**rise), documents)
    if settings.get("baseline"):
        baseline = settings["baseline"]
        availability_error = None
        try:
            records = json.loads(Path(resolve(baseline["records"])).read_text(encoding="utf-8"))
        except FileNotFoundError:
            records, availability_error = {}, "baseline file missing"
        except (json.JSONDecodeError, UnicodeError):
            records, availability_error = {}, "incompatible baseline file: invalid JSON"
        rag = ReferenceBackend(records, identity=baseline["identity"], fallback=rag, documents=documents,
                               availability_error=availability_error)
    return cache, rag
