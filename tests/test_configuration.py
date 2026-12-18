import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ragcache.adapters.rise import RISEBackend
from ragcache.configuration import open_cache
from ragcache.demo import run_demo
from ragcache.service import CacheMiss
from ragcache.types import RAGAnswer
from tests.helpers import ScriptedTransport, select


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def open_example(self, name, **extra):
        project = Path(__file__).resolve().parents[1]
        settings = json.loads((project / "configs" / f"{name}.example.json").read_text())
        settings.update(manifest=str(project / "examples/documents.jsonl"),
                        database="cache.db", run_directory="traces", **extra)
        settings["models"] = {"chat_path": "/v1/chat/completions", "reasoning_effort": None, "dimensions": 2}
        path = self.root / "config.json"
        path.write_text(json.dumps(settings), encoding="utf-8")
        with patch("ragcache.configuration.HTTPTransport", return_value=ScriptedTransport([select("1")])):
            cache, backend = open_cache(str(path), require_key=False)
        self.addCleanup(cache.store.close)
        return cache, backend

    def test_rise_handles_only_the_miss(self):
        cache, backend = self.open_example("rise")
        self.assertIsInstance(backend, RISEBackend)
        answer = RAGAnswer("12 March 2025", ("atlas_launch",), {"total_tokens": 50})
        with patch.object(backend, "answer", return_value=answer) as fallback:
            first = cache.query("When did Atlas launch?", backend, request_id="cold")
            second = cache.query("What was the Atlas launch date?", backend, request_id="hit")
        fallback.assert_called_once()
        self.assertEqual((first.source, second.source), ("rag", "cache"))
        self.assertEqual(first.evidence, answer.evidence)
        self.assertEqual(second.answer, answer.answer)
        self.assertEqual(second.rag_metadata, {})

    def test_local_config_has_no_fallback(self):
        cache, backend = self.open_example("local")
        self.assertIsNone(backend)
        with self.assertRaises(CacheMiss):
            cache.query("When did Atlas launch?", backend)

    def test_legacy_settings_fail_before_opening_store(self):
        with self.assertRaisesRegex(ValueError, "baseline"):
            self.open_example("rise", baseline={"records": "unused.json"})
        self.assertFalse((self.root / "cache.db").exists())

    def test_offline_fixture_demo_includes_usage_and_compaction(self):
        result = run_demo(self.root / "demo")
        self.assertEqual(result["mode"], "offline_fixture")
        self.assertEqual((result["compaction"]["before"], result["compaction"]["after"]), (5, 2))
        self.assertEqual(result["compaction"]["metrics"]["packed_dispatches"], 1)
        self.assertEqual(len(result["cache_query"]["helpful_history_question_ids"]), 1)
