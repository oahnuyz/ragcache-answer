from pathlib import Path
import tempfile
import unittest

from ir_cache.adapters.rise import RISEBackend, RISEConfig, final_answer_object
from ir_cache.documents import FileDocumentProvider
from ir_cache.models import InvalidOutput, RetryExhausted
from ir_cache.trace import Trace
from tests.helpers import ScriptedTransport, completion


class RISEAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.documents = FileDocumentProvider(self.root, {"d1": "corpus/source/doc.txt"})
        self.reads = 0

    def tearDown(self):
        self.temp.cleanup()

    def tools(self, workspace, trace):
        def search(args):
            (workspace / "source").mkdir(exist_ok=True)
            (workspace / "source/doc.txt").write_text("The answer is 42.")
            return 'source/doc.txt: The answer is 42.'

        def read(args):
            self.reads += 1
            return (workspace / args["file_path"]).read_text()

        functions = {"search": search, "read": read}
        specs = [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}} for name in functions]
        return functions, specs, "Use the original tools. When confident, output the original format."

    def backend(self, transport, **config):
        return RISEBackend(transport.client(), RISEConfig("unused", "unused", **config), self.documents, tools_factory=self.tools)

    def test_final_support_paths_map_to_original_ids_in_same_round(self):
        transport = ScriptedTransport([
            completion(calls=[("search", {"queries": ["answer"]})]),
            completion(calls=[("read", {"file_path": "source/doc.txt"})]),
            completion({"answer": "42", "evidence": ["source/doc.txt"]}),
        ])
        result = self.backend(transport).answer("question", trace=Trace(self.root / "run"))
        self.assertEqual(result.evidence, ("d1",))
        self.assertEqual(result.metadata["iterations"], 3)
        self.assertEqual(len(transport.chats), 3)
        self.assertEqual(self.reads, 1)

    def test_invalid_evidence_retries_only_final_round(self):
        transport = ScriptedTransport([
            completion(calls=[("search", {"queries": ["answer"]})]),
            completion({"answer": "42", "evidence": ["not_retrieved.txt"]}),
            completion({"answer": "42", "evidence": ["source/doc.txt"]}),
        ])
        result = self.backend(transport).answer("question", trace=Trace(self.root / "run"))
        self.assertEqual(result.metadata["iterations"], 2)
        self.assertEqual(transport.chats[1], transport.chats[2])

    def test_prose_wrapped_final_keeps_original_answer_and_validates_evidence(self):
        response = completion({"answer": "42", "evidence": ["source/doc.txt"]})
        response["choices"][0]["message"]["content"] = "I have enough evidence.\n" + response["choices"][0]["message"]["content"]
        transport = ScriptedTransport([
            completion(calls=[("search", {"queries": ["answer"]})]), response,
        ])
        result = self.backend(transport).answer("question", trace=Trace(self.root / "run"))
        self.assertEqual((result.answer, result.evidence), ("42", ("d1",)))
        self.assertEqual(len(transport.chats), 2)

    def test_parser_does_not_repair_or_choose_between_objects(self):
        for content in (
            '{"answer":"42"}, "evidence":["source/doc.txt"]}',
            'Text {broken {"answer":"42", "evidence":["source/doc.txt"]}',
            '{"answer":"42"} {"answer":"43"}',
            '[{"answer":"42"}]',
        ):
            with self.subTest(content=content), self.assertRaises(InvalidOutput):
                final_answer_object({"content": content})

    def test_parser_skips_intact_configuration_example_in_prose(self):
        content = 'The config was `{"timeout": 30}`.\n{"answer":"42", "evidence":["doc"]}'
        self.assertEqual(final_answer_object({'content': content}),
                         {'answer': '42', 'evidence': ['doc']})

    def test_forced_final_uses_same_evidence_format(self):
        transport = ScriptedTransport([
            completion(calls=[("search", {"queries": ["answer"]})]),
            completion({"answer": "42", "evidence": ["source/doc.txt"]}),
        ])
        result = self.backend(transport, max_turns=1).answer("question", trace=Trace(self.root / "run"))
        self.assertTrue(result.metadata["forced_final"])
        self.assertNotIn("tools", transport.chats[-1])
        self.assertIn("evidence", transport.chats[-1]["messages"][-1]["content"])

    def test_default_budget_forces_answer_on_turn_101(self):
        transport = ScriptedTransport([
            *[completion(calls=[("search", {"queries": ["answer"]})]) for _ in range(100)],
            completion({"answer": "42", "evidence": ["source/doc.txt"]}),
        ])
        result = self.backend(transport).answer("question", trace=Trace(self.root / "run"))
        self.assertEqual(result.metadata["iterations"], 101)
        self.assertTrue(result.metadata["forced_final"])
        self.assertEqual(len(transport.chats), 101)
        self.assertTrue(all("tools" in p for p in transport.chats[:100]))
        self.assertNotIn("tools", transport.chats[100])
        self.assertEqual(result.evidence, ("d1",))

    def test_no_evidence_does_not_become_successful_rag_answer(self):
        transport = ScriptedTransport([completion({"answer": "42", "evidence": []})] * 4)
        with self.assertRaises(RetryExhausted):
            self.backend(transport).answer("question", trace=Trace(self.root / "run"))

    def test_null_final_retries_then_saves_nonempty_answer_and_evidence(self):
        transport = ScriptedTransport([
            completion(calls=[("search", {"queries": ["answer"]})]),
            completion({"answer": None, "evidence": []}),
            completion({"answer": "The document gives 42; it does not specify the requested interval.",
                        "evidence": ["source/doc.txt"]}),
        ])
        result = self.backend(transport, max_turns=1).answer("question", trace=Trace(self.root / "run"))
        self.assertEqual(result.evidence, ("d1",))
        self.assertTrue(result.metadata["forced_final"])
        self.assertEqual(transport.chats[1], transport.chats[2])
