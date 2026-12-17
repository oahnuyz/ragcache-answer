"""Offline protocol checks for the default gateway and public counters."""
from io import BytesIO
import json
from unittest import TestCase

from ragcache.agent import SELECT, responses_payload, page_input
from ragcache.models import InvalidOutput, ModelClient, ModelConfig
from ragcache.prompts import CACHE_SYSTEM
from ragcache.responses import message, read_completed
from ragcache.trace import Trace


def response(*items):
    return dict(status="completed", model="gpt-6-sol", reasoning={"effort": "xhigh"},
                usage=dict(input_tokens=10, output_tokens=2, total_tokens=12), output=list(items))


class ResponsesTests(TestCase):
    def test_page_payload_and_call(self):
        rows = [dict(id="31", question="Where?")]
        msgs = [dict(role="system", content=CACHE_SYSTEM),
                dict(role="user", content=page_input("Which location?", rows))]
        tools = [dict(type="function", function=SELECT)]
        expected = responses_payload("Which location?", rows, model="gpt-6-sol")

        class Wire:
            def post(self, path, body):
                self.captured = (path, body)
                return response(dict(type="reasoning"),
                                dict(type="function_call", name="select_question", call_id="call1",
                                     arguments='{"question_id":"31"}'))

        trace, wire = Trace(), Wire()
        with trace.span("query_wall"):
            _, args = ModelClient(ModelConfig(), wire).chat(
                msgs, tools, lambda m: json.loads(m["tool_calls"][0]["function"]["arguments"]),
                trace=trace, stage="cache_llm")
        self.assertEqual(wire.captured, ("/v1/responses", expected))
        self.assertEqual(args, {"question_id": "31"})
        self.assertEqual(trace.summary()["end_to_end_tokens"], 12)
        self.assertGreaterEqual(trace.summary()["end_to_end_seconds"], 0)

    def test_compaction_stream(self):
        event = dict(type="response.completed", response=response(
            dict(type="message", content=[dict(type="output_text", text='{"equivalent_groups":[]}')])))
        stream = b'data: {"type":"response.output_text.delta","delta":"x"}\n\n'
        stream += b"data: " + json.dumps(event).encode() + b"\r\n\r\n"
        result = message(ModelConfig(), read_completed(BytesIO(stream)), [])
        self.assertEqual(json.loads(result["content"]), {"equivalent_groups": []})
        with self.assertRaises(InvalidOutput):
            read_completed(BytesIO(b'data: {"type":"response.incomplete"}\n\n'))

    def test_binding(self):
        valid = response(dict(type="message", content=[dict(type="output_text", text="A")]))
        for key, bad in (("status", "failed"), ("model", "other"), ("usage", {}),
                         ("reasoning", {"effort": "low"}), ("output", [])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                message(ModelConfig(), {**valid, key: bad}, [])

    def test_rag_function_history(self):
        messages = [dict(role="system", content="retrieve"),
                    dict(role="user", content="query"),
                    dict(role="assistant", content="", tool_calls=[dict(
                        id="s1", function=dict(name="search", arguments="{}"))]),
                    dict(role="tool", content="docs", tool_call_id="s1")]
        body = ModelClient(ModelConfig(), None).chat_payload(messages, [], "rag_llm")
        self.assertEqual(body["input"][-2]["type"], "function_call")
        self.assertEqual(body["input"][-1], dict(type="function_call_output", call_id="s1", output="docs"))
        self.assertNotIn("tools", body)
        self.assertEqual(body["max_output_tokens"], 32000)

    def test_successful_cost_excludes_retries_and_propagates_unknown(self):
        trace = Trace()
        for ok, usage in ((False, {"total_tokens": 26}), (True, {"prompt_tokens": 4}), (True, {})):
            i = trace.start_request("query_embedding", {}, "/embeddings")
            trace.emit("api_response", call_id=i, response=dict(usage=usage), seconds=0)
            trace.emit("api_decision", call_id=i, accepted=ok)
            self.assertEqual(trace.summary()["end_to_end_tokens"], None if not usage else 4 if ok else 0)
