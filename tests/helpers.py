from copy import deepcopy
import json
from threading import Lock

from ragcache.models import ModelClient, ModelConfig


def completion(value=None, *, calls=None, raw=None, finish=None):
    message = {"role": "assistant", "content": raw if raw is not None else json.dumps(value)}
    if calls:
        message["tool_calls"] = [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            for i, (name, args) in enumerate(calls)]
    return {"model": "test-chat", "choices": [{"message": message, "finish_reason": finish or ("tool_calls" if calls else "stop")}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}


def read_answers(*ids):
    return completion(calls=[("read_answer", {"question_ids": list(ids)})])


def select(question_id):
    return completion(calls=[("select_answer", {"question_id": question_id})])


def no_match():
    return completion(calls=[("no_reusable_answer", {})])


class ScriptedTransport:
    def __init__(self, replies=(), handler=None):
        self.replies = list(replies)
        self.handler = handler
        self.requests = []
        self.lock = Lock()

    def post(self, path, payload):
        with self.lock:
            self.requests.append((path, deepcopy(payload)))
        if "embedding" in path:
            return {"model": "test-embedding", "data": {"embedding": [1.0, 0.0]},
                    "usage": {"prompt_tokens": 3, "total_tokens": 3}}
        if self.handler:
            return self.handler(payload)
        with self.lock:
            response = self.replies.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response

    def client(self):
        return ModelClient(ModelConfig(retry_delay_seconds=0), self)

    @property
    def chats(self):
        return [payload for path, payload in self.requests if "embedding" not in path]
