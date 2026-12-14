"""Select one historical answer from a fixed, paginated candidate ranking."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

from .models import InvalidOutput, ModelClient
from .prompts import CACHE_SYSTEM, PROMPT_VERSION
from .trace import Trace
from .types import CacheEntry


def tool_calls(message: dict, allowed: set[str]) -> list[dict]:
    calls = message.get("tool_calls", [])
    if not isinstance(calls, list):
        raise InvalidOutput("tool_calls must be an array")
    parsed = []
    ids = set()
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("id"), str) or call["id"] in ids:
            raise InvalidOutput("Tool call IDs must be unique strings")
        function = call.get("function", {})
        if not isinstance(function, dict):
            raise InvalidOutput("Tool function must be an object")
        name = function.get("name")
        if name not in allowed:
            raise InvalidOutput("Tool is not currently available: " + str(name))
        try:
            args = json.loads(function.get("arguments", "{}"))
        except (json.JSONDecodeError, TypeError) as exc:
            raise InvalidOutput("Invalid tool arguments") from exc
        if not isinstance(args, dict):
            raise InvalidOutput("Tool arguments must be an object")
        parsed.append({"id": call["id"], "name": name, "args": args})
        ids.add(call["id"])
    return parsed


@dataclass
class CacheOutcome:
    answer: str | None
    evidence: tuple[str, ...]
    pages_viewed: int
    terminal: str
    helpful_history_question_ids: tuple[str, ...] = ()


SELECT = {
    "name": "select_question", "strict": True,
    "parameters": {"type": "object", "properties": {"question_id": {"type": "string"}},
                   "required": ["question_id"], "additionalProperties": False},
}


def page_input(query, questions):
    """Only local ranks and questions cross the model boundary."""
    return json.dumps({"query": query, "questions": [
        {"id": row["id"], "question": row["question"]} for row in questions
    ]}, ensure_ascii=False, separators=(",", ":"))


def responses_payload(query, questions, *, model, effort="xhigh"):
    return dict(model=model, reasoning=dict(effort=effort), store=False, stream=True,
                instructions=CACHE_SYSTEM,
                input=[dict(role="user", content=page_input(query, questions))],
                tools=[dict(type="function", **SELECT)], parallel_tool_calls=False,
                tool_choice="required")


def parse_selection(args, allowed):
    if not isinstance(args, dict) or set(args) != {"question_id"}:
        raise InvalidOutput("Expected a single question_id")
    key = args["question_id"]
    if not isinstance(key, str) or (key and key not in allowed):
        raise InvalidOutput("Expected a rank on this page or the empty string")
    return key


class CacheAgent:
    prompt_version = PROMPT_VERSION
    system_prompt = CACHE_SYSTEM

    def __init__(self, client: ModelClient, page_size: int = 30):
        self.client = client
        self.page_size = page_size

    def run(self, question: str, candidates: list[CacheEntry], trace: Trace) -> CacheOutcome:
        signature = hashlib.sha256(json.dumps([
            self.prompt_version, question, self.page_size, [asdict(c) for c in candidates]
        ], sort_keys=True).encode()).hexdigest()
        state = trace.load("cache_state") or {"signature": signature, "next": 0}
        if state.get("signature") != signature:
            raise ValueError("Cache checkpoint belongs to a different ranking or protocol")
        while "outcome" not in state:
            start = state["next"]
            if start >= len(candidates):
                state["outcome"] = asdict(CacheOutcome(None, (), 0, "empty_candidates"))
            else:
                stop = min(start + self.page_size, len(candidates))
                page = start // self.page_size + 1
                rows = {str(i + 1): candidates[i] for i in range(start, stop)}
                shown = [{"id": key, "question": row.question} for key, row in rows.items()]
                messages = [{"role": "system", "content": self.system_prompt},
                            {"role": "user", "content": page_input(question, shown)}]

                def validate(message):
                    calls = tool_calls(message, {"select_question"})
                    if (len(calls) != 1 or not calls[0]["id"]
                            or str(message.get("content") or "").strip()):
                        raise InvalidOutput("Call select_question exactly once without other output")
                    key = parse_selection(calls[0]["args"], rows)
                    if key:
                        row = rows[key]
                        if (not isinstance(row.answer, str) or not row.answer.strip()
                                or row.answer == "deferred_independent_distractor"
                                or row.metadata.get("grade_status") == "pending"
                                or row.source == "deferred_independent_distractor"):
                            raise InvalidOutput("The selected answer is unavailable")
                    return key

                _, key = self.client.chat(messages, [{"type": "function", "function": SELECT}],
                                          validate, trace=trace, stage="cache_llm", retries=4)
                state["next"] = stop
                if key:
                    row = rows[key]
                    state["outcome"] = asdict(CacheOutcome(
                        row.answer, row.evidence if page > 1 else (), page, "select_question", (row.id,)))
                elif stop == len(candidates):
                    state["outcome"] = asdict(CacheOutcome(None, (), page, "no_reusable_answer"))
            trace.save("cache_state", state)
        out = state["outcome"]
        return CacheOutcome(out["answer"], tuple(out["evidence"]), out["pages_viewed"],
                            out["terminal"], tuple(out["helpful_history_question_ids"]))
