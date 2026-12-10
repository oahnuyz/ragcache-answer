"""Select one historical answer from a fixed, paginated candidate ranking."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json

from .models import InvalidOutput, ModelClient, unique_ids
from .prompts import CACHE_SYSTEM, LAST_PAGE, PROMPT_VERSION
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


class CacheAgent:
    prompt_version = PROMPT_VERSION
    system_prompt = CACHE_SYSTEM
    last_page_instruction = LAST_PAGE
    read_tool = {"type": "function", "function": {
        "name": "read_answer",
        "description": "Read stored answers in one batch. Include only unread displayed questions individually confirmed equivalent to the user's question. Call alone, never with another tool, and never with an empty list.",
        "parameters": {"type": "object", "properties": {
            "question_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "uniqueItems": True}},
            "required": ["question_ids"], "additionalProperties": False}}}
    next_tool = {"type": "function", "function": {
        "name": "next_page", "description": "View the next page of candidate question IDs and texts. Call alone when no displayed candidate is reusable yet.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}
    select_tool = {"type": "function", "function": {
        "name": "select_answer",
        "description": "Finish searching and reuse the stored answer of one previously read non-empty candidate question exactly as stored.",
        "parameters": {"type": "object", "properties": {"question_id": {"type": "string"}},
                       "required": ["question_id"], "additionalProperties": False}}}
    no_reusable_tool = {"type": "function", "function": {
        "name": "no_reusable_answer",
        "description": "Finish searching on the last available page when no displayed candidate has a reusable stored answer.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}

    def __init__(self, client: ModelClient, page_size: int = 10):
        self.client = client
        self.page_size = page_size

    def run(self, question: str, candidates: list[CacheEntry], trace: Trace) -> CacheOutcome:
        state = trace.load("cache_state")
        if state is None:
            state = {
                "question": question,
                "candidates": [{**asdict(entry), "display_id": str(rank)}
                               for rank, entry in enumerate(candidates, start=1)],
                "shown": 0, "pages": 0, "read_question_ids": [], "messages": [],
                "pending": [], "next_tool": 0,
            }
            if not candidates:
                state["outcome"] = asdict(CacheOutcome(None, (), 0, "empty_candidates"))
            else:
                page = self._next_page(state)
                state["messages"] = [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": json.dumps({"question": question, **page}, ensure_ascii=False)},
                ]
            trace.save("cache_state", state)
        if state["question"] != question:
            raise ValueError("Cache conversation belongs to a different question")
        if state["messages"] and state["messages"][0]["content"] != self.system_prompt:
            raise ValueError("Cache conversation belongs to a different prompt")

        while "outcome" not in state:
            # A resumed process finishes only the pending, uncommitted tools.
            while state["next_tool"] < len(state["pending"]):
                call = state["pending"][state["next_tool"]]
                with trace.span("cache_tool", tool=call["name"]):
                    if call["name"] == "next_page":
                        output = self._next_page(state)
                    else:
                        output = self._read(state, call["args"]["question_ids"])
                state["messages"].append({"role": "tool", "tool_call_id": call["id"],
                                          "content": json.dumps(output, ensure_ascii=False)})
                state["next_tool"] += 1
                trace.emit("tool", stage="cache", call=call, output=output)
                trace.save("cache_state", state)

            specs = self._tools(state)
            message, decision = self.client.chat(
                state["messages"], specs, lambda m: self._validate(m, state),
                trace=trace, stage="cache_llm", retries=3,
            )
            state["messages"].append(message)
            if decision["kind"] == "tools":
                state.update(pending=decision["calls"], next_tool=0)
            else:
                state["outcome"] = asdict(CacheOutcome(decision["answer"], tuple(decision["evidence"]), state["pages"], decision["terminal"],
                                                       tuple(decision.get("helpful_history_question_ids", []))))
            trace.save("cache_state", state)
        outcome = state["outcome"]
        terminal = outcome.get("terminal")
        if terminal is None:
            # Older agent checkpoints retain the validated final tool message.
            terminal = (state["messages"][-1]["tool_calls"][0]["function"]["name"]
                        if state["candidates"] else "empty_candidates")
        if terminal not in ("select_answer", "no_reusable_answer", "empty_candidates"):
            raise ValueError("Cache checkpoint has no valid terminal decision")
        return CacheOutcome(outcome["answer"], tuple(outcome["evidence"]), outcome["pages_viewed"], terminal,
                            tuple(outcome.get("helpful_history_question_ids", [])))

    def _has_next(self, state: dict) -> bool:
        return state["shown"] < len(state["candidates"])

    def _next_page(self, state: dict) -> dict:
        start = state["shown"]
        stop = min(start + self.page_size, len(state["candidates"]))
        state["shown"] = stop
        state["pages"] += 1
        page = {"page": state["pages"], "questions": [
            {"id": display_id, "question": row["question"]}
            for display_id, row in self._displayed_entries(state, start).items()],
            "has_next": self._has_next(state)}
        if not self._has_next(state):
            page["instruction"] = self.last_page_instruction
        return page

    @staticmethod
    def _displayed_entries(state, start=0):
        # Older checkpoints already presented entry IDs to the model.
        return {row.get("display_id", row["id"]): row
                for row in state["candidates"][start:state["shown"]]}

    def _unread_ids(self, state: dict) -> set[str]:
        inspected = set(state.get("inspected_answer_ids", []))
        return {display_id for display_id, row in self._displayed_entries(state).items()
                if row["id"] not in inspected}

    def _tools(self, state: dict) -> list[dict]:
        tools = []
        has_next = self._has_next(state)
        if self._unread_ids(state):
            tools.append(self.read_tool)
        if has_next:
            tools.append(self.next_tool)
        if state["read_question_ids"]:
            tools.append(self.select_tool)
        if not has_next:
            tools.append(self.no_reusable_tool)
        return tools

    def _read(self, state: dict, question_ids: list[str]) -> dict:
        displayed = self._displayed_entries(state)
        answers = []
        available = []
        for question_id in question_ids:
            row = displayed[question_id]
            answer = row.get("answer")
            if isinstance(answer, str) and answer.strip():
                available.append(row["id"])
            else:
                answer = None
            answers.append({"question_id": question_id, "answer": answer})
        state["read_question_ids"].extend(available)
        state.setdefault("inspected_answer_ids", []).extend(displayed[i]["id"] for i in question_ids)
        return {"answers": answers}

    def _validate(self, message: dict, state: dict) -> dict:
        allowed = {tool["function"]["name"] for tool in self._tools(state)}
        calls = tool_calls(message, allowed)
        if len(calls) != 1:
            raise InvalidOutput("Call exactly one available tool at a time")
        name, args = calls[0]["name"], calls[0]["args"]
        if name == "read_answer":
            if set(args) != {"question_ids"}:
                raise InvalidOutput("read_answer takes only question_ids")
            unique_ids(args["question_ids"], self._unread_ids(state))
            return {"kind": "tools", "calls": calls}
        if name == "select_answer":
            if set(args) != {"question_id"}:
                raise InvalidOutput("select_answer takes only question_id")
            question_id = args["question_id"]
            row = self._displayed_entries(state).get(question_id) if isinstance(question_id, str) else None
            if row is None or row["id"] not in state["read_question_ids"]:
                raise InvalidOutput("Select only a non-empty stored answer you have read")
            return {"kind": "final", "terminal": name, "answer": row["answer"],
                    "evidence": list(row["evidence"]) if state["pages"] >= 2 else [],
                    "helpful_history_question_ids": [row["id"]]}
        if args:
            raise InvalidOutput(f"{name} takes no arguments")
        if name == "next_page":
            return {"kind": "tools", "calls": calls}
        return {"kind": "final", "terminal": name, "answer": None, "evidence": []}
