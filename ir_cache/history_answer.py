"""Select one historical answer from the frozen candidate ranking."""
from __future__ import annotations

from . import history_answer_prompt
from .agent import CacheAgent, tool_calls
from .models import InvalidOutput, unique_ids
from .trace import Trace


class HistoryAnswerAgent(CacheAgent):
    prompt_version = history_answer_prompt.PROMPT_VERSION
    system_prompt = history_answer_prompt.CACHE_SYSTEM
    last_page_instruction = history_answer_prompt.LAST_PAGE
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

    @staticmethod
    def _displayed_entries(state):
        return {row["id"]: row for row in state["candidates"][:state["shown"]]}

    def _unread_ids(self, state: dict) -> set[str]:
        return self._displayed_entries(state).keys() - set(state.get("inspected_answer_ids", []))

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

    def _read(self, state: dict, question_ids: list[str], trace: Trace) -> dict:
        displayed = self._displayed_entries(state)
        answers = []
        available = []
        for question_id in question_ids:
            answer = displayed[question_id].get("answer")
            if isinstance(answer, str) and answer.strip():
                available.append(question_id)
            else:
                answer = None
            answers.append({"question_id": question_id, "answer": answer})
        state["read_question_ids"].extend(available)
        state.setdefault("inspected_answer_ids", []).extend(question_ids)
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
            if not isinstance(question_id, str) or question_id not in state["read_question_ids"]:
                raise InvalidOutput("Select only a non-empty stored answer you have read")
            row = self._displayed_entries(state)[question_id]
            return {"kind": "final", "answer": row["answer"],
                    "evidence": list(row["evidence"]) if state["pages"] >= 2 else [],
                    "helpful_history_question_ids": [question_id]}
        if args:
            raise InvalidOutput(f"{name} takes no arguments")
        if name == "next_page":
            return {"kind": "tools", "calls": calls}
        return {"kind": "final", "answer": None, "evidence": []}
