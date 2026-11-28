"""Select one historical answer from the frozen candidate ranking."""
from __future__ import annotations

from . import history_answer_prompt
from .agent import CacheAgent, cache_answer_object, tool_calls
from .models import InvalidOutput, unique_ids
from .trace import Trace


def _selection_object(pairs):
    if len(pairs) != 1 or pairs[0][0] != "selected_question_id":
        raise InvalidOutput("Return exactly one selected_question_id field")
    return dict(pairs)


class HistoryAnswerAgent(CacheAgent):
    prompt_version = history_answer_prompt.PROMPT_VERSION
    system_prompt = history_answer_prompt.CACHE_SYSTEM
    last_page_instruction = history_answer_prompt.LAST_PAGE
    read_tool = {"type": "function", "function": {
        "name": "read_answer",
        "description": "Read stored answers in one batch. Include only displayed questions individually confirmed equivalent to the user's question.",
        "parameters": {"type": "object", "properties": {
            "question_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "uniqueItems": True}},
            "required": ["question_ids"], "additionalProperties": False}}}
    next_tool = {"type": "function", "function": {
        "name": "next_page", "description": "View the next page of candidate question IDs and texts.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}

    def _next_page(self, state: dict) -> dict:
        state["eligible_batch_ids"] = []
        return super()._next_page(state)

    @staticmethod
    def _displayed_entries(state):
        return {row["id"]: row for row in state["candidates"][:state["shown"]]}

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
        state["eligible_batch_ids"] = available
        state["read_question_ids"].extend(available)
        state.setdefault("inspected_answer_ids", []).extend(question_ids)
        return {"answers": answers}

    def _validate(self, message: dict, state: dict) -> dict:
        allowed = {"read_answer", "next_page"} if self._has_next(state) else {"read_answer"}
        calls = tool_calls(message, allowed)
        if calls:
            if len(calls) != 1:
                raise InvalidOutput("Inspect one batch of answers or one page at a time")
            call = calls[0]
            if call["name"] == "read_answer":
                if set(call["args"]) != {"question_ids"}:
                    raise InvalidOutput("read_answer takes only question_ids")
                unread = self._displayed_entries(state).keys() - set(state.get("inspected_answer_ids", []))
                unique_ids(call["args"]["question_ids"], unread)
            elif call["args"]:
                raise InvalidOutput("next_page takes no arguments")
            return {"kind": "tools", "calls": calls}

        data = cache_answer_object(message, ("selected_question_id",), object_pairs_hook=_selection_object)
        if not isinstance(data, dict):
            raise InvalidOutput("Expected a selection object")
        question_id = data["selected_question_id"]
        if question_id is None:
            return {"kind": "final", "answer": None, "evidence": []}
        if not isinstance(question_id, str) or question_id not in state["eligible_batch_ids"]:
            raise InvalidOutput("Select only a stored answer you have read and have not discarded")
        row = self._displayed_entries(state)[question_id]
        return {"kind": "final", "answer": row["answer"],
                "evidence": list(row["evidence"]) if state["pages"] >= 2 else [],
                "helpful_history_question_ids": [question_id]}
