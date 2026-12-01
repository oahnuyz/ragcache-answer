"""The cache conversation: fixed ranking, agentic paging, full evidence reads."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re

from .models import InvalidOutput, ModelClient, unique_ids
from .prompts import CACHE_SYSTEM, LAST_PAGE, PROMPT_VERSION
from .trace import Trace
from .types import CacheEntry, DocumentProvider


READ_TOOL = {"type": "function", "function": {
    "name": "read_evidence", "description": "Read in full the evidence for displayed cached questions that are semantically equivalent to the user's main question; if there are multiple questions whose evidence needs to be read, combine them into one request. The full text of previously read documents is not returned again.",
    "parameters": {"type": "object", "properties": {
        "question_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1}},
        "required": ["question_ids"], "additionalProperties": False}}}
NEXT_TOOL = {"type": "function", "function": {
    "name": "next_page", "description": "View the next page of candidate questions, which contains no evidence.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}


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
    helpful_history_question_ids: tuple[str, ...] = ()


def cache_answer_object(message: dict, fields=("answer", "evidence", "helpful_history_question_ids"),
                        *, object_pairs_hook=None):
    """Read a final Cache answer verbatim, allowing prose before a standalone JSON object."""
    content = message.get("content")
    if not isinstance(content, str):
        raise InvalidOutput("Missing Cache answer content")
    text = content.strip()
    if not text.startswith(("{", "[")):
        alternatives = "|".join(re.escape(key) for key in fields)
        start = re.search(r'^[ \t]*\{(?=\s*"(?:' + alternatives + r')"\s*:)', text, re.MULTILINE)
        if start is None:
            raise InvalidOutput("Missing standalone Cache answer JSON")
        prefix = text[:start.start()].rstrip()
        text = text[start.start():]
        fences = re.findall(r"^[ \t]*```[^\n]*", prefix, re.MULTILINE)
        if len(fences) % 2:
            opening = prefix.splitlines()[-1].strip().lower()
            body, _, closing = text.rpartition("\n")
            if opening not in ("```", "```json") or closing.strip() != "```":
                raise InvalidOutput("Incomplete or unexpected Cache answer fence")
            text = body
        # A prior answer or an open container could make the candidate an example
        # or a nested fragment. Leave such responses to the existing retry policy.
        if (re.search(r'"' + re.escape(fields[0]) + r'"\s*:', prefix)
                or prefix.count("{") != prefix.count("}")
                or prefix.count("[") != prefix.count("]")):
            raise InvalidOutput("Ambiguous text before Cache answer JSON")
    try:
        return json.loads(text, object_pairs_hook=object_pairs_hook)
    except json.JSONDecodeError as exc:
        raise InvalidOutput(f"Invalid Cache answer JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}") from exc


class CacheAgent:
    prompt_version = PROMPT_VERSION
    system_prompt = CACHE_SYSTEM
    last_page_instruction = LAST_PAGE
    read_tool = READ_TOOL
    next_tool = NEXT_TOOL

    def __init__(self, client: ModelClient, documents: DocumentProvider, page_size: int = 10):
        self.client = client
        self.documents = documents
        self.page_size = page_size

    def run(self, question: str, candidates: list[CacheEntry], trace: Trace) -> CacheOutcome:
        state = trace.load("cache_state")
        if state is None:
            state = {
                "question": question, "candidates": [asdict(e) for e in candidates],
                "shown": 0, "pages": 0, "seen_documents": [], "read_question_ids": [], "messages": [],
                "pending": [], "next_tool": 0,
            }
            if not candidates:
                state["outcome"] = asdict(CacheOutcome(None, (), 0))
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
                        output = self._read(state, call["args"]["question_ids"], trace)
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
            elif decision["answer"] is None and self._has_next(state):
                # A premature refusal cannot skip the remaining candidate pages.
                page = self._next_page(state)
                state["messages"].append({"role": "user", "content": json.dumps(page, ensure_ascii=False)})
                state.update(pending=[], next_tool=0)
                trace.emit("automatic_next_page", page=state["pages"])
            else:
                state["outcome"] = asdict(CacheOutcome(decision["answer"], tuple(decision["evidence"]), state["pages"],
                                                       tuple(decision.get("helpful_history_question_ids", []))))
            trace.save("cache_state", state)
        outcome = state["outcome"]
        return CacheOutcome(outcome["answer"], tuple(outcome["evidence"]), outcome["pages_viewed"],
                            tuple(outcome.get("helpful_history_question_ids", [])))

    def _tools(self, state: dict) -> list[dict]:
        return [self.read_tool] + ([self.next_tool] if self._has_next(state) else [])

    def _has_next(self, state: dict) -> bool:
        return state["shown"] < len(state["candidates"])

    def _next_page(self, state: dict) -> dict:
        start = state["shown"]
        stop = min(start + self.page_size, len(state["candidates"]))
        state["shown"] = stop
        state["pages"] += 1
        page = {"page": state["pages"], "questions": [
            {"id": row["id"], "question": row["question"]} for row in state["candidates"][start:stop]],
            "has_next": self._has_next(state)}
        if not self._has_next(state):
            page["instruction"] = self.last_page_instruction
        return page

    def _validate(self, message: dict, state: dict) -> dict:
        allowed = {"read_evidence"} | ({"next_page"} if self._has_next(state) else set())
        calls = tool_calls(message, allowed)
        if calls:
            if sum(c["name"] == "next_page" for c in calls) > 1:
                raise InvalidOutput("Read one new page before deciding whether to request another")
            shown_ids = {r["id"] for r in state["candidates"][:state["shown"]]}
            for call in calls:
                if call["name"] == "read_evidence":
                    unique_ids(call["args"].get("question_ids"), shown_ids)
                elif call["args"]:
                    raise InvalidOutput("next_page takes no arguments")
            return {"kind": "tools", "calls": calls}
        data = cache_answer_object(message)
        if not isinstance(data, dict) or "answer" not in data:
            raise InvalidOutput("Expected an answer object")
        answer = data["answer"]
        if answer is None:
            if "helpful_history_question_ids" in data:
                raise InvalidOutput("Do not attribute helpful IDs to an unsuccessful answer")
            return {"kind": "final", "answer": None, "evidence": []}
        if not isinstance(answer, str) or not answer.strip():
            raise InvalidOutput("answer must be nonempty text or null")
        if not state["seen_documents"]:
            raise InvalidOutput("Read supporting documents before answering")
        evidence = unique_ids(data.get("evidence", []), set(state["seen_documents"]),
                              allow_empty=state["pages"] < 2)
        helpful = unique_ids(data.get("helpful_history_question_ids"), set(state["read_question_ids"]), allow_empty=True)
        return {"kind": "final", "answer": answer, "evidence": evidence, "helpful_history_question_ids": helpful}

    def _read(self, state: dict, question_ids: list[str], trace: Trace) -> dict:
        lookup = {r["id"]: r for r in state["candidates"][:state["shown"]]}
        related: dict[str, list[dict]] = {}
        for question_id in question_ids:
            row = lookup[question_id]
            for doc_id in row["evidence"]:
                related.setdefault(doc_id, []).append({"id": question_id, "question": row["question"]})
        seen = set(state["seen_documents"])
        fresh_ids = [doc_id for doc_id in related if doc_id not in seen]
        with trace.span("cache_document_read"):
            documents = self.documents.read_many(fresh_ids)
        if len(documents) != len(fresh_ids) or {d.id for d in documents} != set(fresh_ids):
            raise ValueError("Document provider did not return every requested document")
        # Commit only after all requested documents have been read successfully.
        state["seen_documents"] = sorted(seen | set(fresh_ids))
        state["read_question_ids"] = sorted(set(state["read_question_ids"]) | set(question_ids))
        return {
            "documents": [{"id": d.id, "questions": related[d.id], "text": d.text} for d in documents],
            "already_read": [{"id": i, "questions": related[i]} for i in related if i in seen],
        }
