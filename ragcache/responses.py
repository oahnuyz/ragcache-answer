"""Responses wire format shared by paging, compaction, and the RISE tool loop."""
from __future__ import annotations

import json
from .models import InvalidOutput


def read_completed(stream):
    """Use the final full response once, never concatenate partial deltas twice."""
    fields = []
    for raw in stream:
        line = raw.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            fields.append(line[5:].lstrip())
        if line or not fields:
            continue
        data = b"\n".join(fields)
        fields.clear()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if not isinstance(event, dict):
            raise InvalidOutput("Invalid stream event")
        kind = event.get("type")
        if kind == "response.completed" and isinstance(event.get("response"), dict):
            return event["response"]
        if kind in ("response.failed", "response.incomplete", "error"):
            raise InvalidOutput("Unsuccessful Responses stream: " + kind)
    raise InvalidOutput("Missing response.completed")


def payload(config, messages, tools, stage):
    instructions = None
    items = []
    for msg in messages:
        role = msg["role"]
        if role == "system":
            if instructions is not None:
                raise ValueError("Only one system instruction is allowed")
            instructions = msg["content"]
        elif role in ("user", "assistant"):
            if msg.get("content"):
                items.append(dict(role=role, content=msg["content"]))
            for call in msg.get("tool_calls", []):
                fn = call["function"]
                items.append(dict(type="function_call", call_id=call["id"],
                                  name=fn["name"], arguments=fn["arguments"]))
        elif role == "tool":
            items.append(dict(type="function_call_output", call_id=msg["tool_call_id"],
                              output=msg["content"]))
        else:
            raise ValueError("Unsupported message role")
    body = dict(model=config.chat_model, store=False, stream=True,
                instructions=instructions or "", input=items)
    if config.reasoning_effort:
        body["reasoning"] = {"effort": config.reasoning_effort}
    if stage == "cache_llm":
        body.update(tools=[dict(type="function", **t["function"]) for t in tools],
                    tool_choice="required", parallel_tool_calls=False)
    else:
        body["max_output_tokens"] = config.max_tokens
        if tools:
            body["tools"] = [dict(type="function", name=fn["name"],
                                  description=fn.get("description", ""),
                                  parameters=fn["parameters"], strict=False)
                             for fn in (t["function"] for t in tools)]
            body["tool_choice"] = "auto"
    return body


def message(config, response, tools):
    if not isinstance(response, dict) or response.get("status") != "completed":
        raise InvalidOutput("Incomplete Responses result")
    if response.get("model") != (config.expected_chat_response_model or config.chat_model):
        raise ValueError("Unexpected Responses model")
    if config.reasoning_effort and (response.get("reasoning") or {}).get("effort") != config.reasoning_effort:
        raise ValueError("Unexpected reasoning effort")
    usage = response.get("usage") or {}
    n, m, total = (usage.get(k) for k in ("input_tokens", "output_tokens", "total_tokens"))
    if not all(type(i) is int and i >= 0 for i in (n, m, total)) or not n or total != n + m:
        raise InvalidOutput("Missing or inconsistent token usage")
    if not isinstance(response.get("output"), list):
        raise InvalidOutput("Missing response output")
    text, calls = [], []
    for item in response["output"]:
        if not isinstance(item, dict):
            raise InvalidOutput("Invalid output item")
        kind = item.get("type")
        if kind == "message":
            for part in item.get("content") or []:
                if not isinstance(part, dict) or part.get("type") != "output_text" or not isinstance(part.get("text"), str):
                    raise InvalidOutput("Invalid response content")
                text.append(part["text"])
        elif kind == "function_call":
            if not tools or not all(isinstance(item.get(k), str) and item[k]
                                    for k in ("call_id", "name", "arguments")):
                raise InvalidOutput("Invalid function call")
            calls.append(dict(type="function", id=item["call_id"],
                              function=dict(name=item["name"], arguments=item["arguments"])))
        elif kind != "reasoning":
            raise InvalidOutput("Unexpected response item")
    if not calls and not "".join(text).strip():
        raise InvalidOutput("Empty response")
    result = dict(role="assistant", content="".join(text))
    if calls:
        result["tool_calls"] = calls
    return result
