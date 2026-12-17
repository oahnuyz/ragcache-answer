"""RISE-BM25 integration using the user's existing retrieval and tool code.

Only final output extraction, request retries/checkpoints and tracing are added.
BM25, accumulated workspaces, read limits and bash behavior stay in RISE.
The adapted loop allows 100 normal turns and forces a final answer on turn 101
if needed, with a one-hour wall limit, level0 history, and 32000 output tokens.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import types
from typing import Callable

from ..agent import tool_calls
from ..documents import FileDocumentProvider
from ..models import InvalidOutput, ModelClient, unique_ids
from ..prompts import RISE_FINAL_FORMAT, RISE_FORCE_FINAL
from ..trace import Trace
from ..types import RAGAnswer


USER_REPOSITORY = "https://github.com/oahnuyz/baseline_RISE-BM25"
REFERENCE_COMMIT = "26fecbc14774b88b8a8a8cff1170041b3f1da2e3"
FINAL_PARSER_VERSION = "single_complete_json_object_v1"


def final_answer_object(message: dict) -> dict:
    """Accept one intact JSON object, optionally preceded by prose or a fence.

    Scan complete objects in order, skipping quoted configuration examples that
    have no answer field. Never repair JSON or search inside a malformed object.
    A second object or trailing prose after an answer is ambiguous and fails.
    Evidence validation still happens against the retrieved workspace.
    """
    content = message.get("content")
    if not isinstance(content, str) or "{" not in content:
        raise InvalidOutput("Expected an answer/evidence JSON object")
    decoder = json.JSONDecoder()
    start = content.find("{")
    while start >= 0:
        try:
            data, end = decoder.raw_decode(content, start)
        except json.JSONDecodeError as exc:
            raise InvalidOutput("Expected one complete valid JSON object") from exc
        if "answer" in data:
            suffix = content[end:].strip()
            if suffix and not (suffix == "```" and content[:start].rstrip().endswith(("```json", "```"))):
                raise InvalidOutput("Unexpected content after final JSON object")
            return data
        start = content.find("{", end)
    raise InvalidOutput("No final answer JSON object found")


@dataclass(frozen=True)
class RISEConfig:
    repository: str
    index_directory: str
    rg_binary: str = "/usr/bin/rg"
    max_turns: int = 100  # Normal turns only; coerce_final adds at most one final turn.
    wall_clock_seconds: float = 3600.0
    coerce_final: bool = True


def clone_function(function, replacements: dict):
    """Override one native tool dependency without changing module globals."""
    cloned = types.FunctionType(function.__code__, {**function.__globals__, **replacements},
                                function.__name__, function.__defaults__, function.__closure__)
    cloned.__kwdefaults__ = function.__kwdefaults__
    return cloned


class LinuxSandbox:
    """The same bubblewrap mounts as adapters/experiment/runtime.py."""

    def __init__(self, workspace: Path, scratch: Path, rg_binary: str):
        self.workspace = workspace.resolve()
        self.scratch = scratch.resolve()
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.rg = Path(rg_binary).resolve()
        self.binary = shutil.which("bwrap")
        if not self.binary or not self.rg.is_file():
            raise RuntimeError("RISE requires the existing Linux bwrap and rg binaries")

    def popen(self, argv, *args, **kwargs):
        kwargs.pop("cwd", None)
        command = [self.binary, "--die-with-parent", "--unshare-all", "--clearenv", "--ro-bind", "/usr", "/usr"]
        for name in ("/bin", "/sbin", "/lib", "/lib64"):
            path = Path(name)
            if path.is_symlink():
                command += ["--symlink", str(path.readlink()), name]
            elif path.exists():
                command += ["--ro-bind", name, name]
        command += ["--proc", "/proc", "--dev", "/dev", "--dir", "/etc"]
        if Path("/etc/ld.so.cache").exists():
            command += ["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]
        command += ["--bind", str(self.scratch), "/tmp", "--ro-bind", str(self.workspace), str(self.workspace),
                    "--dir", "/tool-bin", "--ro-bind", str(self.rg), "/tool-bin/rg",
                    "--setenv", "PATH", "/tool-bin:/usr/bin:/bin", "--setenv", "HOME", "/tmp",
                    "--setenv", "TMPDIR", "/tmp", "--setenv", "LANG", "C.UTF-8",
                    "--chdir", str(self.workspace), "--", "/bin/bash", "-c", argv[2]]
        return subprocess.Popen(command, *args, **kwargs)


class RISEBackend:
    def __init__(self, client: ModelClient, config: RISEConfig,
                 documents: FileDocumentProvider, *, tools_factory: Callable | None = None):
        self.client = client
        self.config = config
        self.documents = documents
        self.path_map = {i: str(Path(path).relative_to("corpus")) for i, path in documents.paths.items()}
        self.path_to_id = {path: i for i, path in self.path_map.items()}
        self._tools_factory = tools_factory
        self._native = None
        self._source_hashes = {}

    def _native_tools(self, workspace: Path, trace: Trace):
        if sys.platform != "linux":
            raise RuntimeError("Run the native RISE backend in the existing Linux RISE environment")
        if self._native is None:
            source = Path(self.config.repository).resolve() / "src"
            sys.path.insert(0, str(source))
            retrieval = importlib.import_module("rise.retrieval")
            tools = importlib.import_module("rise.tools")
            prompts = importlib.import_module("rise.rise_agent")
            for module in (retrieval, tools, prompts):
                if not Path(module.__file__).resolve().is_relative_to(source):
                    raise RuntimeError("A different RISE source is already imported in this process")
            searcher, ids = retrieval.load_index(Path(self.config.index_directory))
            if set(ids) != set(self.path_map):
                raise ValueError("RISE index and document manifest have different document IDs")
            self._native = retrieval, tools, prompts, searcher, ids
        retrieval, tools, prompts, searcher, ids = self._native

        def retrieve(*args, **kwargs):
            with trace.span("rag_bm25"):
                hits = retrieval.retrieve(*args, **kwargs)
            trace.emit("rag_retrieval", query=args[2] if len(args) > 2 else kwargs.get("query"), hits=hits)
            return hits

        search_factory = clone_function(tools.make_bm25_search_tool, {"retrieve": retrieve})
        search = search_factory(searcher=searcher, doc_ids=ids, docid_to_relpath=self.path_map,
                                bc_plus_docs_root=self.documents.root / "corpus", working_dir=workspace,
                                k=1000, top_n_preview=10, snippet_chars=100)
        sandbox = LinuxSandbox(workspace, workspace.parent / "rise_scratch", self.config.rg_binary)
        proxy = types.SimpleNamespace(**vars(subprocess))
        proxy.Popen = sandbox.popen
        bash_factory = clone_function(tools.make_bash_tool, {"subprocess": proxy})
        functions = {"search": search, "read": tools.make_read_tool(workspace, default_limit=2000),
                     "bash": bash_factory(workspace, truncate_chars=4000, enable_sandbox=False)}
        specs = [tools.bm25_search_tool_spec(), tools.bash_tool_spec(), tools.read_tool_spec()]
        root = Path(self.config.repository)
        hashes = {path: hashlib.sha256((root / path).read_bytes()).hexdigest()
                  for path in ("src/rise/retrieval.py", "src/rise/tools.py", "src/rise/rise_agent.py")}
        self._source_hashes = hashes
        trace.emit("rise_provenance", repository=USER_REPOSITORY, reference_commit=REFERENCE_COMMIT,
                   source_hashes=hashes, config=asdict(self.config),
                   overrides=["JSON answer and supporting paths", "three retries at last valid model round",
                              "RAGCache trace/checkpoints", "configured reasoning effort"])
        return functions, specs, prompts.RISE_SYSTEM_PROMPT

    def answer(self, question: str, *, trace: Trace) -> RAGAnswer:
        if trace.directory is None:
            raise ValueError("RISE needs a run directory for its workspace and checkpoints")
        workspace = trace.directory / "rise_workspace"
        workspace.mkdir(exist_ok=True)
        state = trace.load("rag_state")
        if state and (state["question"] != question or state["configuration"] != asdict(self.config)):
            raise ValueError("RISE checkpoint belongs to a different question or configuration")
        if state and state.get("result"):
            result = state["result"]
            return RAGAnswer(result["answer"], tuple(result["evidence"]), result["metadata"])
        factory = self._tools_factory or self._native_tools
        functions, specs, original_prompt = factory(workspace, trace)
        if state and state["source_hashes"] != self._source_hashes:
            raise ValueError("RISE source changed since the checkpoint")
        prompt = original_prompt[:original_prompt.index("When confident,")] + RISE_FINAL_FORMAT
        state = state or {
            "question": question, "configuration": asdict(self.config), "iterations": 0,
            "source_hashes": self._source_hashes,
            "active_seconds": 0.0, "pending": [], "next_tool": 0, "forced": False,
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": "QUESTION:\n" + question}],
        }
        start = time.perf_counter()
        elapsed_before = state["active_seconds"]

        def checkpoint():
            state["active_seconds"] = elapsed_before + time.perf_counter() - start
            trace.save("rag_state", state)

        checkpoint()
        while True:
            while state["next_tool"] < len(state["pending"]):
                call = state["pending"][state["next_tool"]]
                with trace.span("rag_tool", tool=call["name"]):
                    try:
                        output = functions[call["name"]](call["args"])
                    except Exception as exc:
                        # Native RISE presents tool errors to the model as text.
                        output = f"Error: {type(exc).__name__}: {exc}"
                trace.emit("tool", stage="rag", call=call, output=output)
                state["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": output})
                state["next_tool"] += 1
                checkpoint()
            exhausted = (state["iterations"] >= self.config.max_turns or
                         state["active_seconds"] > self.config.wall_clock_seconds)
            if exhausted and not state["forced"]:
                if not self.config.coerce_final:
                    raise RuntimeError("RISE reached its original run limit without an answer")
                state["forced"] = True
                state["messages"].append({"role": "user", "content": RISE_FORCE_FINAL})
                checkpoint()
            allowed = set() if state["forced"] else set(functions)
            message, decision = self.client.chat(
                state["messages"], [] if state["forced"] else specs,
                lambda m: self._validate(m, allowed, workspace), trace=trace, stage="rag_llm",
            )
            state["iterations"] += 1
            state["messages"].append(message)
            if "calls" in decision:
                state.update(pending=decision["calls"], next_tool=0)
                checkpoint()
                continue
            metadata = {"iterations": state["iterations"], "forced_final": state["forced"],
                        "active_seconds": elapsed_before + time.perf_counter() - start}
            usage = trace.summary()["api"]["rag_llm"]
            metadata["total_tokens"] = None if usage["unknown_total_tokens_requests"] else usage["known_total_tokens"]
            metadata["usage"] = usage
            result = RAGAnswer(decision["answer"], tuple(decision["evidence"]), metadata)
            state["result"] = asdict(result)
            checkpoint()
            return result

    def _validate(self, message: dict, allowed: set[str], workspace: Path) -> dict:
        calls = tool_calls(message, allowed)
        if calls:
            return {"calls": calls}
        data = final_answer_object(message)
        if not isinstance(data, dict) or "answer" not in data:
            raise InvalidOutput("Expected answer/evidence object")
        if not isinstance(data["answer"], str) or not data["answer"].strip():
            raise InvalidOutput("RISE must provide a nonempty best-effort answer")
        paths = data.get("evidence")
        if not isinstance(paths, list) or not paths:
            raise InvalidOutput("RISE must identify supporting document paths")
        evidence = []
        for path in paths:
            if not isinstance(path, str):
                raise InvalidOutput("Evidence paths must be strings")
            target = (workspace / path).resolve()
            if not target.is_relative_to(workspace.resolve()) or not target.is_file():
                raise InvalidOutput("Evidence must exist in the retrieved workspace")
            relative = str(target.relative_to(workspace.resolve()))
            if relative not in self.path_to_id:
                raise InvalidOutput("Evidence path has no original document ID")
            evidence.append(self.path_to_id[relative])
        unique_ids(evidence, set(self.path_map))
        return {"answer": data["answer"], "evidence": evidence}
