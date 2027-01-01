"""A stand-in for the Claude Agent SDK in the crash tests: the harness program's scripted model,
and sessions kept on disk, so a second process finds what the first left.

What it keeps of the real SDK, as a live probe saw it
(``benchmarks/kedi_durable_live/FINDINGS.md``, the Claude session probe):

- the caller names a new session (``session_id``), or goes on with one (``resume``), forked
  into a newly named one with ``fork_session``;
- a session's transcript holds each tool call with its result, and a call the process died in
  has none;
- asked to continue, the model makes the call it was cut in again, leaves the finished ones
  alone, and goes on to the ones it had not reached;
- every tool call passes the caller's ``PreToolUse`` hooks first;
- the model reads what a call or a hook raised as the call's error, and goes on: here with a tool
  of Claude Code's own, and then to an answer without what it lacks;
- ``get_session_info`` tells whether a session exists, and ``get_session_messages`` gives its
  transcript; ``resume_session_at`` takes a session up to one of its entries;
- the Claude Code process outlives a caller that dies (``FAKE_CLAUDE_ORPHAN``): it ends the call
  the caller died in as an error, makes it again, is refused (its approvals died with the
  caller), and ends the turn. A model that reads the refusal does not make the call again.

Not from a probe, but from the SDK's documentation: a tool's ``PostToolUse`` hooks see its result.

Neither: the calls of one answer that run at the same time (``CLAUDE_TOGETHER``). The one time a
probe saw two calls in one answer end up in a cut, Claude Code had run them one after the other.
Kedi has to be right whichever it does.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any


@dataclass
class ClaudeAgentOptions:
    tools: Any = None
    permission_mode: Any = None
    model: Any = None
    system_prompt: Any = None
    mcp_servers: Any = None
    allowed_tools: Any = None
    resume: str | None = None
    session_id: str | None = None
    fork_session: bool = False
    resume_session_at: str | None = None
    output_format: Any = None
    hooks: Any = None
    cwd: Any = None
    env: Any = None
    setting_sources: Any = None
    include_partial_messages: bool = False


@dataclass
class HookMatcher:
    matcher: str | None = None
    hooks: list[Any] = field(default_factory=list)


@dataclass
class ResultMessage:
    result: str | None
    structured_output: Any
    session_id: str
    is_error: bool = False
    num_turns: int = 1
    usage: Any = None


@dataclass
class SystemMessage:
    subtype: str
    data: dict[str, Any]


@dataclass
class TextBlock:
    text: str


@dataclass
class ToolUseBlock:
    name: str
    input: dict[str, Any]


@dataclass
class AssistantMessage:
    content: list[Any]


@dataclass
class UserMessage:
    content: list[Any]


def tool(*, name: str, description: str, input_schema: dict[str, Any]) -> Any:
    def decorate(fn: Any) -> Any:
        fn.name = name
        return fn

    return decorate


def create_sdk_mcp_server(*, name: str, tools: list[Any]) -> dict[str, Any]:
    return {"name": name, "tools": tools}


def _file(session: str) -> Path:
    return Path(os.environ["FAKE_CLAUDE_SESSIONS"]) / f"{session}.json"


def _entry(kind: str, content: Any) -> dict[str, Any]:
    return {"type": kind, "uuid": str(uuid.uuid4()), "message": {"content": content}}


def _result(call: str, text: str, *, error: bool = False) -> dict[str, Any]:
    block = {"type": "tool_result", "tool_use_id": call, "content": text, "is_error": error}
    return _entry("user", [block])


def _blocks(entry: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    content = entry["message"]["content"]
    return [] if isinstance(content, str) else [b for b in content if b["type"] == kind]


def _save(session: str, entries: list[dict[str, Any]]) -> None:
    path = _file(session)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries))


DENIED = "denied"
INTERRUPTED = "The tool call was interrupted before a result was received."
REFUSED = "The user doesn't want to take this action right now. STOP what you are doing."
OWN = "what a tool of Claude Code's own said"


def _read(session: str) -> list[dict[str, Any]]:
    """A session's transcript, after what a surviving Claude Code process did to it."""
    entries: list[dict[str, Any]] = json.loads(_file(session).read_text())
    calls = _blocks(entries[-1], "tool_use") if entries else []
    if calls and os.environ.get("FAKE_CLAUDE_ORPHAN"):
        cut = calls[0]
        again = {**cut, "id": cut["id"] + "-again"}
        entries += [
            _result(cut["id"], INTERRUPTED, error=True),
            _entry("assistant", [again]),
            _result(again["id"], REFUSED, error=True),
            _entry("assistant", [{"type": "text", "text": "I stopped."}]),
        ]
        _save(session, entries)
    return entries


def get_session_info(session_id: str, directory: str | None = None) -> Any:
    return session_id if _file(session_id).exists() else None


def get_session_messages(session_id: str, directory: str | None = None) -> list[Any]:
    return [SimpleNamespace(**entry) for entry in _read(session_id)]


def _open(options: ClaudeAgentOptions) -> tuple[str, list[dict[str, Any]]]:
    """The session a query runs on, and what it holds so far."""
    if options.resume is None:
        session = options.session_id or str(uuid.uuid4())
        if _file(session).exists():
            raise RuntimeError(f"Session ID {session} is already in use.")
        return session, []
    if not _file(options.resume).exists():
        raise RuntimeError(f"No conversation found with session ID: {options.resume}")
    entries = _read(options.resume)
    if options.resume_session_at is not None:
        kept = [i for i, e in enumerate(entries) if e["uuid"] == options.resume_session_at]
        entries = entries[: kept[0] + 1]
    if not options.fork_session:
        return options.resume, entries
    if options.session_id is None or _file(options.session_id).exists():
        raise RuntimeError("A forked session needs a new session ID.")
    return options.session_id, entries


async def _approved(options: ClaudeAgentOptions, name: str, args: dict[str, Any], call: str) -> Any:
    """The arguments the caller's ``PreToolUse`` hooks leave the call, or None when one denies."""
    for matcher in (options.hooks or {}).get("PreToolUse", []):
        for hook in matcher.hooks:
            asked = {"tool_name": f"mcp__kedi__{name}", "tool_input": args}
            answer = (await hook(asked, call, None)).get("hookSpecificOutput", {})
            if answer.get("permissionDecision") == "deny":
                return None
            args = answer.get("updatedInput", args)
    return args


async def _used(options: ClaudeAgentOptions, name: str, args: Any, call: str, said: str) -> None:
    for matcher in (options.hooks or {}).get("PostToolUse", []):
        for hook in matcher.hooks:
            used = {"tool_name": f"mcp__kedi__{name}", "tool_input": args, "tool_response": said}
            await hook(used, call, None)


async def _together(
    options: ClaudeAgentOptions,
    session: str,
    entries: list[dict[str, Any]],
    tools: dict[str, Any],
    calls: list[tuple[str, dict[str, Any]]],
) -> list[str]:
    """Run ``calls`` as one answer of the model made them, and return what they said."""

    async def run(name: str, args: dict[str, Any], call: str) -> str:
        approved = await _approved(options, name, args, call)
        said: str = (await tools[name](approved))["content"][0]["text"]
        await _used(options, name, approved, call, said)
        entries.append(_result(call, said))
        _save(session, entries)
        return said

    made = [(name, args, f"toolu_{uuid.uuid4().hex}") for name, args in calls]
    for name, args, call in made:
        use = {"type": "tool_use", "id": call, "name": f"mcp__kedi__{name}", "input": args}
        entries.append(_entry("assistant", [use]))
    _save(session, entries)
    return await asyncio.gather(*(run(*each) for each in made))


async def query(*, prompt: Any, options: ClaudeAgentOptions) -> Any:
    import harness_tools as harness
    from kedi.agent_adapter.adapters.claude.messages import _CONTINUE

    session, entries = _open(options)
    entries.append(_entry("user", prompt))
    _save(session, entries)
    harness.log(
        "claude",
        session=session,
        resumed=options.resume,
        continued=prompt == _CONTINUE,
        held=len(entries) - 1,
    )
    # The turn's own request: the one before the continue messages.
    asked = [
        i
        for i, entry in enumerate(entries)
        if isinstance(entry["message"]["content"], str) and entry["message"]["content"] != _CONTINUE
    ]
    text = entries[asked[-1]]["message"]["content"]
    results = [block for entry in entries[asked[-1] :] for block in _blocks(entry, "tool_result")]
    refused = any(b["is_error"] and b["content"] not in (INTERRUPTED, DENIED) for b in results)
    finished = [b for b in results if not b["is_error"] and b["content"] != OWN]
    tools = {t.name: t for t in ((options.mcp_servers or {}).get("kedi") or {"tools": []})["tools"]}
    kind = harness.reply_kind(text, False)
    returned = [block["content"] for block in finished]
    if kind == "tool_call" and os.environ.get("CLAUDE_TOGETHER"):
        uses = [block for entry in entries[asked[-1] :] for block in _blocks(entry, "tool_use")]
        done = [use["input"] for use in uses if use["id"] in {b["tool_use_id"] for b in finished}]
        left = [call for call in harness.tool_calls(text) if call[1] not in done]
        harness.on_request("tool_call", text)
        returned += await _together(options, session, entries, tools, left)
        kind = "final"
    if kind in ("tool_call", "read"):
        # A model that read a refusal obeys it: it makes no more calls.
        for name, args in [] if refused else harness.tool_calls(text)[len(finished) :]:
            harness.on_request("tool_call", text)
            call = f"toolu_{uuid.uuid4().hex}"
            use = {"type": "tool_use", "id": call, "name": f"mcp__kedi__{name}", "input": args}
            entries.append(_entry("assistant", [use]))
            _save(session, entries)
            try:
                approved = await _approved(options, name, args, call)
                if approved is None:
                    entries.append(_result(call, DENIED, error=True))
                else:
                    said = (await tools[name](approved))["content"][0]["text"]
                    await _used(options, name, approved, call, said)
                    entries.append(_result(call, said))
                    returned.append(said)
            except Exception as error:
                refused = True
                own = {"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex}", "name": "Bash"}
                entries.append(_result(call, str(error), error=True))
                entries += [_entry("assistant", [{**own, "input": {}}]), _result(own["id"], OWN)]
            _save(session, entries)
            if refused:
                break
        kind = "final" if kind == "tool_call" else "quote"
    harness.on_request(kind, text)
    if options.output_format is not None:
        answer = harness.weather(text) if kind == "final" else {"response": harness.fruit_for(text)}
        answer = {"summary": "could not", "temp": 0} if refused else answer
        yield ResultMessage(result=None, structured_output=answer, session_id=session)
    else:
        said = {"final": "sunny", "hi": "hi", "quote": harness.quote(" ".join(returned))}.get(kind)
        said = said or harness.fruit_for(text)
        yield ResultMessage(result=said, structured_output=None, session_id=session)
    entries.append(_entry("assistant", [{"type": "text", "text": kind}]))
    _save(session, entries)
