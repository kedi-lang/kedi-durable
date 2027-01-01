"""A stand-in for ``codex app-server`` in the crash tests: Kedi's own client talks to it, in its
protocol, and the harness program's scripted model answers. Threads are kept on disk, so a second
process finds what the first left.

What it keeps of the real one, as live runs saw it (``benchmarks/kedi_durable_live/FINDINGS.md``,
the interrupted Codex turns):

- a thread holds the turns that finished and the one the process died in, with the calls it had
  made; the client names the thread, and the server the turns and the calls;
- asked to continue, the model makes the call it was cut in again, leaves the finished ones
  alone, and goes on to the ones it had not reached;
- unless it made them from one script (``CODEX_SCRIPT``): the script ends as "aborted by user",
  and the model knows of its calls only what the continue message says (``CODEX_SCRIPT=again``:
  it makes them all again);
- a call that fails is read by the model, which goes on, and answers without what it lacks;
- calls that one answer asks for ("Use note a, note b") are made at the same time, and those of
  them that had no answer when the turn was cut are made again;
- an interrupt ends a turn at once, also one that waits for a call's answer;
- a turn that meets the usage limit (``CODEX_LIMIT``: after its first call) ends as "failed", and
  stays in its thread, unless the client takes it out ("thread/revert").
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import uuid
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue
from threading import Lock, Thread
from types import SimpleNamespace
from typing import Any

DECLINED = {"decision": "decline"}
_saving = Lock()


class _Interrupted(Exception):
    """The client ended the turn."""


class _Limit(Exception):
    """The backend refuses the turn's next request."""


class AppServer:
    """The app server's process, as the client sees it."""

    def __init__(self, *_: Any, **__: Any) -> None:
        self._out: SimpleQueue[str | None] = SimpleQueue()
        self._answers: dict[str, Future[dict[str, Any]]] = {}
        self.stdin = SimpleNamespace(write=self._read, flush=lambda: None)
        self.stdout: Iterator[str] = iter(self._out.get, None)
        self.stderr: Iterator[str] = iter(())
        self.closed = False

    def poll(self) -> int | None:
        return 0 if self.closed else None

    def close(self) -> None:
        self.closed = True
        self._out.put(None)

    def _send(self, **message: Any) -> None:
        self._out.put(json.dumps(message))

    def _read(self, line: str) -> None:
        message = json.loads(line)
        if "method" not in message:
            self._answers.pop(message["id"]).set_result(message.get("result") or DECLINED)
        elif "id" in message:
            Thread(target=self._handle, args=(message,), daemon=True).start()

    def _ask(self, method: str, **params: Any) -> dict[str, Any]:
        asked = str(uuid.uuid4())
        answer = self._answers[asked] = Future()
        self._send(id=asked, method=method, params=params)
        return answer.result()

    def _interrupt(self) -> None:
        for answer in self._answers.values():
            answer.set_exception(_Interrupted())
        self._answers.clear()

    def _handle(self, message: dict[str, Any]) -> None:
        method, params = message["method"], message["params"]
        thread = params.get("threadId") or str(uuid.uuid4())
        if method == "thread/start":
            _save(thread, [])
        if method == "thread/delete":
            _file(thread).unlink()
        if method == "turn/start":
            return self._turn(message["id"], thread, params)
        if method == "turn/interrupt":
            self._interrupt()
        if method == "thread/revert":
            import harness_tools as harness

            kept = [turn["id"] for turn in _turns(thread)].index(params["beforeTurnId"])
            _save(thread, _turns(thread)[:kept])
            harness.log("codex_reverted")
        turns = _turns(thread)[::-1] if method == "thread/turns/list" else []
        self._send(id=message["id"], result={"thread": {"id": thread}, "data": turns})

    def _turn(self, request: int, thread: str, params: dict[str, Any]) -> None:
        import harness_tools as harness
        from kedi.agent_adapter.adapters.codex.adapter import _CONTINUE

        turns = _turns(thread)
        items: list[dict[str, Any]] = []
        turn = {"id": str(uuid.uuid4()), "status": "interrupted", "items": items}
        prompt = turn["prompt"] = params["input"][0]["text"]
        turns.append(turn)
        _save(thread, turns)
        self._send(id=request, result={"turn": turn})
        told = re.findall(r"^\d+\. \w+\((.*?)\) (finished|failed|was interrupted)", prompt, re.M)
        harness.log("codex", thread=thread, continued=prompt.startswith(_CONTINUE), told=told)
        about = {"threadId": thread, "turnId": turn["id"]}
        try:
            self._model(params, turns, about)
        except _Interrupted:
            harness.log("codex_interrupted")
        except _Limit:
            turn |= {"status": "failed", "error": {"message": "The usage limit has been reached"}}
            _save(thread, turns)
        self._send(method="turn/completed", params={"threadId": thread, "turn": turn})

    def _model(
        self, params: dict[str, Any], turns: list[dict[str, Any]], about: dict[str, str]
    ) -> None:
        """The calls the turn's model makes, and its answer."""
        import harness_tools as harness
        from kedi.agent_adapter.adapters.codex.adapter import _CONTINUE

        thread, turn, items = about["threadId"], turns[-1], turns[-1]["items"]
        # The turn's own request: the one before the continue messages.
        asked = [i for i, turn in enumerate(turns) if not turn["prompt"].startswith(_CONTINUE)][-1]
        text = turns[asked]["prompt"]
        answered = [i for t in turns[asked:] for i in t["items"] if i.get("said")]
        finished = [i["said"] for i in answered]
        if os.environ.get("CODEX_SCRIPT"):
            told = re.findall(r"finished\. What it returned:\n(.*)", turn["prompt"])
            finished = [] if os.environ["CODEX_SCRIPT"] == "again" else told
        lacks = False
        for command in text.split()[1:] if text.startswith("Run ") else []:  # Codex's own tool
            asked_for = {"itemId": str(uuid.uuid4()), "command": command}
            answer = self._ask("item/commandExecution/requestApproval", **about, **asked_for)
            if answer != DECLINED:
                harness.log("ran", command=command)
        kind = "hi" if text.startswith("Run ") else harness.reply_kind(text, False)

        def make(name: str, args: dict[str, Any]) -> bool:
            call = f"call_{uuid.uuid4()}"
            item = {"type": "dynamicToolCall", "id": call, "tool": name, "arguments": args}
            items.append(item)
            _save(thread, turns)
            made = {"callId": call, "tool": name, "arguments": args}
            answer = self._ask("item/tool/call", **about, **made)
            item["said"] = answer["contentItems"][0]["text"]
            finished.append(item["said"])
            _save(thread, turns)
            return answer["success"]

        if kind in ("tool_call", "read"):
            calls = harness.tool_calls(text)
            if text.startswith("Use "):
                harness.on_request("tool_call", text)
                left = [
                    c for c in calls if c not in [(i["tool"], i["arguments"]) for i in answered]
                ]
                with ThreadPoolExecutor(len(calls)) as pool:
                    lacks = not all(pool.map(lambda call: make(*call), left))
                calls = []
            for name, args in calls[len(finished) :]:
                harness.on_request("tool_call", text)
                if finished:
                    harness.crash_at("codex_between")
                    if os.environ.get("CODEX_LIMIT"):
                        raise _Limit
                lacks = not make(name, args) or lacks
            kind = "final" if kind == "tool_call" else "quote"
        harness.on_request(kind, text)
        if "outputSchema" in params:
            typed = harness.weather(text) if kind == "final" else {"response": "typed"}
            said = json.dumps({"summary": "could not", "temp": 0} if lacks else typed)
        else:
            said = {"final": "sunny", "hi": "hi", "quote": harness.quote(" ".join(finished))}.get(
                kind
            ) or harness.fruit_for(text)
        message = {"type": "agentMessage", "id": str(uuid.uuid4()), "text": said}
        items.append(message)
        turn["status"] = "completed"
        _save(thread, turns)
        if len(turns) == int(os.environ.get("CRASH_AT_TURN", 0)):
            harness.crash_at("codex_answered")
        self._send(method="item/completed", params={**about, "item": message})


def _file(thread: str) -> Path:
    return Path(os.environ["FAKE_CODEX_THREADS"]) / f"{thread}.json"


def _turns(thread: str) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = json.loads(_file(thread).read_text())
    return turns


def _save(thread: str, turns: list[dict[str, Any]]) -> None:
    _file(thread).parent.mkdir(parents=True, exist_ok=True)
    with _saving:
        _file(thread).write_text(json.dumps(turns))


def install(threads: Path) -> None:
    """Have Kedi's client start this instead of the Codex CLI."""
    from kedi.agent_adapter.adapters.codex import app_server

    def stop(self: Any) -> None:
        process, self._process, self._initialized = self._process, None, False
        if process is not None:
            process.close()

    os.environ["FAKE_CODEX_THREADS"] = str(threads)
    app_server.subprocess = SimpleNamespace(PIPE=subprocess.PIPE, Popen=AppServer)
    app_server.shutil = SimpleNamespace(which=lambda name: name)
    app_server.CodexAppServerClient._stop_process = stop  # type: ignore[method-assign]
