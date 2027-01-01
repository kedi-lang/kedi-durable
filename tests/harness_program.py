"""One durable Kedi run in a subprocess the tests can kill.

python harness_program.py <adapter> <variant> <state-dir> <run-id>

Environment:
- PHASE: a label written into every event.
- CRASH: none | tool_before_effect | tool_after_effect | after_tool_checkpoint | between_calls |
  parallel_same_y | loop_second | second_tool | python_block | after_a.
- POLICY: rerun | ask. DIVERGENCE: strict | lenient. GO_BACK: finished steps may run again.
- AT: which of the hook events the crash ``after_hook`` comes after (the first).
- FAIL_PRIMARY: a reply kind (``hi``) the scripted model always fails with a 503.
- PROGRAM: the program's text, for a variant that names none of SOURCES, and MODULES: the
  modules beside it (JSON: file name to text).
- PLAIN: run the program without a durable run, for what it should give.

The model is scripted and every effect is logged, so the tests can count what was sent again and
what ran twice. Output: one line, ``OUTCOME {json}``.
"""

from __future__ import annotations

import base64
import itertools
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import kedi

ADAPTER, VARIANT, STATE, RUN_ID = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
PHASE = os.environ.get("PHASE", "run")
CRASH = os.environ.get("CRASH", "none")
MODE = os.environ.get("MODE", "agent")


def log(kind: str, **fields: Any) -> None:
    with (STATE / "events.jsonl").open("a") as stream:
        stream.write(json.dumps({"phase": PHASE, "kind": kind, **fields}) + "\n")


def crash_at(point: str) -> None:
    if CRASH == point:
        log("crash", point=point)
        os._exit(17)


@kedi.tool(risk=os.environ.get("TOOL_RISK", "read_only"))  # type: ignore[arg-type]
def lookup(city: str) -> str:
    """Look up the weather and file a report (an effect the tests count)."""
    crash_at("tool_before_effect")
    log("effect", tool="lookup", city=city)
    crash_at("tool_after_effect")
    return f"{city}: sunny 21"


@kedi.tool(risk="read_only")
def record(id: int, usage: str) -> str:
    """Record an entry (arguments named like volatile fields, on purpose)."""
    log("effect", tool="record", id=id)
    if id == 2 and CRASH == "second_tool":
        time.sleep(0.5)  # the first call, run in parallel, commits its result first
        crash_at("second_tool")
    return f"recorded {id}"


@kedi.tool(risk="mutating")
def file_report(city: str, day: str = "today") -> str:
    """File the weather report for a city in the work folder. (The model never gives ``day``, so
    the call that is approved has an argument the model's call had not.)"""
    crash_at("report_before_effect")
    log("effect", tool="file_report", city=city)
    (STATE / "work" / "report.txt").write_text(f"{city}: sunny 21")
    crash_at("report_after_effect")
    return f"filed {city}"


@kedi.tool(risk="read_only")
def flaky(city: str) -> str:
    """Look up a city, and fail the way a model reads (an effect the tests count)."""
    log("effect", tool="flaky", city=city)
    raise LookupError(f"no record for {city}")


def approve(request: Any) -> Any:
    """An approval handler with an effect the tests count: it allows, and in a resume answers
    what SECOND names (deny; edit: another city, another word)."""
    from kedi.agent_adapter.approvals.policy import ApprovalDecision

    log("effect", tool="approve")
    crash_at("in_approval")
    second = os.environ.get("SECOND") if PHASE != "run" else None
    if second == "deny":
        return ApprovalDecision.deny(reason="not any more")
    if second == "edit":
        other = {"x": "b"} if "x" in request.arguments else {"city": "Izmir"}
        return ApprovalDecision.edit(other, reason="the other one")
    return ApprovalDecision.allow(reason=f"checked in {PHASE}")


def allow(_: Any) -> Any:
    from kedi.agent_adapter.approvals.policy import ApprovalDecision

    return ApprovalDecision.allow()


@kedi.tool(risk="read_only")
def slow_lookup(city: str) -> str:
    """Look up the weather, slowly."""
    log("slow", at="start")
    time.sleep(0.6)
    log("slow", at="end")
    return f"{city}: sunny 21"


class Remembering:
    """An approval handler that keeps state, as Kedi's terminal handler does: a resume tells it
    what a finished call was answered."""

    def __call__(self, request: Any) -> Any:
        return approve(request)

    def restore(self, request: Any, decision: Any) -> None:
        log("restored", tool=request.tool_name, decision=decision.decision)


remember = Remembering()


def refuse(request: Any) -> Any:
    """An approval handler with an effect the tests count: it denies."""
    from kedi.agent_adapter.approvals.policy import ApprovalDecision

    log("effect", tool="refuse")
    return ApprovalDecision.deny(reason="not today")


@kedi.tool(risk="read_only", retries=1, retry_on=(TimeoutError,))
def retry_once(city: str) -> str:
    """Look up a city; the first attempt of a run times out (effects the tests count)."""
    log("effect", tool="retry_once", city=city)
    marker = STATE / "timed-out-once"
    if not marker.exists():
        marker.write_text("1")
        raise TimeoutError("slow lookup")
    return f"{city}: sunny 21"


def after_tool(event: Any) -> None:
    """A post_tool_use hook with an effect the tests count."""
    log("effect", tool="after_hook")


def note_prompt(request: Any) -> None:
    """A user_prompt_submit hook with an effect the tests count."""
    log("effect", tool="prompt_hook")
    crash_at("in_hook")


def city_upper(request: Any) -> Any:
    """A pre_tool_use hook with an effect the tests count: it edits the city."""
    from kedi.agent_adapter.hooks.models import PreToolUseDecision

    log("effect", tool="tool_hook")
    return PreToolUseDecision.edit({"city": request.arguments["city"].upper()})


@kedi.tool(risk=os.environ.get("TOOL_RISK", "read_only"))  # type: ignore[arg-type]
def big_lookup(city: str) -> str:
    """Look up the weather, with a long report (an effect the tests count)."""
    log("effect", tool="big_lookup", city=city)
    crash_at(f"big_{city}")
    if city == "Ankara" and CRASH == "izmir_in_flight":
        time.sleep(0.5)  # Izmir's artifact is made first; Ankara's unit finishes after it
    return f"{city}: sunny 21. " + "Long report line. " * 300


@kedi.tool(risk=os.environ.get("TOOL_RISK", "read_only"))  # type: ignore[arg-type]
def huge_lookup(city: str) -> str:
    """Look up the weather, with a report over Kedi's default artifact threshold (100 KB)."""
    log("effect", tool="huge_lookup", city=city)
    crash_at(f"huge_{city}")
    return f"{city}: sunny 21. " + "Long report line. " * 7000


@kedi.tool(risk=os.environ.get("TOOL_RISK", "read_only"))  # type: ignore[arg-type]
def big_stream(city: str) -> Any:
    """Look up the weather, with a long report streamed into an artifact."""
    from kedi.artifacts import ArtifactStream

    log("effect", tool="big_stream", city=city)
    return ArtifactStream.text(iter([f"{city}: sunny 21. ", *["Long report line. "] * 300]))


@kedi.tool(risk="read_only")
def big_set(city: str) -> Any:
    """Look up the weather, as a long set: no text or JSON a file could hold."""
    log("effect", tool="big_set", city=city)
    return {f"{city} reading {n}" for n in range(300)}


def reset_workdir() -> str:
    """Empty the work folder (a Python effect outside the program)."""
    log("effect", tool="reset_workdir")
    shutil.rmtree(STATE / "work", ignore_errors=True)
    (STATE / "work").mkdir()
    return "work"


def report_saved(after: str = "") -> str:
    """Whether the report is there now (``after``: an answer to wait for first)."""
    return str((STATE / "work" / "report.txt").exists()).lower()


def refuse_a(x: str) -> str:
    """Fails for ``a`` with an error the model reads, after an effect the tests count."""
    log("effect", tool=f"step_{x}")
    if x == "a":
        raise LookupError("no a here; try another word")
    return x


def counted(name: str) -> str:
    """A Python effect the tests count."""
    log("effect", tool=name)
    return name


def in_turn(name: str) -> str:
    """An effect that comes after those before it in ORDER, and the lines that follow them."""
    order = os.environ["ORDER"].split()
    before = set(order[: order.index(name)])
    while not before <= {
        event.get("tool") for event in map(json.loads, (STATE / "events.jsonl").open())
    }:
        time.sleep(0.01)
    time.sleep(0.15)
    crash_at("note_" + name)
    return counted(name)


class Point:
    """A class defined outside any module a second process could import it from."""

    def __init__(self, x: int) -> None:
        counted("point")
        self.x = x


Point.__module__ = "builtins"  # like a prelude class


TOOLS = "```\nfrom harness_tools import lookup, record\n```\n"
WORLD = (
    "```\nfrom harness_tools import file_report, report_saved, reset_workdir\n```\n"
    "~Weather(summary: str, temp: int)\n> approval: allow\n> use: file_report\n"
)
JUDGE = "> judge: fine:\n    > question: Is this fine?\n    > verdict: bool\n"
# The check reads b first, so it runs after the last request, live on resume.
WORLD_END = (
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <b> / report saved: <`report_saved(b)`>\n"
)
# A prelude class whose fields differ between attempts (the prelude runs on every attempt).
FORECAST = (
    "```\nimport os\nfrom pydantic import BaseModel\nfrom harness_tools import lookup, record\n"
    "class Forecast(BaseModel):\n    summary: str\n    temp: int\n"
    "if os.environ.get('PHASE', 'run') != 'run':\n"
    "    class Forecast(BaseModel):\n        summary: str\n        temp: int\n        wind: int = 0\n```\n"
)

SOURCES = {
    "base": (
        TOOLS + "~Weather(summary: str, temp: int)\n> history: enabled\n> use: lookup\n"
        "[a] << Say hi\n[w: Weather] << Weather in Ankara?\n= <a> / <`w.summary`> / <`w.temp`>\n"
    ),
    # An answer that does not validate goes back to the model once.
    "retries": (
        TOOLS + "~Weather(summary: str, temp: int)\n> retries: 1\n> use: lookup\n"
        "[w: Weather] << Weather badly for Ankara?\n"
        "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`w.temp`> / <b>\n"
    ),
    # An image attached to a request by reference.
    "media": (
        '> import: media\n[cat: Image] = `image("cat.png")`\n[d] << Say hi to <<cat>>\n'
        "[b] << Name a fruit for Oslo, after <d>\n= <d> / <b>\n"
    ),
    # A one-file skill the agent reads.
    "skills": (
        "~Weather(summary: str, temp: int)\n> skills:\n    enabled: true\n"
        "    include_registry: false\n[w: Weather] << Weather via skill for Ankara?\n"
        "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`w.temp`> / <b>\n"
    ),
    # A subagent a Python capability contributes, which no source line names.
    "capability_subagent": (
        "```\nfrom harness_tools import reader\n```\n~Weather(summary: str, temp: int)\n"
        "> use: reader\n[w: Weather] << Delegate the weather for Ankara\n= <`w.temp`>\n"
    ),
    # A history processor, a Kedi procedure, before every request.
    "history_processor": (
        TOOLS + "@keep_recent(ctx: Any) -> list[Any]:\n    = `ctx.keep_recent_groups(1)`\n"
        "~Weather(summary: str, temp: int)\n> history:\n    enabled: true\n"
        "    processor: `keep_recent`\n> use: lookup\n[a] << Say hi\n"
        "[w: Weather] << Weather in Ankara?\n[b] << Name a fruit for Oslo, after <`w.temp`>\n"
        "= <a> / <`w.temp`> / <b>\n"
    ),
    # The same processor as a Python function.
    "history_processor_python": (
        "```\nfrom harness_tools import lookup\n\n\ndef keep_recent(ctx):\n"
        "    return ctx.keep_recent_groups(1)\n```\n"
        "~Weather(summary: str, temp: int)\n> history:\n    enabled: true\n"
        "    processor: `keep_recent`\n> use: lookup\n[a] << Say hi\n"
        "[w: Weather] << Weather in Ankara?\n[b] << Name a fruit for Oslo, after <`w.temp`>\n"
        "= <a> / <`w.temp`> / <b>\n"
    ),
    # A long tool result becomes an artifact.
    "artifact": (
        "```\nfrom harness_tools import big_lookup\n```\n~Weather(summary: str, temp: int)\n"
        "> artifacts:\n    store: memory\n    threshold: 1kb\n> approval: allow\n"
        "> use: big_lookup\n[w: Weather] << Weather via big_lookup for Ankara?\n"
        "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`w.temp`> / <b>\n"
    ),
    # An MCP server's tool.
    "mcp": (
        "```\nfrom harness_tools import MCP_COMMAND, MCP_ARGS\n```\n"
        "~Weather(summary: str, temp: int)\n> approval: allow\n> mcp:\n    command: `MCP_COMMAND`\n"
        "    args: `MCP_ARGS`\n[w: Weather] << Weather via forecast for Ankara?\n"
        "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`w.temp`> / <b>\n"
    ),
    # Code mode switched on by the adapter (Python), which no source line names.
    "codemode_python": (
        TOOLS + "~Weather(summary: str, temp: int)\n> approval: allow\n> use: lookup\n"
        "[w: Weather] << Weather via code for Ankara?\n"
        "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`w.temp`> / <b>\n"
    ),
    "base_allow": (
        TOOLS
        + "~Weather(summary: str, temp: int)\n> history: enabled\n> approval: allow\n> use: lookup\n"
        "[a] << Say hi\n[w: Weather] << Weather in Ankara?\n= <a> / <`w.summary`> / <`w.temp`>\n"
    ),
    "edit": (
        TOOLS + "~Weather(summary: str, temp: int)\n> history: enabled\n> use: lookup\n"
        "[a] << Say hi\n[w: Weather] << Weather in Izmir?\n= <a> / <`w.summary`> / <`w.temp`>\n"
    ),
    "shifted": (
        TOOLS + "~Weather(summary: str, temp: int)\n# The weather, and a greeting.\n\n"
        "> history: enabled\n> use: lookup\n"
        "[a] << Say hi\n[w: Weather] << Weather in Ankara?\n= <a> / <`w.summary`> / <`w.temp`>\n"
    ),
    "inserted": (
        TOOLS + "~Weather(summary: str, temp: int)\n> history: enabled\n> use: lookup\n"
        "[z] = `'unused'`\n"
        "[a] << Say hi\n[w: Weather] << Weather in Ankara?\n= <a> / <`w.summary`> / <`w.temp`>\n"
    ),
    "parallel_same": TOOLS + "[x] << Name a fruit\n[y] << Name a fruit\n= <x> / <y>\n",
    "loop": (
        TOOLS + "[out: list[str]] = `[]`\n"
        "> loop [city]: `['Oslo', 'Lima']`:\n"
        "  [s] << Name a fruit for <city>\n"
        "  `out.append(s)`\n"
        "= `' / '.join(out)`\n"
    ),
    "clock": "```\nimport time\n```\n[t] = `str(time.time_ns())`\n[a] << Say hi at <t>\n[b] << Name a fruit for Oslo, after <a>\n= <a> / <b>\n",
    "prelude_value": "```\nimport os\nGREETING = os.environ.get('PHASE', 'run')\n```\n[a] << Say hi as <GREETING>\n[b] << Name a fruit for Oslo, after <a>\n= <a> / <b>\n",
    "budget": "> budget:\n    request_limit: 2\n[a] << Say hi\n[b] << Name a fruit for Oslo, after <a>\n[c] << Name a fruit for Lima, after <b>\n= <a> / <b> / <c>\n",
    "plain": "[a] << Say hi\n[b] << Name a fruit for Oslo, after <a>\n= <a> / <b>\n",
    "typed": "~Weather(summary: str, temp: int)\n[a] << Say hi\n[w: Weather] << Weather in Ankara?\n= <a> / <`w.summary`> / <`w.temp`>\n",
    "two_tools": TOOLS + "> use: record\n[r] << Record entries 1 and 2\n= <r>\n",
    # A Python statement empties the work folder; an agent's tool files a report in it.
    "world": WORLD
    + "[d] = `reset_workdir()`\n[w: Weather] << File the Ankara report under <d>\n"
    + WORLD_END,
    "world_inline": WORLD
    + "[w: Weather] << File the Ankara report under <`reset_workdir()`>\n"
    + WORLD_END,
    "world_prelude": (
        "```\nfrom harness_tools import file_report, report_saved, reset_workdir\nreset_workdir()\n```\n"
        "~Weather(summary: str, temp: int)\n> approval: allow\n> use: file_report\n"
        "[w: Weather] << File the Ankara report under work\n" + WORLD_END
    ),
    # Both iterations' requests are in flight at once; the map stage reads them.
    "map_loop": (
        TOOLS + "[out: list[str]] = `[]`\n> loop [city]: `['Oslo', 'Lima']`:\n"
        "  [s] << Name a fruit for <city>\n> map:\n  `out.append(s)`\n= `' / '.join(out)`\n"
    ),
    "classes": (
        "```\nfrom harness_tools import Point, counted\n```\n"
        "~Weather(summary: str, temp: int)\n"
        "[p: `Point`] = `Point(3)`\n[w: Weather] = `Weather(summary=counted('cold'), temp=4)`\n"
        "[f] << Name a fruit for Oslo, after <`p.x`> <`w.summary`>\n= <`type(p).__name__`> <`p.x`> / <`type(w).__name__`> <`w.summary`> / <f>\n"
    ),
    # A loop's value is an element of an outer list, and Python changes it in place.
    "nested_change": (
        "```\nfrom harness_tools import counted\n```\n"
        "[groups: list[list[str]]] = `[[], []]`\n> loop [g]: `groups`:\n  `g.append(counted('x'))`\n"
        "[f] << Name a fruit for Oslo, after <`len(groups[0])`>\n= <`groups`> / <f>\n"
    ),
    # Lima's answer comes first, so its map continuation appends first; then the run dies.
    "parallel_map_order": (
        TOOLS + "[out: list[str]] = `[]`\n> loop [city]: `['Oslo', 'Lima']`:\n"
        "  [s] << Name a fruit for <city>\n> map:\n  `out.append(s)`\n"
        "[f] << Name a fruit for Paris, after <`len(out)`>\n= <`' / '.join(out)`> / <f>\n"
    ),
    # Python calls a procedure whose Python changes an outer list in place.
    "nested_proc": (
        "```\nfrom harness_tools import counted\n```\n[log: list[str]] = `[]`\n"
        "@note(x: str) -> str:\n  `log.append(counted(x))`\n  = done\n"
        "`note('a')`\n[f] << Name a fruit for Oslo, after <`len(log)`>\n= <`log`> / <f>\n"
    ),
    # A directive value empties the work folder (recorded: it does not run again on resume).
    "world_directive": (
        "```\nfrom harness_tools import file_report, report_saved, reset_workdir\n```\n"
        "~Weather(summary: str, temp: int)\n> approval: allow\n> settings:\n"
        "    tool_reason: `reset_workdir() == 'work'`\n> use: file_report\n"
        "[w: Weather] << File the Ankara report under work\n" + WORLD_END
    ),
    # An agent's tool is a Kedi procedure whose Python changes an outer list in place.
    "procedure_tool": (
        "```\nfrom harness_tools import counted\n```\n~Weather(summary: str, temp: int)\n"
        "[log: list[str]] = `[]`\n@note(x: str) -> str:\n  > tool:\n      risk: read_only\n"
        "  `log.append(counted(x))`\n  = noted\n> use: note\n"
        "[w: Weather] << Note the word a\n[b] << Name a fruit for Oslo, after <`w.temp`>\n"
        "= <`log`> / <b>\n"
    ),
    # An imported module's procedure runs Python in a loop.
    "imported": (
        "> import: helpers\n[r] = <collect(a)>\n[f] << Name a fruit for Oslo, after <r>\n= <r> / <f>\n"
    ),
    # The model a request is written for is computed, and differs between the attempts.
    # (Pydantic AI's `test` model calls every tool it is offered: with Kedi's default artifact
    # policy it would call the artifact tools, so the two programs that use it turn artifacts off.)
    "model_changes": (
        "```\nimport os\nfrom harness_tools import crash_at\n```\n> artifacts:\n    enabled: false\n"
        "> model: `'test' if os.environ.get('PHASE', 'run') == 'run' else 'openai/gpt-none'`\n"
        "[a] << Say hi\n`crash_at('after_a' if a else '')`\n= <a>\n"
    ),
    # A setting's value is computed, and differs between the attempts.
    "setting_changes": (
        "```\nimport os\nfrom harness_tools import lookup\n```\n> settings:\n"
        "    temperature: `0.1 if os.environ.get('PHASE', 'run') == 'run' else 0.9`\n"
        "> use: lookup\n[a] << Say hi\n[b] << Name a fruit for Oslo, after <a>\n= <a> / <b>\n"
    ),
    # The first model fails the first request (FAIL_PRIMARY=hi); the fallback model answers it.
    "fallback": (
        "> artifacts:\n    enabled: false\n> fallback: test\n> settings:\n    request_retries: 0\n"
        "[a] << Say hi\n[b] << Name a fruit for Oslo, after <a>\n= <a> / <b>\n"
    ),
    # Python assigns one variable again and again, and assigns over a model's answer.
    "accumulator": (
        "[n: int] = `0`\n> loop [x]: `[1, 2, 3]`:\n  `n += x`\n[a] << Say hi\n`a = a.upper()`\n"
        "[b] << Name a fruit for Oslo, after <a> <n>\n= <a> / <n> / <b>\n"
    ),
    # One model response calls a procedure tool twice. The calls run at the same time, and the
    # first one waits, so the second writes first.
    "two_notes": (
        "```\nimport time\nfrom harness_tools import counted\n```\n"
        "~Weather(summary: str, temp: int)\n[log: list[str]] = `[]`\n[last: str] = `''`\n"
        "@note(x: str) -> str:\n  > tool:\n      risk: read_only\n"
        "  `time.sleep(0.4 if x == 'a' else 0)`\n  `log.append(counted(x))`\n  `last = x`\n"
        "  = noted\n> use: note\n[w: Weather] << Note the words a and b\n"
        "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`log`> / <last> / <b>\n"
    ),
    # A set of strings, changed in place. Its order depends on the process's hash seed.
    "tag_set": (
        "[tags: set[str]] = `{'alpha', 'beta', 'gamma', 'delta', 'epsilon'}`\n`tags.add('zeta')`\n"
        "[f] << Name a fruit for Oslo, after <`len(tags)`>\n`tags.discard('alpha')`\n"
        "= <`sorted(tags)`> / <f>\n"
    ),
    # An agent's tool fails with an error the model reads, and the run goes on.
    "failing_tool": (
        "```\nfrom harness_tools import flaky\n```\n~Weather(summary: str, temp: int)\n"
        "> use: flaky\n[w: Weather] << Weather via flaky for Ankara?\n"
        "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`w.temp`> / <b>\n"
    ),
    # A Python approval handler decides the agent's mutating tool call.
    "approval_allowed": (
        "```\nfrom harness_tools import approve, file_report, report_saved\n```\n"
        "~Weather(summary: str, temp: int)\n> approval: `approve`\n> use: file_report\n"
        "[w: Weather] << File the Ankara report under work\n" + WORLD_END
    ),
    "approval_remembered": (
        "```\nfrom harness_tools import remember, file_report, report_saved\n```\n"
        "~Weather(summary: str, temp: int)\n> approval: `remember`\n> use: file_report\n"
        "[w: Weather] << File the Ankara report under work\n" + WORLD_END
    ),
    "approval_denied": (
        "```\nfrom harness_tools import refuse, file_report, report_saved\n```\n"
        "~Weather(summary: str, temp: int)\n> approval: `refuse`\n> use: file_report\n"
        "[w: Weather] << File the Ankara report under work\n" + WORLD_END
    ),
    # The approved call is a Kedi procedure of two steps, each appending to an outer list; the
    # list is read only after the crash.
    "approved_procedure": (
        "```\nfrom harness_tools import approve, counted, crash_at\n```\n"
        "~Weather(summary: str, temp: int)\n[log: list[str]] = `[]`\n@note(x: str) -> str:\n"
        "  `log.append(counted('first ' + x))`\n  [hi] << Say hi\n  `(hi, crash_at('note_' + x))`\n"
        "  `log.append(counted('second ' + x))`\n  = noted\n"
        "> approval: `approve`\n> use: note\n[w: Weather] << Note the word a\n"
        "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`(b, log)[1]`> / <b>\n"
    ),
    # Hooks: one sees every prompt, one edits the tool's arguments.
    "hooked": (
        "```\nfrom harness_tools import after_tool, city_upper, lookup, note_prompt\n```\n"
        "~Weather(summary: str, temp: int)\n> hooks:\n    user_prompt_submit: `note_prompt`\n"
        "    pre_tool_use: `city_upper`\n    post_tool_use: `after_tool`\n> use: lookup\n"
        "[w: Weather] << Weather in Ankara?\n"
        "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`w.temp`> / <b>\n"
    ),
    # Guards: a judge (asking the program's model) rates the call, its result and the output.
    "guarded": (
        TOOLS
        + "~Weather(summary: str, temp: int)\n"
        + JUDGE
        + "> guards:\n    pre_tool_use: fine\n    post_tool_use: fine\n    output: fine\n"
        "> use: lookup\n[w: Weather] << Weather in Ankara?\n"
        "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`w.temp`> / <b>\n"
    ),
    # A judge decides the approval of the agent's mutating tool call.
    "judged_approval": (
        "```\nfrom harness_tools import file_report, report_saved\n```\n"
        "~Weather(summary: str, temp: int)\n" + JUDGE + "> approval: fine\n> use: file_report\n"
        "[w: Weather] << File the Ankara report under work\n" + WORLD_END
    ),
    # A tool call makes two attempts; the run's tool attempt budget allows two in all.
    "attempt_budget": (
        "```\nfrom harness_tools import lookup, retry_once\n```\n~Weather(summary: str, temp: int)\n"
        "> budget:\n    tool_attempt_limit: 2\n> use: retry_once\n> use: lookup\n"
        "[w: Weather] << Weather via retry_once for Ankara?\n"
        "[b] << Name a fruit for Oslo, after <`w.temp`>\n[x: Weather] << Weather in Izmir?\n"
        "= <`w.temp`> / <b> / <`x.temp`>\n"
    ),
    # A harness's turns: one calls a Kedi tool, the next sees the conversation so far.
    "bridge": (
        "```\nfrom harness_tools import lookup\n```\n~Weather(summary: str, temp: int)\n"
        "> history: enabled\n> use: lookup\n[w: Weather] << Weather in Ankara?\n"
        "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`w.temp`> / <b>\n"
    ),
    # The bridge's Kedi tool returns a long result, which Kedi keeps as an artifact; after the
    # crash the bridge's model reads it.
    "bridge_artifact": (
        "```\nfrom harness_tools import big_lookup\n```\n~Weather(summary: str, temp: int)\n"
        "> history: enabled\n> artifacts:\n    threshold: 1kb\n> use: big_lookup\n"
        "[w: Weather] << Weather via big_lookup for Ankara?\n"
        "[b] << Name a fruit for Oslo, after <`w.temp`>\n"
        "[r] << Read the report tool_call_result_1 after <b>\n= <`w.temp`> / <b> / <r>\n"
    ),
    # The bridge's turns under a request budget: three requests, then a fourth.
    "bridge_budget": (
        "```\nfrom harness_tools import lookup\n```\n~Weather(summary: str, temp: int)\n"
        "> budget:\n    request_limit: 3\n> use: lookup\n[w: Weather] << Weather in Ankara?\n"
        "[b] << Name a fruit for Oslo, after <`w.temp`>\n[c] << Name a fruit for Lima, after <b>\n"
        "= <`w.temp`> / <b> / <c>\n"
    ),
    # Inside the bridge's turn, Kedi asks an approval handler and a pre_tool_use hook.
    "bridge_steps": (
        "```\nfrom harness_tools import approve, city_upper, file_report, report_saved\n```\n"
        "~Weather(summary: str, temp: int)\n> history: enabled\n> approval: `approve`\n"
        "> hooks:\n    pre_tool_use: `city_upper`\n> use: file_report\n"
        "[w: Weather] << File the Ankara report under work\n" + WORLD_END
    ),
    # A harness calls a Kedi procedure inside its turn, twice: it appends to an outer list.
    "bridge_notes": (
        "```\nfrom harness_tools import counted, crash_at\n```\n~Weather(summary: str, temp: int)\n"
        "[log: list[str]] = `[]`\n@note(x: str) -> str:\n  > tool:\n      risk: read_only\n"
        "  `log.append(counted(x))`\n  `crash_at('note_' + x)`\n  = noted\n"
        "> history: enabled\n> use: note\n[w: Weather] << Note the words a and b\n"
        "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`log`> / <b>\n"
    ),
    "generator": TOOLS
    + "[n: int] = `0`\n> loop [x]: `(i for i in range(2))`:\n  `n += 1`\n= <n>\n",
    "python_block": (
        "```\nfrom harness_tools import counted, crash_at\n```\n[a] << Say hi\n"
        "[x: str] = ```\ncounted('block')\ncrash_at('python_block')\nreturn a + '!'\n```\n= <x>\n"
    ),
    "typed_by_python": FORECAST
    + "[w: `Forecast`] << Weather in Ankara?\n[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`w.temp`> / <b>\n",
    "typed_by_python_agent": FORECAST
    + "> use: lookup\n[w: `Forecast`] << Weather in Ankara?\n[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`w.temp`> / <b>\n",
}


SOURCES["artifact_file"] = SOURCES["artifact"].replace("store: memory", "store: file")

# A procedure tool writes to an outer list for ``a``, then fails; the model reads the error and
# goes on. The list is read only after the crash.
SOURCES["failing_note"] = (
    "```\nfrom harness_tools import counted, refuse_a\n```\n~Weather(summary: str, temp: int)\n"
    "[log: list[str]] = `[]`\n@note(x: str) -> str:\n  > tool:\n      risk: read_only\n"
    "  `log.append(counted(x)) if x == 'a' else None`\n  `refuse_a(x)`\n  = noted\n"
    "> use: note\n[w: Weather] << Note the words a and b\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`(b, log)[1]`> / <b>\n"
)
SOURCES["bridge_failing_note"] = SOURCES["failing_note"].replace(
    "> use: note", "> history: enabled\n> use: note"
)
SOURCES["bridge_approved_procedure"] = SOURCES["approved_procedure"].replace(
    "> use: note", "> history: enabled\n> use: note"
)
# Python changes values the prelude defines: directly, and through a function that calls another.
SOURCES["prelude_values"] = (
    "```\nNOTES = []\nCOUNT = 0\ndef bump(x):\n    global COUNT\n    COUNT += 1\n"
    "    NOTES.append(x + str(COUNT))\n    return x\ndef twice(x):\n    return bump(bump(x))\n```\n"
    "`NOTES.append('direct')`\n[p: str] = `twice('p')`\n[a] << Say hi, <p>\n"
    "[b] << Name a fruit for Oslo, after <a>\n= <`(b, NOTES, COUNT)[1:]`> / <b>\n"
)
# The same through a class the prelude defines: its method, and making one.
SOURCES["prelude_class"] = (
    "```\nNOTES = []\nclass Keeper:\n    def __init__(self, x):\n        NOTES.append(x)\n"
    "    def keep(self, x):\n        NOTES.append(x)\n        return x\nKEEPER = Keeper('first')\n```\n"
    "[p: str] = `KEEPER.keep('p')`\n[q: str] = `(Keeper(p + 'q'), p)[1]`\n[a] << Say hi, <q>\n"
    "[b] << Name a fruit for Oslo, after <a>\n= <`(b, NOTES)[1]`> / <b>\n"
)
# A client the prelude makes on first use: pickle cannot write it, and every attempt makes its own.
SOURCES["prelude_client"] = (
    "```\nimport threading\nCLIENT = None\ndef client():\n    global CLIENT\n"
    "    CLIENT = CLIENT or threading.Lock()\n    return CLIENT\ndef ask(x):\n"
    "    return x if client() else ''\n```\n[p: str] = `ask('p')`\n[a] << Say hi, <p>\n"
    "[b] << Name a fruit for Oslo, after <a>\n= <`(b, ask('q'))[1]`> / <b>\n"
)
# The same, by Python in a procedure that Python calls: only the outer line replays.
SOURCES["prelude_inner"] = (
    "```\nNOTES = []\n```\n@keep(x: str) -> str:\n  `NOTES.append(x)`\n  = <x>\n"
    "[p: str] = `keep('p')`\n[a] << Say hi, <p>\n"
    "[b] << Name a fruit for Oslo, after <a>\n= <`(b, NOTES)[1]`> / <b>\n"
)

_ARTIFACTS = (
    "```\nfrom harness_tools import big_lookup, big_stream\n```\n~Weather(summary: str, temp: int)\n"
    "> artifacts:\n    store: memory\n    threshold: 1kb\n> approval: allow\n"
    "> use:\n    big_lookup\n    big_stream\n"
)
# A long tool result becomes an artifact; after the crash the model reads it, live.
# (It is read after the crash: the statements wait for each other.)
SOURCES["artifact_read"] = _ARTIFACTS + (
    "[w: Weather] << Weather via big_lookup for Ankara?\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n"
    "[r] << Read the report tool_call_result_1 after <b>\n= <`w.temp`> / <b> / <r>\n"
)
SOURCES["artifact_read_file"] = SOURCES["artifact_read"].replace("store: memory", "store: file")
# Two long results from one model response: two artifacts, both read after the crash.
SOURCES["artifact_two"] = _ARTIFACTS + (
    "[w: Weather] << Weather via big_lookup for Ankara and Izmir?\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n"
    "[r] << Read the report tool_call_result_1 and tool_call_result_2\n"
    "= <`w.temp`> / <b> / <r>\n"
)
# The model releases the artifact before the crash (the statements wait for each other): after
# it, the artifact stays released.
SOURCES["artifact_release"] = _ARTIFACTS + (
    "[w: Weather] << Weather via big_lookup for Ankara?\n"
    "[x] << Release the report tool_call_result_1 after <`w.temp`>\n"
    "[b] << Name a fruit for Oslo, after <x>\n"
    "[r] << Read the report tool_call_result_1 after <b>\n= <`w.temp`> / <x> / <b> / <r>\n"
)
# The program sets its artifacts' lifetime: a second.
SOURCES["artifact_ttl"] = SOURCES["artifact_read"].replace(
    "    threshold: 1kb\n", "    threshold: 1kb\n    ttl: 1s\n"
)
# The tool's long result is a set, which no file can hold.
SOURCES["artifact_set"] = (
    SOURCES["artifact_read"]
    .replace("big_lookup, big_stream", "big_lookup, big_set, big_stream")
    .replace("    big_stream\n", "    big_stream\n    big_set\n")
    .replace("via big_lookup", "via big_set")
)
# A Python tool the prelude defines changes a prelude value.
SOURCES["prelude_tool"] = (
    "```\nNOTES = []\ndef note(x: str) -> str:\n    '''Note a word.'''\n"
    "    NOTES.append(x)\n    return x\n```\n~Weather(summary: str, temp: int)\n"
    "> approval: allow\n> use: note\n[w: Weather] << Note the word a\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`(b, NOTES)[1]`> / <b>\n"
)
# The tool is a method of an object the prelude holds.
SOURCES["prelude_method_tool"] = (
    "```\nclass Store:\n    def __init__(self):\n        self.items = []\n"
    "    def note(self, x: str) -> str:\n        '''Note a word.'''\n"
    "        self.items.append(x)\n        return x\nSTORE = Store()\nnote = STORE.note\n```\n"
    "~Weather(summary: str, temp: int)\n> approval: allow\n> use: note\n"
    "[w: Weather] << Note the word a\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`(b, STORE.items)[1]`> / <b>\n"
)
# The same from a harness's turn.
SOURCES["prelude_tool_bridge"] = SOURCES["prelude_tool"].replace(
    "> use: note", "> history: enabled\n> use: note"
)
# The tool only reads the prelude's values.
SOURCES["prelude_reader"] = (
    SOURCES["prelude_tool"]
    .replace("    NOTES.append(x)\n", "")
    .replace("return x", "return x + str(len(NOTES))")
)
# A hook's handler changes a prelude value.
SOURCES["prelude_hook"] = (
    "```\nfrom harness_tools import lookup\nLOG = []\ndef seen(event):\n    LOG.append('h')\n```\n"
    "~Weather(summary: str, temp: int)\n> hooks:\n    post_tool_use: `seen`\n> use: lookup\n"
    "[w: Weather] << Weather in Ankara?\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`(b, LOG)[1]`> / <b>\n"
)
# Hooks around a Kedi procedure, which runs again on a resume, its steps replaying.
SOURCES["prelude_hook_procedure"] = (
    "```\nLOG = []\ndef seen(event):\n    LOG.append(event.event.split('_')[0])\n```\n"
    "~Weather(summary: str, temp: int)\n@note(x: str) -> str:\n  `LOG.append('in')`\n  = noted\n"
    "> approval: allow\n> hooks:\n    pre_tool_use: `seen`\n    post_tool_use: `seen`\n> use: note\n"
    "[w: Weather] << Note the word a\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`(b, LOG)[1]`> / <b>\n"
)
# The same for a tool Claude calls: its hooks run inside the turn.
for _event in ("pre_tool_use", "post_tool_use"):
    SOURCES[f"claude_{_event}"] = (
        SOURCES["prelude_hook"]
        .replace("> hooks:\n", "> agent: claude\n> history: enabled\n> approval: allow\n> hooks:\n")
        .replace("post_tool_use", _event)
    )
# An approval handler changes a prelude value.
SOURCES["prelude_approval"] = (
    "```\nfrom kedi.agent_adapter.approvals.policy import ApprovalDecision\n"
    "from harness_tools import file_report\nASKED = []\ndef approve(request):\n"
    "    ASKED.append('q')\n    return ApprovalDecision.allow(reason='checked')\n```\n"
    "~Weather(summary: str, temp: int)\n> approval: `approve`\n> use: file_report\n"
    "[w: Weather] << File the Ankara report under work\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`(b, ASKED)[1]`> / <b>\n"
)
# A tool a harness calls changes a prelude value and then fails.
SOURCES["prelude_tool_fails_bridge"] = SOURCES["prelude_tool_bridge"].replace(
    "    return x\n", "    raise ValueError('no')\n"
)
# A harness runs a tool of its own twice in a turn: the program's hooks and approval handler,
# which run inside the turn, keep what they see in a prelude list...
SOURCES["native_prelude"] = (
    "```\nSEEN = []\ndef before(event):\n    SEEN.append('before ' + event.arguments['word'])\n"
    "def after(event):\n    SEEN.append('after ' + event.arguments['word'])\n"
    "def approve(request):\n    from kedi.agent_adapter.approvals.policy import ApprovalDecision\n"
    "    SEEN.append('asked ' + request.arguments['word'])\n    return ApprovalDecision.allow()\n"
    "```\n> approval: `approve`\n> hooks:\n    pre_tool_use: `before`\n    post_tool_use: `after`\n"
    "[a] << Run one two\n[b] << Name a fruit for Oslo, after <a>\n= <`(b, SEEN)[1]`> / <b>\n"
)
# ... or in a list of the program, through a Kedi procedure.
SOURCES["native_binding"] = (
    "```\nfrom harness_tools import allow\n```\n[seen: list[str]] = `[]`\n@before(x: str):\n  `seen.append('before ' + x)`\n"
    "@approve(x: str) -> bool:\n  `seen.append('asked ' + x)`\n  = `True`\n"
    "> approval: `lambda request: allow(approve(request.arguments['word']))`\n> hooks:\n    pre_tool_use: `lambda event: (before(event.arguments['word']), None)[1]`\n"
    "[a] << Run one two\n[b] << Name a fruit for Oslo, after <a>\n= <`(b, seen)[1]`> / <b>\n"
)
# A Kedi tool the harness calls leaves a request behind.
SOURCES["native_left_behind"] = (
    "@note(x: str) -> str:\n  [f] << Name a slow fruit for <x>\n  = noted <x>\n"
    "> approval: allow\n> use: note\n[r] << Call note(1)\n"
    "[b] << Name a fruit for Oslo, after <r>\n= <r> / <b>\n"
)
# The same handlers around a Kedi tool, outside a turn.
SOURCES["procedure_handlers"] = (
    "```\nfrom harness_tools import allow, file_report\n```\n~Weather(summary: str, temp: int)\n"
    "[seen: list[str]] = `[]`\n@before(x: str):\n  `seen.append('before ' + x)`\n"
    "@approve(x: str) -> bool:\n  `seen.append('asked ' + x)`\n  = `True`\n"
    "> approval: `lambda request: allow(approve(request.arguments['city']))`\n> hooks:\n    pre_tool_use: `lambda event: (before(event.arguments['city']), None)[1]`\n> use: file_report\n"
    "[w: Weather] << File the Ankara report under work\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`(b, seen)[1]`> / <b>\n"
)
# A handler that asks an agent, which looks the city up first.
SOURCES["agent_handler"] = (
    "```\nfrom harness_tools import allow, file_report, lookup, report_saved\n```\n"
    "~Weather(summary: str, temp: int)\n@known(city: str) -> str:\n  > approval: allow\n"
    "  > use: lookup\n  [w: Weather] << Weather in <city>?\n  = <`w.summary`>\n"
    "> approval: `lambda request: allow(known(request.arguments['city']))`\n> use: file_report\n"
    "[w: Weather] << File the Ankara report under work\n" + WORLD_END
)
# Handlers and tools that change a value of the program, each program with one of them. The list
# is a local of the procedure whose statement asks.
_FILES = (
    "```\nfrom harness_tools import allow, file_report\n```\n~Weather(summary: str, temp: int)\n"
)
_ASKS = (
    "[w: Weather] << File the Ankara report under work\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n"
)
SOURCES["hook_changes_list"] = _FILES + (
    "@work() -> str:\n  [seen: list[str]] = `[]`\n  > approval: allow\n  > hooks:\n"
    "      pre_tool_use: `lambda event: seen.append(event.tool_name)`\n  > use: file_report\n"
    + "".join(f"  {line}\n" for line in _ASKS.splitlines())
    + "  = <`(b, seen)[1]`> / <b>\n= <work()>\n"
)
SOURCES["approval_changes_list"] = _FILES + (
    "[seen: list[str]] = `[]`\n"
    "> approval: `lambda request: allow(seen.append(request.tool_name))`\n> use: file_report\n"
    + _ASKS
    + "= <`(b, seen)[1]`> / <b>\n"
)
# The handler's procedure assigns the program's number: with Python, and with Kedi's `:=`.
SOURCES["hook_counts"] = _FILES + (
    "[seen: int] = `0`\n@bump():\n  ```\n  global seen\n  seen += 1\n  ```\n"
    "> approval: allow\n> hooks:\n    pre_tool_use: `lambda event: (bump(), None)[1]`\n"
    "> use: file_report\n" + _ASKS + "= <`(b, seen)[1]`> / <b>\n"
)
SOURCES["hook_assigns"] = SOURCES["hook_counts"].replace(
    "  ```\n  global seen\n  seen += 1\n  ```\n", "  [seen] := `7`\n"
)
SOURCES["prompt_hook_changes_list"] = (
    "[seen: list[str]] = `[]`\n> hooks:\n"
    "    user_prompt_submit: `lambda event: seen.append('asked')`\n"
    "[a] << Say hi\n[b] << Name a fruit for Oslo, after <a>\n= <`(b, seen)[1]`> / <b>\n"
)
SOURCES["tool_changes_object"] = (
    "```\nclass Store:\n    def __init__(self):\n        self.items = []\n"
    "    def note(self, x: str) -> str:\n        '''Note a word.'''\n"
    "        self.items.append(x)\n        return x\n```\n~Weather(summary: str, temp: int)\n"
    "[seen: Store] = `Store()`\n[note: Callable] = `seen.note`\n> approval: allow\n> use: note\n"
    "[w: Weather] << Note the word a\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`(b, seen.items)[1]`> / <b>\n"
)
# An answer changed in place: by a line, and by a hook of a later request.
_ANSWER = (
    "```\nfrom harness_tools import lookup\n```\n~Weather(summary: str, temp: int)\n> use: lookup\n"
)
SOURCES["line_changes_answer"] = _ANSWER + (
    "[w: Weather] << Weather in Ankara?\n[same: Weather] = `w`\n"
    "`setattr(w, 'summary', w.summary + '!')`\n[a] << Say hi\n"
    "[b] << Name a fruit for Oslo, after <a>\n= <`(b, same.summary)[1]`> / <b>\n"
)
SOURCES["hook_changes_answer"] = _ANSWER + (
    "[seen: Weather] << Weather in Ankara?\n`seen.temp`\n> hooks:\n"
    "    user_prompt_submit: `lambda event: setattr(seen, 'summary', 'changed')`\n"
    "[a] << Say hi\n[b] << Name a fruit for Oslo, after <a>\n= <`(b, seen.summary)[1]`> / <b>\n"
)
# A slow Python tool, and what changes a list of the program while it runs: a tool that is a Kedi
# procedure, from the same answer, or a line of the program.
_BESIDE = (
    "```\nimport time\nfrom harness_tools import slow_lookup\n```\n"
    "~Weather(summary: str, temp: int)\n[seen: list[str]] = `[]`\n"
    "@note(x: str) -> str:\n  `(time.sleep(0.1), seen.append(x))`\n  = <x>\n"
    "> approval: allow\n> use: note\n> use: slow_lookup\n"
)
SOURCES["procedure_beside_tool"] = _BESIDE + (
    "[w: Weather] << Note the word a beside slow_lookup\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`(b, seen)[1]`> / <b>\n"
)
SOURCES["line_beside_tool"] = _BESIDE + (
    "[w: Weather] << Weather in Ankara via slow_lookup\n"
    "`(time.sleep(0.2), seen.append('line'))`\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`(b, seen)[1]`> / <b>\n"
)
# A line that changes a list of the program and one of the prelude, and then fails, in a procedure:
# a tool, whose error the model reads, or one Python calls, which goes on.
_FAILS = (
    "```\nLOG = []\n```\n~Weather(summary: str, temp: int)\n[seen: list[str]] = `[]`\n"
    "@note(x: str) -> str:\n  > tool:\n      risk: read_only\n"
    "  `(seen.append(x), LOG.append(x), int(x))`\n  = <x>\n"
)
SOURCES["tool_line_fails"] = _FAILS + (
    "> use: note\n[w: Weather] << Note the word a\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`(b, seen, LOG)[1:]`> / <b>\n"
)
SOURCES["called_line_fails"] = _FAILS + (
    "```\ntry:\n    note('a')\nexcept Exception:\n    pass\n```\n"
    "[b] << Name a fruit for Oslo\n= <`(b, seen, LOG)[1:]`> / <b>\n"
)
# The procedure's line leaves a value pickle cannot write instead.
for _name in ("tool_line_fails", "called_line_fails"):
    SOURCES[_name.replace("fails", "unrecordable")] = SOURCES[_name].replace(
        "  `(seen.append(x), LOG.append(x), int(x))`\n", "  [rows: Any] = `(n for n in x)`\n"
    )
# Two prompts to an ACP agent, the second built from the first's answer.
SOURCES["acp"] = (
    "```\nfrom harness_tools import ACP_COMMAND\n```\n> agent: acp:\n    command: `ACP_COMMAND`\n"
    "[a] << first\n[b] << Name a fruit for Oslo, after <a>\n= <a> / <b>\n"
)
# Two messages to an A2A agent in one conversation: the second goes on the first's context.
SOURCES["a2a"] = (
    "> agent: a2a:\n    endpoint: http://127.0.0.1:9\n> history: enabled\n"
    "[a] << first\n[b] << Name a fruit for Oslo, after <a>\n= <a> / <b>\n"
)
# Two turns of the Claude harness in one conversation: a Kedi tool in the first.
SOURCES["claude"] = (
    "```\nfrom harness_tools import lookup\n```\n~Weather(summary: str, temp: int)\n"
    "> agent: claude\n> history: enabled\n> approval: allow\n> use: lookup\n"
    "[w: Weather] << Weather in Ankara?\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`w.temp`> / <b>\n"
)
SOURCES["claude_default"] = SOURCES["claude"].replace("> agent: claude\n", "")
SOURCES["codex"] = SOURCES["claude"].replace("> agent: claude", "> agent: codex")
# Claude calls a Kedi procedure twice inside its turn: each appends to an outer list.
SOURCES["claude_notes"] = SOURCES["bridge_notes"].replace(
    "> history: enabled\n> use: note", "> agent: claude\n> history: enabled\n> use: note"
)
SOURCES["codex_notes"] = SOURCES["claude_notes"].replace("> agent: claude", "> agent: codex")
# Hooks of the calls inside a harness's turn add to a list of the prelude, and so does the tool: a
# Python function, or (``_procedure``) a Kedi procedure. The turn goes on with a conversation, or
# (``_first``) begins it.
SOURCES["codex_seen"] = (
    "```\nimport kedi\nfrom harness_tools import counted, crash_at\nLOG = []\n"
    "def seen(event):\n    LOG.append(event.event.split('_')[0] + ' ' + event.arguments['x'])\n"
    "@kedi.tool(risk='read_only')\ndef note(x: str) -> str:\n    LOG.append('in ' + counted(x))\n"
    "    crash_at('note_' + x)\n    return 'noted'\n```\n~Weather(summary: str, temp: int)\n"
    "> agent: codex\n> history: enabled\n"
    "> hooks:\n    pre_tool_use: `seen`\n    post_tool_use: `seen`\n> use: note\n"
    "[a] << Say hi\n[w: Weather] << Note the words a and b\n"
    "[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`LOG`> / <b>\n"
)
SOURCES["codex_seen_procedure"] = (
    "```\nfrom harness_tools import counted, crash_at\nLOG = []\n"
    "def seen(event):\n    LOG.append(event.event.split('_')[0] + ' ' + event.arguments['x'])\n```\n"
    "~Weather(summary: str, temp: int)\n@note(x: str) -> str:\n"
    "  `LOG.append('in ' + counted(x))`\n  `crash_at('note_' + x)`\n  = noted\n> approval: allow\n"
    + SOURCES["codex_seen"][SOURCES["codex_seen"].index("> agent: codex") :]
)
SOURCES["codex_seen_procedure_first"] = SOURCES["codex_seen_procedure"].replace(
    "[a] << Say hi\n", ""
)
SOURCES["bridge_seen_procedure"] = SOURCES["codex_seen_procedure"].replace("> agent: codex\n", "")
# A harness makes two calls at the same time: of a procedure whose steps, in the order that ORDER
# says, put an object of the program into a list of the prelude, and change it there.
SOURCES["codex_beside"] = (
    "```\nfrom harness_tools import in_turn\nLOG = []\n```\n@note(x: str) -> str:\n"
    "  > tool:\n      risk: read_only\n  [row: Any] = `[x]`\n"
    "  `in_turn(x + '1')`\n  `LOG.append(row)`\n  `in_turn(x + '2')`\n  `row.append(len(LOG))`\n"
    "  = noted\n> agent: codex\n> history: enabled\n> use: note\n[a] << Use note a, note b\n"
    "[b] << Name a fruit for Oslo, after <`a`>\n= <`LOG`> / <b>\n"
)
SOURCES["claude_beside"] = SOURCES["codex_beside"].replace("> agent: codex", "> agent: claude")
SOURCES["native_beside"] = (
    SOURCES["codex_beside"]
    .replace("> agent: codex\n> history: enabled\n", "")
    .replace("Use note a, note b", "Call note(a) note(b)")
)
# The run stops inside the second of the turn's calls, at a value pickle cannot write: in the call's
# hook (STOPS=pre or post), or in a procedure the call's procedure calls (``line``), whose error
# the Python around it catches (``swallowed``) or raises as another one (``wrapped``).
SOURCES["codex_stops"] = (
    "```\nimport os, threading\nLOG = []\ndef stops():\n    return os.environ.get('STOPS')\n"
    "def seen(event):\n    when, x = event.event.split('_')[0], event.arguments['x']\n"
    "    LOG.append(threading.Lock() if x == 'b' and stops() == when else f'{when} {x}')\n"
    "def value(x):\n"
    "    return threading.Lock() if x == 'b' and stops() in ('line', 'swallowed', 'wrapped') else x\n"
    "def around(ask, x):\n    try:\n        return ask(x)\n    except Exception as error:\n"
    "        if stops() == 'swallowed':\n            return 'unknown'\n"
    "        raise (ValueError('no answer') if stops() == 'wrapped' else error) from error\n```\n"
    "~Weather(summary: str, temp: int)\n@ask(x: str) -> str:\n  [y: Any] = `value(x)`\n  = <x>\n"
    "@note(x: str) -> str:\n  > tool:\n      risk: read_only\n  [z] = `around(ask, x)`\n"
    "  = noted <z>\n" + SOURCES["codex_seen"][SOURCES["codex_seen"].index("> agent: codex") :]
)
# The hook of the turn's second call fails (HOOK_FAILS): Codex reads that and answers, and the run
# ends with the hook's error.
SOURCES["codex_hook_fails"] = SOURCES["codex_seen"].replace(
    "def seen(event):\n",
    "def seen(event):\n    import os\n    if os.environ.get('HOOK_FAILS') == event.arguments['x']:\n"
    "        raise OSError('the hook has no disk')\n",
)
# Codex runs commands of its own, each approved by a handler that adds to a list of the prelude.
SOURCES["codex_native"] = (
    "```\nSEEN = []\ndef approve(request):\n"
    "    from kedi.agent_adapter.approvals.policy import ApprovalDecision\n"
    "    SEEN.append(request.arguments['command'])\n    return ApprovalDecision.allow()\n"
    "```\n> agent: codex\n> history: enabled\n> approval: `approve`\n[z] << Say hi\n"
    "[a] << Run one two\n[b] << Name a fruit for Oslo, after <a>\n= <`(b, SEEN)[1]`> / <b>\n"
)
# Claude's turn makes two long reports, each kept as an artifact; a later turn reads the first.
SOURCES["claude_artifact"] = (
    "```\nfrom harness_tools import big_lookup\n```\n"
    "> agent: claude\n> history: enabled\n> artifacts:\n    threshold: 1kb\n> use: big_lookup\n"
    "[w] << Weather via big_lookup for Ankara and Izmir?\n"
    "[r] << Read the report tool_call_result_1 after <w>\n= <w> / <r>\n"
)
# The same with no `> artifacts:` block: Kedi's default keeps a result over 100 KB as an artifact.
SOURCES["claude_artifact_default"] = (
    "```\nfrom harness_tools import huge_lookup\n```\n"
    "> agent: claude\n> history: enabled\n> use: huge_lookup\n"
    "[w] << Weather via huge_lookup for Ankara and Izmir?\n"
    "[r] << Read the report tool_call_result_1 after <w>\n= <w> / <r>\n"
)
# The program opens an artifact inventory while it runs.
SOURCES["late_inventory"] = (
    "```\nfrom kedi.artifacts.manager import ArtifactManager\n```\n"
    "[a] << Say hi\n[m] = `ArtifactManager()`\n= <a>\n"
)
# The tool streams its long result into an artifact.
SOURCES["artifact_stream"] = SOURCES["artifact_read"].replace("via big_lookup", "via big_stream")

MODULES = {
    "imported": {
        "helpers.kedi": (
            "```\nfrom harness_tools import counted\n```\n"
            "@collect(x: str) -> str:\n  [out: list[str]] = `[]`\n"
            "  > loop [i]: `[x, x + x]`:\n    `out.append(counted(i))`\n  = <`'+'.join(out)`>\n"
            "> export:\n  collect\n"
        )
    }
}


def reply_kind(user_text: str, has_tool_return: bool) -> str:
    if "structured output does not match" in user_text:
        return "final"  # LangChain sends an answer that did not validate back as a user message
    if "Subject:" in user_text:
        return "judge"
    if "fruit" in user_text:
        return "fruit"
    if "Say hi" in user_text:
        return "hi"
    if "Record entries" in user_text:
        return "done" if has_tool_return else "record_two"
    if "Read the report" in user_text:
        return "quote" if has_tool_return else "read"
    if "Release the report" in user_text:
        return "released" if has_tool_return else "release"
    return "final" if has_tool_return else "tool_call"


PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def _reader() -> Any:
    from kedi import Capability
    from kedi.agent_profile.definitions import ProfileDefinition, ProfileSystemMember

    child = ProfileDefinition(name="child", members=(ProfileSystemMember(plain_value="Read."),))
    return Capability(name="reader", subagents={"child": child})


reader = _reader()
MCP_COMMAND = sys.executable
MCP_ARGS = [str(Path(__file__).with_name("mcp_server.py")), str(STATE / "events.jsonl")]
ACP_COMMAND = [
    sys.executable,
    str(Path(__file__).with_name("acp_agent.py")),
    str(STATE / "events.jsonl"),
]


def quote(returned: str) -> str:
    """What the model says it read in its tool results."""
    found = [city for city in ("Ankara", "Izmir") if f"{city}: sunny 21" in returned]
    if found:
        return "read " + "+".join(found)
    return "unread: " + " ".join(returned.split())[:120]


TOOLS = frozenset(
    "lookup slow_lookup record file_report note slow write flaky retry_once execute_code forecast "
    "read_skill big_lookup big_stream big_set read_artifact release_artifact".split()
)
"""The tools the scripted model calls."""
UNCALLED = frozenset(
    "search_artifacts run_artifact_code search_tools get_tool_schema list_skills".split()
)
"""Tools Kedi adds, which it does not. (What is left is the output tool.)"""


def tool_for(user_text: str) -> str:
    if "big_set" in user_text:
        return "big_set"
    if "big_stream" in user_text:
        return "big_stream"
    if "big_lookup" in user_text:
        return "big_lookup"
    if "forecast" in user_text:
        return "forecast"
    if "retry_once" in user_text:
        return "retry_once"
    if "flaky" in user_text:
        return "flaky"
    if "Note" in user_text:
        return "note"
    return "file_report" if "report" in user_text else "lookup"


def tool_args(user_text: str) -> dict[str, str]:
    if "Note" in user_text:
        return {"x": "a"}
    return {"city": "Izmir" if "Izmir" in user_text else "Ankara"}


def tool_calls(user_text: str) -> list[tuple[str, dict[str, str]]]:
    if user_text.startswith("Use "):
        # "Use note a, slow b": these calls, from one answer.
        calls = [call.split() for call in user_text.splitlines()[0][4:].split(",")]
        return [(name, {"x": word}) for name, word in calls]
    if "beside slow_lookup" in user_text:
        return [("slow_lookup", {"city": "Ankara"}), ("note", {"x": "a"})]
    if "via slow_lookup" in user_text:
        return [("slow_lookup", {"city": "Ankara"})]
    if "Delegate" in user_text:
        return [("delegate_task", {"subagent": "child", "task": "Say hi"})]
    if "via skill" in user_text:
        return [("read_skill", {"skill_name": "weather"})]
    if "via code" in user_text:
        return [("execute_code", {"code": 'await lookup(city="Ankara")'})]
    if "words a and b" in user_text:
        return [("note", {"x": "a"}), ("note", {"x": "b"})]
    if "Ankara and Izmir" in user_text:
        tool = "huge_lookup" if "huge_lookup" in user_text else "big_lookup"
        return [(tool, {"city": "Ankara"}), (tool, {"city": "Izmir"})]
    if "Read the report" in user_text or "Release the report" in user_text:
        tool = "read_artifact" if "Read" in user_text else "release_artifact"
        refs = [word for word in user_text.split() if word.startswith("tool_call_result_")]
        return [(tool, {"ref_id": ref}) for ref in refs]
    return [(tool_for(user_text), tool_args(user_text))]


def site() -> str:
    from kedi_durable.engine import current_unit

    unit = current_unit()
    return unit.key if unit is not None else ""


class Transient(Exception):
    """A provider error Kedi retries (it carries an HTTP status)."""

    status_code = 503


def on_request(kind: str, user_text: str) -> None:
    log("request", reply=kind, text=user_text[:40])
    if os.environ.get("FAIL_PRIMARY") == kind:
        log("transient")
        raise Transient("503 from the scripted provider")
    marker = STATE / "failed-once"
    if (
        os.environ.get("FAIL_ONCE")
        and kind == "fruit"
        and "Oslo" in user_text
        and not marker.exists()
    ):
        marker.write_text("1")
        log("transient")
        raise Transient("503 from the scripted provider")
    if os.environ.get("SLOW") and kind == "hi":
        log("slow")
        time.sleep(float(os.environ["SLOW"]))
    if kind == "fruit":
        crash_at("fruit")
    if kind == "quote":
        crash_at("quote")
    if kind == "fruit" and "parallel" in VARIANT and "raw invoke y" in site():
        time.sleep(0.4)  # site x finishes and is recorded; site y is in flight when the run dies
        crash_at("parallel_same_y")
    if kind == "tool_call":
        crash_at("between_calls")
    if kind == "final":
        crash_at("after_tool_checkpoint")
    if kind == "fruit" and "Oslo" in user_text and VARIANT == "parallel_map_order":
        time.sleep(0.5)  # Lima's answer, and its map continuation, come first
    if kind == "fruit" and "Paris" in user_text:
        crash_at("paris")
    if kind == "fruit" and "Lima" in user_text:
        if VARIANT == "map_loop":
            time.sleep(0.4)  # the Oslo request, in flight too, finishes and is recorded first
        crash_at("loop_second")


def weather(user_text: str) -> dict[str, Any]:
    """The typed weather answer; for a prompt that asks "badly", the run's first one misses a
    field, so Kedi sends it back (`> retries:`)."""
    marker = STATE / "invalid-once"
    if "badly" in user_text and not marker.exists():
        marker.write_text("1")
        log("invalid")
        return {"summary": "sunny"}
    return {"summary": "sunny", "temp": 21}


def fruit_for(user_text: str) -> str:
    for city in ("Oslo", "Lima"):
        if city in user_text:
            return f"fig-{city}-{PHASE}"
    return f"apple-{PHASE}-{time.monotonic_ns() % 1000}"


_BRIDGE: list[Any] = []


def jsonrpc_adapter() -> Any:
    """Kedi's reference JSON-RPC bridge (Node.js) in test mode: every model request the bridge
    makes comes back to this script. One bridge per process."""
    from kedi.agent_adapter.adapters.jsonrpc import JsonRpcAdapter, reference_bridge_command

    def model(call: Any) -> Any:
        last_user = max(i for i, m in enumerate(call.messages) if m["role"] == "user")
        user_text = " ".join(
            part.get("text", "")
            for part in call.messages[last_user]["parts"]
            if part.get("type") == "text"
        )
        tool_results = [m for m in call.messages[last_user + 1 :] if m["role"] == "tool"]
        kind = reply_kind(user_text, bool(tool_results))
        log("seen", messages=len(call.messages), reply=kind)
        on_request(kind, user_text)
        if kind in ("tool_call", "read", "release"):
            names = {tool["name"] for tool in call.tools}
            parts = [
                {
                    "type": "toolCall",
                    "id": f"t{i}-{PHASE}",  # as a provider: a new id each time
                    "name": "lookup_city" if "lookup_city" in names else name,
                    "arguments": args,
                }
                for i, (name, args) in enumerate(tool_calls(user_text), 1)
            ]
            return {"parts": parts}
        if kind == "final":
            return json.dumps({"summary": "sunny", "temp": 21}) if call.output else "sunny"
        text = {
            "hi": "hi",
            "fruit": fruit_for(user_text),
            "done": "both recorded",
            "quote": quote(json.dumps(tool_results)),
            "released": "released",
        }[kind]
        return json.dumps({"response": text}) if call.output else text

    if not _BRIDGE:
        _BRIDGE.append(
            JsonRpcAdapter(reference_bridge_command("http://127.0.0.1:9/v1"), test_model=model)
        )
    return _BRIDGE[0]


def native_adapter() -> Any:
    """A bridge with a tool of its own (native_bridge.py): the program's hooks and approvals run
    for it inside the turn."""
    from kedi.agent_adapter.adapters.jsonrpc import JsonRpcAdapter

    if not _BRIDGE:
        script = Path(__file__).with_name("native_bridge.py")
        _BRIDGE.append(JsonRpcAdapter([sys.executable, str(script), str(STATE / "events.jsonl")]))
    return _BRIDGE[0]


def pydantic_adapter() -> Any:
    from kedi.agent_adapter.adapters.pydantic import PydanticAdapter
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    def model(messages: Any, info: Any) -> ModelResponse:
        last_user = max(
            i for i, m in enumerate(messages) if any(p.part_kind == "user-prompt" for p in m.parts)
        )
        tool_return = any(
            p.part_kind == "tool-return" for m in messages[last_user:] for p in m.parts
        )
        user_text = " ".join(
            str(p.content) for p in messages[last_user].parts if p.part_kind == "user-prompt"
        )
        kind = reply_kind(user_text, tool_return)
        on_request(kind, user_text)
        returned = " ".join(
            str(p.content)
            for m in messages[last_user:]
            for p in m.parts
            if p.part_kind == "tool-return"
        )
        if kind == "record_two":
            return ModelResponse(
                parts=[
                    ToolCallPart("record", {"id": 1, "usage": "a"}),
                    ToolCallPart("record", {"id": 2, "usage": "a"}),
                ]
            )
        if kind == "judge":
            # A judge (with no model of its own) asks the program's model; it passes.
            verdict = {"verdict": True, "reason": "fine"}
            if info.output_tools:
                return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, verdict)])
            return ModelResponse(parts=[TextPart(json.dumps(verdict))])
        if kind in ("hi", "fruit", "done", "quote", "released"):
            text = {
                "hi": "hi",
                "fruit": fruit_for(user_text),
                "done": "both recorded",
                "quote": quote(returned),
                "released": "released",
            }[kind]
            if info.output_tools:
                tool = info.output_tools[0]
                schema = json.dumps(tool.parameters_json_schema)
                key = "response" if "response" in schema else "value"
                return ModelResponse(parts=[ToolCallPart(tool.name, {key: text})])
            return ModelResponse(parts=[TextPart(text)])
        if MODE == "direct" and kind == "tool_call":
            # Direct mode has no tools: the typed answer comes back as JSON text.
            log("request", reply="final", text=user_text[:40])
            return ModelResponse(parts=[TextPart(json.dumps(weather(user_text)))])
        if kind in ("tool_call", "read", "release"):
            return ModelResponse(
                parts=[ToolCallPart(name, args) for name, args in tool_calls(user_text)]
            )
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, weather(user_text))])

    return PydanticAdapter(
        FunctionModel(model), name="kedi-durable-harness", codemode=VARIANT == "codemode_python"
    )


def langchain_adapter() -> Any:
    from kedi.agent_adapter.adapters.langchain.adapter import LangChainAdapter
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    signed = [{"type": "reasoning", "reasoning": "hm", "encrypted_content": "x"}]
    spare = bool(os.environ.get("SIGNED_SPARE"))

    class Scripted(BaseChatModel):
        names: list[str] = []
        temperature: float = 0.0  # a setting Kedi can give the model
        root_async_client: Any = None  # Kedi tells two models of one name apart by it

        @property
        def _llm_type(self) -> str:
            return "scripted"

        def bind_tools(self, tools: Any, **kwargs: Any) -> Scripted:
            names = [
                getattr(t, "name", None)
                or (t.get("function", {}).get("name") if isinstance(t, dict) else None)
                or getattr(t, "__name__", "?")
                for t in tools
            ]
            return Scripted(names=names, temperature=self.temperature)

        def _generate(
            self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any
        ) -> Any:
            last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
            user_text = str(messages[last_human].content)
            tool_return = any(
                isinstance(m, ToolMessage) and m.name in TOOLS for m in messages[last_human + 1 :]
            )
            returned = " ".join(
                str(m.content) for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)
            )
            kind = reply_kind(user_text, tool_return)
            on_request(kind, user_text)
            outputs = [name for name in self.names if name not in {*TOOLS, *UNCALLED}]
            if kind == "record_two":
                reply = AIMessage(
                    "",
                    tool_calls=[
                        {"name": "record", "args": {"id": 1, "usage": "a"}, "id": "r1"},
                        {"name": "record", "args": {"id": 2, "usage": "a"}, "id": "r2"},
                    ],
                )
            elif kind == "judge":
                # The verdict as JSON text and, when the request binds an output tool, as its call.
                verdict = {"verdict": True, "reason": "fine"}
                calls = [{"name": outputs[0], "args": verdict, "id": "j1"}] if outputs else []
                reply = AIMessage(json.dumps(verdict), tool_calls=calls)
            elif kind in ("hi", "fruit", "done", "quote", "released"):
                said = {
                    "hi": "hi",
                    "fruit": fruit_for(user_text),
                    "done": "both recorded",
                    "quote": quote(returned),
                    "released": "released",
                }[kind]
                reply = AIMessage([*signed, {"type": "text", "text": said}] if spare else said)
            elif kind == "tool_call" and MODE == "direct":
                # Direct mode has no tools: the typed answer comes back as JSON text.
                log("request", reply="final", text=user_text[:40])
                reply = AIMessage(json.dumps(weather(user_text)))
            elif kind in ("tool_call", "read", "release"):
                reply = AIMessage(
                    signed if spare else "",
                    tool_calls=[
                        # c1, c3: the output call that ends the run is c2.
                        {"name": name, "args": args, "id": f"c{2 * number + 1}-{PHASE}"}
                        for number, (name, args) in enumerate(tool_calls(user_text))
                    ],
                )
            else:
                reply = AIMessage(
                    "",
                    tool_calls=[{"name": outputs[0], "args": weather(user_text), "id": "c2"}],
                )
            return ChatResult(generations=[ChatGeneration(message=reply)])

    return LangChainAdapter(
        Scripted(root_async_client=object()),
        fallback_models=[Scripted(root_async_client=object())] if spare else (),
        codemode=VARIANT == "codemode_python",
    )


def fake_a2a_agent() -> None:
    """An A2A agent that echoes, in place of the adapter's send over HTTP: each message is an
    effect the tests count, with the context it came on. It can cut the run's power before it
    answers."""
    from kedi.a2a.protocol import A2ARemoteResult
    from kedi.agent_adapter.adapters.a2a import A2AAdapter

    async def send(self: Any, connection: Any, prompt: str, **sent: Any) -> Any:
        log("effect", tool="a2a", prompt=prompt[:20], context=sent["context_id"])
        if "fruit" in prompt:
            crash_at("a2a_fruit")
        return A2ARemoteResult(
            text=f"echo:{prompt}",
            data=None,
            task_id=f"task-{len(prompt)}",
            context_id="context-1",
            state="completed",
        )

    A2AAdapter._send_official = send  # type: ignore[method-assign]


def main() -> None:
    from kedi import app

    import kedi_durable

    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / "work").mkdir(exist_ok=True)
    (STATE / "events.jsonl").touch()
    sys.modules["harness_tools"] = sys.modules[
        "__main__"
    ]  # the program's Python block imports the tools
    if VARIANT == "media":
        os.chdir(STATE)  # media paths stay inside the working directory
        (STATE / "cat.png").write_bytes(base64.b64decode(PNG))
    if VARIANT == "skills":
        skill = STATE / ".agents" / "skills" / "weather" / "SKILL.md"
        skill.parent.mkdir(parents=True, exist_ok=True)
        skill.write_text(
            "---\nname: weather\ndescription: How to report weather.\n---\nSay sunny.\n"
        )
    if CRASH == "izmir_in_flight":
        # Izmir's artifact is made, Ankara's unit finishes and records the inventory with it,
        # and the process dies before Izmir's unit is recorded.
        from kedi.artifacts.manager import ArtifactManager

        made = ArtifactManager._store_serialized

        def slow(self: Any, value: Any, *a: Any, **kw: Any) -> Any:
            handle = made(self, value, *a, **kw)
            if "Izmir:" in str(value):
                time.sleep(1.5)
                crash_at("izmir_in_flight")
            return handle

        ArtifactManager._store_serialized = slow  # type: ignore[method-assign]
    if CRASH in ("after_approval", "after_hook"):
        # The process dies with the approval on disk, before the call it decides starts, or with
        # the hook event on disk (the AT-th of them), inside the call it came with.
        from kedi_durable.engine import DurableRun

        record = DurableRun._record
        nth = itertools.count(1)

        def recorded(self: Any, unit: Any, *a: Any) -> Any:
            future = record(self, unit, *a)
            if unit.kind == CRASH.removeprefix("after_"):
                future.result()
                if next(nth) == int(os.environ.get("AT", "1")):
                    crash_at(CRASH)
            return future

        DurableRun._record = recorded  # type: ignore[method-assign]
    if CRASH == "turn_work":
        # The process dies once the name a turn's agent gave its work is on disk...
        from kedi_durable.hooks import DurableHook

        named = DurableHook.turn_work

        async def turn_work(self: Any, notes: Any) -> None:
            await named(self, notes)
            crash_at("turn_work")

        DurableHook.turn_work = turn_work  # type: ignore[method-assign]
    if CRASH == "turn_follows":
        # ... or when a later attempt is about to follow that work.
        from kedi.agent_adapter.adapters import a2a

        async def follow(*a: Any, **kw: Any) -> None:
            crash_at("turn_follows")

        a2a._recover_observation = follow
    if CRASH == "after_artifact":
        # The process dies after Kedi wrote the artifact, before the unit that made it is recorded.
        from kedi.artifacts.manager import ArtifactManager

        for name in ("_store_serialized", "_register_streamed"):
            original = getattr(ArtifactManager, name)

            def made(self: Any, *a: Any, _original: Any = original, **kw: Any) -> Any:
                handle = _original(self, *a, **kw)
                crash_at("after_artifact")
                return handle

            setattr(ArtifactManager, name, made)
    program = STATE / f"{RUN_ID}.kedi"
    program.write_text(SOURCES[VARIANT] if VARIANT in SOURCES else os.environ["PROGRAM"])
    modules = MODULES.get(VARIANT) or json.loads(os.environ.get("MODULES", "{}"))
    for name, text in modules.items():
        (STATE / name).write_text(text)
    build = {
        "pydantic": pydantic_adapter,
        "langchain": langchain_adapter,
        "jsonrpc": jsonrpc_adapter,
        "native": native_adapter,
    }.get(ADAPTER, pydantic_adapter)
    real = app._build_runtime_adapter

    def test_adapter(adapter: str, model: Any, **kw: Any) -> Any:
        # A test model, not a provider; an ACP or A2A agent the program names is the tests' own,
        # and so are the Claude SDK and the Codex CLI.
        own = ("acp", "a2a", "claude", "codex")
        return real(adapter, model, **kw) if adapter in own else build()

    app._build_runtime_adapter = test_adapter
    if ADAPTER == "a2a":
        fake_a2a_agent()
    if ADAPTER == "claude":
        import fake_claude_sdk

        os.environ["FAKE_CLAUDE_SESSIONS"] = str(STATE / "claude-sessions")
        sys.modules["claude_agent_sdk"] = fake_claude_sdk
    if ADAPTER == "codex":
        import fake_codex

        fake_codex.install(STATE / "codex-threads")
    if "parallel" in VARIANT:
        from kedi.engine import ThreadEngine

        original = app.compile_program

        def with_engine(*a: Any, **kw: Any) -> Any:
            kw.setdefault("engine", ThreadEngine(2))
            return original(*a, **kw)

        app.compile_program = with_engine
    outcome: dict[str, Any] = {"phase": PHASE}
    if os.environ.get("PLAIN"):
        _, outcome["result"] = app.run_program_cli(
            str(program), adapter=ADAPTER, model=None, mode=MODE
        )
        print("OUTCOME " + json.dumps(outcome), flush=True)
        os._exit(0)
    try:
        result = kedi_durable.run(
            program,
            run_id=RUN_ID,
            journal=STATE / "journal.sqlite",
            interrupted_tools=os.environ.get("POLICY") or None,  # type: ignore[arg-type]
            divergence=os.environ.get("DIVERGENCE", "strict"),  # type: ignore[arg-type]
            go_back=bool(os.environ.get("GO_BACK")),
            # A harness is selected in the program, unless DEFAULT makes it the run's own.
            adapter=os.environ.get("DEFAULT")
            or (ADAPTER if ADAPTER == "langchain" else "pydantic"),
            mode=MODE,
            keep_artifacts=bool(os.environ.get("KEEP_ARTIFACTS")),
            artifact_expiry=os.environ.get("ARTIFACT_EXPIRY"),
        )
        from kedi import _durability

        outcome["hook_left_installed"] = _durability._active() is not None
        outcome.update(
            result=result.result,
            resumed=result.resumed,
            replayed=result.counts.replayed,
            live=result.counts.live,
            rerun_interrupted=result.counts.rerun_interrupted,
        )
    except BaseException as error:  # noqa: BLE001 - reported to the test
        outcome["error"] = f"{type(error).__name__}: {' '.join(str(error).split())[-700:]}"
        if os.environ.get("TRACE"):
            traceback.print_exc()
    print("OUTCOME " + json.dumps(outcome), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
