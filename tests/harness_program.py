"""One durable Kedi run in a subprocess the tests can kill.

python harness_program.py <adapter> <variant> <state-dir> <run-id>

Environment:
- PHASE: a label written into every event.
- CRASH: none | tool_before_effect | tool_after_effect | after_tool_checkpoint | between_calls |
  parallel_same_y | loop_second | second_tool.
- POLICY: rerun | ask. DIVERGENCE: strict | lenient.

The model is scripted and every effect is logged, so the tests can count what was sent again and
what ran twice. Output: one line, ``OUTCOME {json}``.
"""

from __future__ import annotations

import json
import os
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


TOOLS = "```\nfrom harness_tools import lookup, record\n```\n"

SOURCES = {
    "base": (
        TOOLS +
        "~Weather(summary: str, temp: int)\n> history: enabled\n> use: lookup\n"
        "[a] << Say hi\n[w: Weather] << Weather in Ankara?\n= <a> / <`w.summary`> / <`w.temp`>\n"
    ),
    "base_allow": (
        TOOLS +
        "~Weather(summary: str, temp: int)\n> history: enabled\n> approval: allow\n> use: lookup\n"
        "[a] << Say hi\n[w: Weather] << Weather in Ankara?\n= <a> / <`w.summary`> / <`w.temp`>\n"
    ),
    "edit": (
        TOOLS +
        "~Weather(summary: str, temp: int)\n> history: enabled\n> use: lookup\n"
        "[a] << Say hi\n[w: Weather] << Weather in Izmir?\n= <a> / <`w.summary`> / <`w.temp`>\n"
    ),
    "shifted": (
        TOOLS +
        "~Weather(summary: str, temp: int)\n> history: enabled\n> use: lookup\n"
        "[z] = `'unused'`\n"
        "[a] << Say hi\n[w: Weather] << Weather in Ankara?\n= <a> / <`w.summary`> / <`w.temp`>\n"
    ),
    "parallel_same": TOOLS + "[x] << Name a fruit\n[y] << Name a fruit\n= <x> / <y>\n",
    "loop": (
        TOOLS +
        "[out: list[str]] = `[]`\n"
        "> loop [city]: `['Oslo', 'Lima']`:\n"
        "  [s] << Name a fruit for <city>\n"
        "  `out.append(s)`\n"
        "= `' / '.join(out)`\n"
    ),
    "clock": "```\nimport time\n```\n[t] = `str(time.time_ns())`\n[a] << Say hi at <t>\n[b] << Name a fruit for Oslo, after <a>\n= <a> / <b>\n",
    "budget": "> budget:\n    request_limit: 2\n[a] << Say hi\n[b] << Name a fruit for Oslo, after <a>\n[c] << Name a fruit for Lima, after <b>\n= <a> / <b> / <c>\n",
    "plain": "[a] << Say hi\n[b] << Name a fruit for Oslo, after <a>\n= <a> / <b>\n",
    "typed": "~Weather(summary: str, temp: int)\n[a] << Say hi\n[w: Weather] << Weather in Ankara?\n= <a> / <`w.summary`> / <`w.temp`>\n",
    "two_tools": TOOLS + "> use: record\n[r] << Record entries 1 and 2\n= <r>\n",
}


def reply_kind(user_text: str, has_tool_return: bool) -> str:
    if "fruit" in user_text:
        return "fruit"
    if "Say hi" in user_text:
        return "hi"
    if "Record entries" in user_text:
        return "done" if has_tool_return else "record_two"
    return "final" if has_tool_return else "tool_call"


def site() -> str:
    from kedi_durable.engine import current_unit

    unit = current_unit()
    return unit.key if unit is not None else ""


class Transient(Exception):
    """A provider error Kedi retries (it carries an HTTP status)."""

    status_code = 503


def on_request(kind: str, user_text: str) -> None:
    log("request", reply=kind, text=user_text[:40])
    marker = STATE / "failed-once"
    if os.environ.get("FAIL_ONCE") and kind == "fruit" and "Oslo" in user_text and not marker.exists():
        marker.write_text("1")
        log("transient")
        raise Transient("503 from the scripted provider")
    if os.environ.get("SLOW") and kind == "hi":
        log("slow")
        time.sleep(float(os.environ["SLOW"]))
    if kind == "fruit":
        crash_at("fruit")
    if kind == "fruit" and "parallel" in VARIANT and "raw invoke y" in site():
        time.sleep(0.4)  # site x finishes and is recorded; site y is in flight when the run dies
        crash_at("parallel_same_y")
    if kind == "tool_call":
        crash_at("between_calls")
    if kind == "final":
        crash_at("after_tool_checkpoint")
    if kind == "fruit" and "Lima" in user_text:
        crash_at("loop_second")


def fruit_for(user_text: str) -> str:
    for city in ("Oslo", "Lima"):
        if city in user_text:
            return f"fig-{city}-{PHASE}"
    return f"apple-{PHASE}-{time.monotonic_ns() % 1000}"


def pydantic_adapter() -> Any:
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    from kedi.agent_adapter.adapters.pydantic import PydanticAdapter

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
        if kind == "record_two":
            return ModelResponse(
                parts=[
                    ToolCallPart("record", {"id": 1, "usage": "a"}),
                    ToolCallPart("record", {"id": 2, "usage": "a"}),
                ]
            )
        if kind in ("hi", "fruit", "done"):
            text = {"hi": "hi", "fruit": fruit_for(user_text), "done": "both recorded"}[kind]
            if info.output_tools:
                tool = info.output_tools[0]
                schema = json.dumps(tool.parameters_json_schema)
                key = "response" if "response" in schema else "value"
                return ModelResponse(parts=[ToolCallPart(tool.name, {key: text})])
            return ModelResponse(parts=[TextPart(text)])
        if MODE == "direct" and kind == "tool_call":
            # Direct mode has no tools: the typed answer comes back as JSON text.
            log("request", reply="final", text=user_text[:40])
            return ModelResponse(parts=[TextPart('{"summary": "sunny", "temp": 21}')])
        if kind == "tool_call":
            city = "Izmir" if "Izmir" in user_text else "Ankara"
            return ModelResponse(parts=[ToolCallPart("lookup", {"city": city})])
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {"summary": "sunny", "temp": 21})]
        )

    return PydanticAdapter(FunctionModel(model), name="kedi-durable-harness")


def langchain_adapter() -> Any:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from kedi.agent_adapter.adapters.langchain.adapter import LangChainAdapter

    class Scripted(BaseChatModel):
        names: list[str] = []

        @property
        def _llm_type(self) -> str:
            return "scripted"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "Scripted":
            names = [
                getattr(t, "name", None)
                or (t.get("function", {}).get("name") if isinstance(t, dict) else None)
                or getattr(t, "__name__", "?")
                for t in tools
            ]
            return Scripted(names=names)

        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> Any:
            last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
            user_text = str(messages[last_human].content)
            tool_return = any(
                isinstance(m, ToolMessage) and m.name in ("lookup", "record")
                for m in messages[last_human + 1 :]
            )
            kind = reply_kind(user_text, tool_return)
            on_request(kind, user_text)
            internal = ("lookup", "record", "read_artifact", "search_artifacts", "release_artifact", "run_artifact_code")
            outputs = [n for n in self.names if n not in internal]
            if kind == "record_two":
                reply = AIMessage(
                    "",
                    tool_calls=[
                        {"name": "record", "args": {"id": 1, "usage": "a"}, "id": "r1"},
                        {"name": "record", "args": {"id": 2, "usage": "a"}, "id": "r2"},
                    ],
                )
            elif kind in ("hi", "fruit", "done"):
                reply = AIMessage({"hi": "hi", "fruit": fruit_for(user_text), "done": "both recorded"}[kind])
            elif kind == "tool_call":
                city = "Izmir" if "Izmir" in user_text else "Ankara"
                reply = AIMessage("", tool_calls=[{"name": "lookup", "args": {"city": city}, "id": "c1"}])
            else:
                reply = AIMessage(
                    "", tool_calls=[{"name": outputs[0], "args": {"summary": "sunny", "temp": 21}, "id": "c2"}]
                )
            return ChatResult(generations=[ChatGeneration(message=reply)])

    return LangChainAdapter(Scripted())


def main() -> None:
    import kedi.app as app

    import kedi_durable

    STATE.mkdir(parents=True, exist_ok=True)
    sys.modules["harness_tools"] = sys.modules["__main__"]  # the program's Python block imports the tools
    program = STATE / f"{RUN_ID}.kedi"
    program.write_text(SOURCES[VARIANT])
    build = pydantic_adapter if ADAPTER == "pydantic" else langchain_adapter
    app._build_runtime_adapter = lambda adapter, model, **kw: build()  # test model, not a provider
    if "parallel" in VARIANT:
        from kedi.engine import ThreadEngine

        original = app.compile_program

        def with_engine(*a: Any, **kw: Any) -> Any:
            kw.setdefault("engine", ThreadEngine(2))
            return original(*a, **kw)

        app.compile_program = with_engine
    outcome: dict[str, Any] = {"phase": PHASE}
    try:
        result = kedi_durable.run(
            program,
            run_id=RUN_ID,
            journal=STATE / "journal.sqlite",
            interrupted_tools=os.environ.get("POLICY") or None,  # type: ignore[arg-type]
            divergence=os.environ.get("DIVERGENCE", "strict"),  # type: ignore[arg-type]
            adapter=ADAPTER,
            mode=MODE,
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
        outcome["error"] = f"{type(error).__name__}: {' '.join(str(error).split())[-300:]}"
        if os.environ.get("TRACE"):
            traceback.print_exc()
    print("OUTCOME " + json.dumps(outcome), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
