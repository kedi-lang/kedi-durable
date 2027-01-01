"""Programs that give in a durable run what they give in plain Kedi: whole, cut at each of their
requests and resumed, and started again once they are done.

Each of ``programs/`` is a small one of a kind that people write. What a record leaves out shows
there: which objects are one, what a unit inside another did, how a class writes itself."""

from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from kedi import app
from kedi.agent_adapter.adapters.jsonrpc import JsonRpcAdapter
from kedi.agent_adapter.adapters.langchain.adapter import LangChainAdapter
from kedi.agent_adapter.adapters.pydantic.adapter import PydanticAdapter
from kedi.errors import KediExecutionError
from kedi.lang.compiler.statement_compiler import StatementCompiler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from starts import in_its_order

import kedi_durable
from kedi_durable.store import Journal

PROGRAMS = sorted((Path(__file__).parent / "programs").glob("*.kedi"))
PARALLEL = [path for path in PROGRAMS if path.stem.startswith("tools_")]
"""Those whose model calls two tools at the same time."""


class Cut(BaseException):
    """The power goes, at a request."""


class Script:
    """Answers the requests, and cuts the run at the ``cut``-th, or at the one that asks it."""

    cuts_with: type[BaseException] = Cut

    def __init__(self) -> None:
        self.asked = 0
        self.cut: int | str = 0
        self.answered: list[str] = []

    def calls(self, prompt: str, tools: Mapping[str, Any]) -> list[tuple[str, dict[str, str]]]:
        """A request comes. The calls that the model makes for the prompt, with the schemas of
        what the tools take."""
        self.asked += 1
        if self.cut in (self.asked, prompt):
            raise self.cuts_with
        self.answered.append(prompt)
        calls = re.findall(r"(\w+)\((\w+)\)", prompt)
        if "Weather in" in prompt:
            calls = [("lookup", "Ankara")]
        return [(name, {next(iter(tools[name]["properties"])): x}) for name, x in calls]

    def __call__(self, messages: list[Any], info: AgentInfo) -> ModelResponse:
        last = max(
            i for i, m in enumerate(messages) if any(p.part_kind == "user-prompt" for p in m.parts)
        )
        prompt = " ".join(str(p.content) for p in messages[last].parts if "prompt" in p.part_kind)
        called = any(p.part_kind == "tool-return" for m in messages[last:] for p in m.parts)
        tools = {tool.name: tool.parameters_json_schema for tool in info.function_tools}
        calls = self.calls("" if called else prompt, tools)
        if calls:
            return ModelResponse(parts=[ToolCallPart(name, args) for name, args in calls])
        if info.output_tools:
            weather = {"summary": "sunny", "temp": 21}
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, weather)])
        return ModelResponse(parts=[TextPart("fig")])


class LangChainScript(BaseChatModel):
    """The same script as a model of LangChain."""

    script: Any
    tools: dict[str, Any] = {}

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **_: Any) -> LangChainScript:
        bound = [convert_to_openai_tool(tool)["function"] for tool in tools]
        schemas = {tool["name"]: tool["parameters"] for tool in bound}
        return LangChainScript(script=self.script, tools=schemas)

    def _generate(self, messages: Any, *_: Any, **__: Any) -> ChatResult:
        last = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        called = any(isinstance(m, ToolMessage) for m in messages[last:])
        calls = self.script.calls("" if called else str(messages[last].content), self.tools)
        made = [
            {"name": name, "args": args, "id": f"{self.script.asked}-{n}"}
            for n, (name, args) in enumerate(calls)
        ]
        reply = AIMessage("" if made else "fig", tool_calls=made)
        return ChatResult(generations=[ChatGeneration(message=reply)])


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> Script:
    script = Script()
    answers_with(monkeypatch, PydanticAdapter(FunctionModel(script), name="scripted"))
    return script


def answers_with(monkeypatch: pytest.MonkeyPatch, adapter: Any) -> None:
    monkeypatch.setattr(app, "_build_runtime_adapter", lambda *_, **__: adapter)


def durable(program: Path, folder: Path, script: Script) -> Callable[..., str]:
    mode: Any = "agent" if "> use:" in program.read_text() else "direct"

    def run(run_id: str | None = None, cut: int | str = 0) -> str:
        script.asked, script.cut = 0, cut
        if run_id is None:
            return app.run_program_cli(str(program), adapter="pydantic", model=None, mode=mode)[1]
        journal = folder / "journal.sqlite"
        _not_finished(journal, run_id)
        try:
            return str(kedi_durable.run(program, run_id=run_id, journal=journal, mode=mode).result)
        except (Cut, KediExecutionError) as error:
            if script.cuts_with.__name__ not in repr(error) + str(error):
                raise
            return "cut"

    return run


def _not_finished(journal: Path, run_id: str) -> None:
    """As if the process had died as the run ended: a finished run only gives its result."""
    with Journal(journal, fullfsync=False) as store:
        for run in store.runs():
            if run.run_id == run_id:
                store.claim_run(
                    run_id, program="", files="{}", identity=run.identity, policy=run.policy
                )
                store.release_run(run_id, status="running")


def same_as_plain(program: Path, folder: Path, *, script: Script, last_only: bool = False) -> None:
    run = durable(program, folder, script)
    expected = run()
    requests = script.asked
    assert requests and [run("whole"), run("whole")] == [expected] * 2
    for cut in range(requests if last_only else 1, requests + 1):
        found = [run(f"cut-{cut}", cut), run(f"cut-{cut}"), run(f"cut-{cut}")]
        assert found == ["cut", expected, expected], f"cut at request {cut}"


@pytest.mark.parametrize("program", PROGRAMS, ids=[path.stem for path in PROGRAMS])
def test_a_program_gives_what_it_gives_in_plain_kedi(
    program: Path, tmp_path: Path, script: Script
) -> None:
    if "numpy" in program.read_text():
        pytest.importorskip("numpy")
    in_its_order(partial(same_as_plain, script=script), program, tmp_path)


@pytest.mark.parametrize("program", PARALLEL, ids=[path.stem for path in PARALLEL])
def test_tools_that_run_at_the_same_time_replay_through_langchain_too(
    program: Path, tmp_path: Path, script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    if "Weather]" in program.read_text():
        pytest.skip("the script gives typed answers on Pydantic AI")
    script.cuts_with = ConnectionError  # LangChain takes a BaseException for an answer
    answers_with(monkeypatch, LangChainAdapter(LangChainScript(script=script)))
    in_its_order(partial(same_as_plain, script=script, last_only=True), program, tmp_path)


@pytest.mark.parametrize("program", PARALLEL, ids=[path.stem for path in PARALLEL])
def test_tools_of_a_harness_that_run_at_the_same_time_replay_right_or_not_at_all(
    program: Path, tmp_path: Path, script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finished turn replays its calls one after another. Where they wrote one value in turns, a
    resume stops."""
    if "Weather]" in program.read_text():
        pytest.skip("the bridge gives no typed answers")
    bridge = [sys.executable, str(Path(__file__).with_name("native_bridge.py"))]
    answers_with(monkeypatch, JsonRpcAdapter([*bridge, str(tmp_path / "events.jsonl")]))

    def check(program: Path, folder: Path) -> None:
        run = durable(program, folder, script)
        expected = run()
        assert run("whole") == expected
        try:
            assert run("whole") == expected
        except KediExecutionError as error:
            assert "Divergence" in str(error)

    in_its_order(check, program, tmp_path)


MANY = """```
import time
LOG = []
def wait(x):
    time.sleep(0.01 * (int(x) %% 5))
```
@fetch(x: str) -> str:
  > tool:
      risk: read_only
  `wait(x)`
  `LOG.append(x)`
  = done <x>
> approval: allow
> use: fetch
[r] << Call %s
[b] << Name a fruit for Oslo, after <r>
= <`(b, LOG)[1]`>
"""


def test_more_calls_at_once_than_there_are_threads(tmp_path: Path, script: Script) -> None:
    """Units that wait for their turn hold the threads that others need for theirs."""
    program = tmp_path / "many.kedi"
    program.write_text(MANY % " ".join(f"fetch({n * 7 % 40})" for n in range(40)))
    run = durable(program, tmp_path, script)
    first = run("whole")
    assert run("whole") == first and len(json.loads(first)) == 40


@pytest.mark.parametrize("name", ["tools_assign_last", "tools_assign_total"])
def test_a_line_goes_on_once_the_value_of_the_one_before_it_is_in_its_binding(
    name: str, tmp_path: Path, script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kedi evaluates a line, and binds its value a moment later."""
    assign = StatementCompiler._assign_value

    def slowly(*args: Any) -> None:
        time.sleep(0.04)
        assign(*args)

    monkeypatch.setattr(StatementCompiler, "_assign_value", staticmethod(slowly))
    program = Path(__file__).parent / "programs" / f"{name}.kedi"
    in_its_order(partial(same_as_plain, script=script), program, tmp_path)


PICKS = """```
import os
LOG = []
```
@mark(x: str) -> Any:
  `LOG.append(x)`
  [f] << Name a fruit for <x>
  = `(f, 0)[1]`
[rows: Any] = `[{'n': 0}, {'n': 1}]`
`(LOG.append(rows[int(os.environ['PICKED'])]), mark('x'), rows[0].update(z=1))`
= <`LOG`>
"""


def test_a_line_that_runs_again_and_puts_another_row_into_a_value(
    tmp_path: Path, script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The line inside it finished, and its record has the first row there: the second one must not
    get what that held."""
    program = tmp_path / "picks.kedi"
    program.write_text(PICKS)
    run = durable(program, tmp_path, script)
    monkeypatch.setenv("PICKED", "0")
    assert run("r", 1) == "cut"
    monkeypatch.setenv("PICKED", "1")
    with pytest.raises(KediExecutionError, match="which object the record means cannot be told"):
        run("r")
    monkeypatch.setenv("PICKED", "0")
    assert run("r") == '[{"n":0,"z":1},"x"]'


REFUSES = """```
import os
import threading
ROWS = []
class Row:
    def __init__(self, n):
        self.n, self.lock = n, threading.Lock()
    def __getstate__(self):
        return {'n': self.n}
    def __setstate__(self, state):
        if os.environ.get('REFUSES'):
            raise KeyError('no such row')
        self.__init__(**state)
```
`ROWS.append(Row(1))`
[a] << Name a fruit for Oslo
`(a, vars(ROWS[0]).update(n=ROWS[0].n + 1))`
= <`str(ROWS[0].n)`>
"""


def test_a_class_that_does_not_take_its_recorded_state_stops_the_run(
    tmp_path: Path, script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = tmp_path / "refuses.kedi"
    program.write_text(REFUSES)
    run = durable(program, tmp_path, script)
    assert run("r", 1) == "cut"
    monkeypatch.setenv("REFUSES", "1")
    what = r"Row does not take its recorded state: KeyError\('no such row'\)"
    with pytest.raises(KediExecutionError, match=what):
        run("r")
    monkeypatch.delenv("REFUSES")
    assert run("r") == "2"


KEEPER = """```
import kedi
LOG = []
def keep(row):
    LOG.append(row)
```
[row: Any] = `{'n': 0}`
@seen(event: Any) -> Any:
  `keep(row)`
  = `None`
@allowed(request: Any) -> Any:
  `keep(row)`
  = `kedi.ApprovalDecision.allow()`
@note(x: str) -> str:
  = noted <x>
> hooks:
    post_tool_use: `%s`
> approval: %s
> use: note
[r] << Call note(1)
[b] << Name a fruit for Oslo, after <r>
`(b, row.update(n=1))`
= <`LOG`> / <b>
"""


@pytest.mark.parametrize(
    ("hook", "approval", "stopped"),
    [
        ("seen", "allow", "post_tool_use hooks"),
        ("lambda event: None", "`allowed`", "approval of note"),
        ("lambda event: None", "allow", None),
    ],
)
def test_a_handler_that_puts_what_a_binding_holds_into_a_prelude_stops_the_run(
    tmp_path: Path, script: Script, hook: str, approval: str, stopped: str | None
) -> None:
    """On a resume the handler does not run, and the prelude would get a copy of the row: a later
    change of the one would not show in the other."""
    program = tmp_path / "keeper.kedi"
    program.write_text(KEEPER % (hook, approval))
    run = durable(program, tmp_path, script)
    assert run() == ("[] / fig" if stopped is None else '[{"n":1}] / fig')
    if stopped is None:
        assert run("whole") == "[] / fig"
        return
    with pytest.raises(
        KediExecutionError, match=f"{stopped} put an object that the program's 'row' holds"
    ):
        run("whole")
