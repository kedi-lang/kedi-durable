"""Programs that give in a durable run what they give in plain Kedi: whole, cut at each of their
requests and resumed, and started again once they are done.

Each of ``programs/`` is a small one of a kind that people write. What a record leaves out shows
there: which objects are one, what a unit inside another did, how a class writes itself."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from kedi import app
from kedi.agent_adapter.adapters.pydantic.adapter import PydanticAdapter
from kedi.errors import KediExecutionError
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

import kedi_durable

PROGRAMS = sorted((Path(__file__).parent / "programs").glob("*.kedi"))


class Cut(BaseException):
    """The power goes, at a request."""


class Script:
    """Answers the requests, and cuts the run at the ``cut``-th."""

    def __init__(self) -> None:
        self.asked = self.cut = 0

    def __call__(self, messages: list[Any], info: AgentInfo) -> ModelResponse:
        self.asked += 1
        if self.asked == self.cut:
            raise Cut
        last = max(
            i for i, m in enumerate(messages) if any(p.part_kind == "user-prompt" for p in m.parts)
        )
        prompt = " ".join(str(p.content) for p in messages[last].parts if "prompt" in p.part_kind)
        called = any(p.part_kind == "tool-return" for m in messages[last:] for p in m.parts)
        calls = re.findall(r"(\w+)\((\w+)\)", prompt)
        if "Weather in" in prompt:
            calls = [("lookup", "Ankara")]
        if calls and not called:
            parameters = {tool.name: tool.parameters_json_schema for tool in info.function_tools}
            return ModelResponse(
                parts=[
                    ToolCallPart(name, {next(iter(parameters[name]["properties"])): x})
                    for name, x in calls
                ]
            )
        if info.output_tools:
            weather = {"summary": "sunny", "temp": 21}
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, weather)])
        return ModelResponse(parts=[TextPart("fig")])


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> Script:
    script = Script()
    adapter = PydanticAdapter(FunctionModel(script), name="scripted")
    monkeypatch.setattr(app, "_build_runtime_adapter", lambda *_, **__: adapter)
    return script


def durable(program: Path, folder: Path, script: Script) -> Callable[..., str]:
    mode: Any = "agent" if "> use:" in program.read_text() else "direct"

    def run(run_id: str | None = None, cut: int = 0) -> str:
        script.asked, script.cut = 0, cut
        if run_id is None:
            return app.run_program_cli(str(program), adapter="pydantic", model=None, mode=mode)[1]
        journal = folder / "journal.sqlite"
        try:
            return str(kedi_durable.run(program, run_id=run_id, journal=journal, mode=mode).result)
        except Cut:
            return "cut"

    return run


def same_as_plain(program: Path, folder: Path, script: Script) -> None:
    run = durable(program, folder, script)
    expected = run()
    requests = script.asked
    assert requests and [run("whole"), run("whole")] == [expected] * 2
    for cut in range(1, requests + 1):
        found = [run(f"cut-{cut}", cut), run(f"cut-{cut}"), run(f"cut-{cut}")]
        assert found == ["cut", expected, expected], f"cut at request {cut}"


@pytest.mark.parametrize("program", PROGRAMS, ids=[path.stem for path in PROGRAMS])
def test_a_program_gives_what_it_gives_in_plain_kedi(
    program: Path, tmp_path: Path, script: Script
) -> None:
    if "numpy" in program.read_text():
        pytest.importorskip("numpy")
    same_as_plain(program, tmp_path, script)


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
