"""What prompts and outputs show of lists, dicts and models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from kedi import app
from kedi.agent_adapter.adapters.pydantic.adapter import PydanticAdapter
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

import kedi_durable
from kedi_durable.store import Journal

PROGRAM = """```
from pydantic import BaseModel

class Row(BaseModel):
    x: int = 1
```
@first(rows: Any) -> Any:
  = `rows[:1]`
[rows: Any] = `[{"x": 0}]`
[row: Any] = `Row()`
[a] << By name <rows>
`rows.append({"x": 1})`
[b] << In Python <`rows`>
`rows.append({"x": 2})`
>> In a field [c] of <rows>
[n: Any] = `rows.append({"x": 3})`
[d] << By reference <<rows>>
`rows.append({"x": 4})`
>> In a field [e] of the reference <<rows>>
[n: Any] = `rows.append({"x": 5})`
[f] << A call <first(`rows`)>
[g] << A reference to a call <<first(`rows`)>>
[h] << A model <<row>>
`setattr(row, "x", 2)`
[i] << A model again <<row>>
> if: <rows> has rows
  `rows.clear()`
= <a> <b> <c> <d> <e> <f> <g> <h> <i> <rows>
"""


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The prompts of the requests that reach the model."""
    prompts: list[str] = []

    def model(messages: list[Any], info: AgentInfo) -> ModelResponse:
        prompts.append(str([p.content for m in messages for p in m.parts if "user" in p.part_kind]))
        if any(p.part_kind == "tool-return" for p in messages[-1].parts):
            return ModelResponse(parts=[TextPart("fig")])
        if info.function_tools:
            return ModelResponse(parts=[ToolCallPart(info.function_tools[0].name, {"x": "1"})])
        if not info.output_tools:
            return ModelResponse(parts=[TextPart("fig")])
        tool = info.output_tools[0]
        fields = tool.parameters_json_schema["properties"].items()
        answer = {name: True if of["type"] == "boolean" else "fig" for name, of in fields}
        return ModelResponse(parts=[ToolCallPart(tool.name, answer)])

    adapter = PydanticAdapter(FunctionModel(model), name="shown")
    monkeypatch.setattr(app, "_build_runtime_adapter", lambda *a, **kw: adapter)
    return prompts


def runs(program: str, folder: Path) -> str:
    path = folder / "p.kedi"
    path.write_text(program)
    mode: Any = "agent" if "> use:" in program else "direct"
    journal = folder / "journal.sqlite"
    return str(kedi_durable.run(path, run_id="r", journal=journal, mode=mode).result)


def test_what_a_template_shows_is_recorded(tmp_path: Path, asked: list[str]) -> None:
    whole = runs(PROGRAM, tmp_path)
    assert whole == "fig " * 9 + "[]"
    assert len(asked) == 10
    assert [runs(PROGRAM, tmp_path), runs(PROGRAM, tmp_path)] == [whole] * 2
    assert len(asked) == 10
    units = Journal(tmp_path / "journal.sqlite").units("r").values()
    labels = [unit.label for unit in sorted(units, key=lambda unit: unit.seq)]
    assert [label for label in labels if label.startswith("the text of")] == [
        f"the text of <{subject}>"
        for subject in (
            "rows", "`rows`", "rows", "<rows>", "<rows>", "first(...)", "<first(...)>", "<row>",
            "<row>", "rows", "rows",
        )
    ]  # fmt: skip


def test_a_value_that_has_no_text_fails_the_call_again(tmp_path: Path, asked: list[str]) -> None:
    program = """@look(x: str) -> str:
  > tool:
      risk: read_only
  [rows: Any] = `[None]`
  = seen <rows>
> use: look
[a] << Look
= <a>
"""
    assert [runs(program, tmp_path) for _ in range(3)] == ["fig"] * 3
    assert len(asked) == 2


def test_a_list_that_was_still_to_come_is_shown_as_it_came(
    tmp_path: Path, asked: list[str]
) -> None:
    program = """[a] << Name a fruit
[rows: Any] = `[a]`
>> A dish [dish] and a drink [drink] for <rows>
[b] << Rank <dish> and <rows>
`rows.append(b)`
= <b> <rows> <drink>
"""
    assert [runs(program, tmp_path) for _ in range(3)] == ['fig ["fig","fig"] fig'] * 3
    assert len(asked) == 3
