from __future__ import annotations

from dataclasses import dataclass

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_core import to_jsonable_python

from kedi_durable.naming import (
    around,
    call_path,
    canonical_langchain_messages,
    canonical_pydantic_messages,
    digest_of,
    within,
)


def pydantic_digest(messages: list) -> str:
    return digest_of(canonical_pydantic_messages(to_jsonable_python(messages)))


def test_resending_the_same_pydantic_request_gives_the_same_digest() -> None:
    # Two sends of one request differ in timestamps and run ids only.
    first = [ModelRequest(parts=[UserPromptPart("hi")], run_id="run-1")]
    second = [ModelRequest(parts=[UserPromptPart("hi")], run_id="run-2")]
    assert pydantic_digest(first) == pydantic_digest(second)


def test_response_metadata_is_left_out_but_its_parts_are_kept() -> None:
    def history(text: str, model_name: str) -> list:
        return [
            ModelRequest(parts=[UserPromptPart("hi")]),
            ModelResponse(parts=[TextPart(text)], model_name=model_name),
            ModelRequest(parts=[UserPromptPart("again")]),
        ]

    assert pydantic_digest(history("a", "m1")) == pydantic_digest(history("a", "m2"))
    assert pydantic_digest(history("a", "m1")) != pydantic_digest(history("b", "m1"))


def test_tool_arguments_named_like_volatile_fields_stay_in_the_digest() -> None:
    def history(record_id: int, usage: str, timestamp: str) -> list:
        return [
            ModelResponse(
                parts=[
                    ToolCallPart(
                        "record",
                        {"id": record_id, "usage": usage, "timestamp": timestamp},
                        tool_call_id="c1",
                    )
                ]
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        "record", {"id": record_id, "metadata": usage}, tool_call_id="c1"
                    )
                ]
            ),
        ]

    base = pydantic_digest(history(1, "a", "t"))
    assert base != pydantic_digest(history(2, "a", "t"))
    assert base != pydantic_digest(history(1, "b", "t"))
    assert base != pydantic_digest(history(1, "a", "u"))


def test_langchain_message_ids_and_metadata_are_left_out_but_tool_arguments_are_kept() -> None:
    def ai(call_args: dict, message_id: str, meta: dict) -> dict:
        return {
            "type": "ai",
            "data": {
                "content": "",
                "id": message_id,
                "response_metadata": meta,
                "tool_calls": [{"name": "record", "args": call_args, "id": "r1"}],
            },
        }

    same = canonical_langchain_messages([ai({"id": 1}, "run-a", {"t": 1})])
    assert same == canonical_langchain_messages([ai({"id": 1}, "run-b", {"t": 2})])
    assert same != canonical_langchain_messages([ai({"id": 2}, "run-a", {"t": 1})])


@dataclass
class Span:
    start_byte: int


@dataclass
class Frame:
    kind: str
    label: str
    span: Span | None
    procedure_name: str | None = None


def test_call_path_names_kind_procedure_label_and_statement() -> None:
    frames = [Frame("procedure", "main", None), Frame("invoke", "raw invoke x", Span(42), "main")]
    path = call_path(frames, lambda span: f"at-{span.start_byte}" if span else "")
    assert path == "procedure::main@>invoke:main:raw invoke x@at-42"


def test_a_unit_is_found_inside_every_unit_around_it() -> None:
    """A line in a procedure that a tool calls, which a line in another procedure of a tool did."""
    program = "program::main@"
    line = f"python:{program}>python_inline::x@7#0"
    call = f"tool:{line}>>model::ask@9:call-1"
    turn = f"turn:{call}>>agent::a@3#0"
    ended = f"tool:{turn}>>0123456789abcdef#0"
    inner = f"python:{ended}>>procedure:p:p@1>python_inline::y@2#1"
    units = [line, call, turn, ended, inner]
    for place, key in enumerate(units):
        assert around(key) == units[:place]
        assert [unit for unit in units if within(key, unit)] == units[:place]
    assert around(f"wait:{call.partition(':')[2]}") == [line]
