from __future__ import annotations

from pathlib import Path

import pytest

from kedi_durable import seam
from kedi_durable.engine import DurableError, DurableRun
from kedi_durable.runner import refuse_unsupported, run
from kedi_durable.store import Journal


@pytest.mark.parametrize(
    ("source", "what"),
    [
        ("> session [chat]: helper:\n  > close\n", "> session"),
        ("[s: Stream[str]] << Tell a story\n= <s>\n", "Stream["),
        ("> settings:\n  early_fields: enabled\n[a] << hi\n", "early_fields"),
        ("> settings:\n  realtime: enabled\n", "realtime"),
        ("> profile: lead:\n    > subagent: helper\n", "> subagent:"),
        ("> task [t]: helper:\n  Look it up.\n", "> task"),
        ("> use: get_weather\n>> The forecast is [weather @get_weather].\n", "tool capture"),
        ("[speech: Audio] << Say hello\n= <speech>\n", "Audio"),
        ("> hooks:\n    pre_tool_use: `check`\n[a] << hi\n", "> hooks:"),
        ("> profile: p:\n    > hooks: enabled\n", "> hooks:"),
        ("> guards:\n    pre_tool_use: careful\n", "> guards:"),
        ("> approval: `approve`\n[a] << hi\n", "> approval:"),
        ("> approval: safe_action\n[a] << hi\n", "> approval:"),
    ],
)
def test_programs_using_what_is_not_durable_are_refused_before_any_request(
    source: str, what: str
) -> None:
    with pytest.raises(DurableError, match="not durable yet") as info:
        refuse_unsupported(Path("p.kedi"), [source])
    assert what in str(info.value)


def test_a_plain_program_passes() -> None:
    refuse_unsupported(Path("p.kedi"), ["[a] << Say hi\n= <a>\n"])
    # Decisions that are the same on every attempt are durable as they are.
    refuse_unsupported(Path("p.kedi"), ["> approval: allow\n> hooks: disabled\n[a] << hi\n"])
    refuse_unsupported(Path("p.kedi"), ["> approval: deny\n[a] << hi\n"])


def test_an_imported_module_is_checked_and_is_part_of_the_program(tmp_path: Path) -> None:
    """The check reads every module the program imports, through other modules too, and an
    edit to one is an edit to the program."""
    from kedi_durable.runner import ProgramChanged, program_files

    (tmp_path / "inner.kedi").write_text("@ask(x: str) -> str:\n  = <x>\n> export:\n  ask\n")
    (tmp_path / "outer.kedi").write_text("> import: inner\n> export:\n  ask\n")
    program = tmp_path / "p.kedi"
    program.write_text("> import: outer\n= done\n")
    assert [f.name for f in program_files(program)] == ["p.kedi", "outer.kedi", "inner.kedi"]
    first = run(program, run_id="r", journal=tmp_path / "j.sqlite")
    assert first.result == "done"
    (tmp_path / "inner.kedi").write_text("@ask(x: str) -> str:\n  = <x>!\n> export:\n  ask\n")
    with pytest.raises(ProgramChanged):
        run(program, run_id="r", journal=tmp_path / "j.sqlite")
    (tmp_path / "inner.kedi").write_text(
        "@ask(x: str) -> str:\n  [s: Stream[str]] << Tell <x>\n  = <s>\n> export:\n  ask\n"
    )
    with pytest.raises(DurableError, match="inner.kedi:2 uses a streamed output"):
        run(program, run_id="r2", journal=tmp_path / "j.sqlite")


def test_a_module_that_cannot_be_found_stops_the_run(tmp_path: Path) -> None:
    program = tmp_path / "p.kedi"
    program.write_text("> import: missing_module\n= done\n")
    with pytest.raises(DurableError, match="imports 'missing_module', which a durable run cannot"):
        run(program, run_id="r", journal=tmp_path / "j.sqlite")


def test_an_approval_question_stops_a_durable_run_and_a_denial_stays(tmp_path: Path) -> None:
    """With no > approval:, Kedi asks on a terminal and denies without one. The answer to a
    question is not recorded yet, so in a durable run a question stops the run instead."""
    from types import SimpleNamespace

    from kedi import app

    seam.install()
    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        durable = DurableRun(journal, "r", {}, lambda: "")
        seam.activate(durable)
        try:
            handler = app._cli_default_profile().approval.handler
            request = SimpleNamespace(tool_name="file_report", risk="mutating")
            handler.is_interactive = lambda: True
            with pytest.raises(DurableError, match="needs approval, and approval decisions"):
                handler(request)
            handler.is_interactive = lambda: False
            assert handler(request).decision == "deny"
        finally:
            seam.deactivate(durable)
    assert type(app._cli_default_profile().approval.handler).__name__ == "CliApprovalHandler"


def test_other_default_adapters_are_refused(tmp_path: Path) -> None:
    program = tmp_path / "p.kedi"
    program.write_text("[a] << hi\n= <a>\n")
    with pytest.raises(DurableError, match="codex adapter is not durable yet"):
        run(program, run_id="r", journal=tmp_path / "j.sqlite", adapter="codex")


def test_harness_adapters_refuse_to_start_inside_a_durable_run(tmp_path: Path) -> None:
    from kedi.agent_adapter.adapters.codex import CodexAdapter

    seam.install()
    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        durable = DurableRun(journal, "r", {}, lambda: "")
        seam.activate(durable)
        try:
            with pytest.raises(DurableError, match="Codex harness is not durable yet"):
                CodexAdapter()
        finally:
            seam.deactivate(durable)


def test_a_direct_mode_tool_call_is_refused_at_the_hook() -> None:
    from types import SimpleNamespace

    from kedi_durable.hooks import DurableHook

    durable = SimpleNamespace(name=lambda *a, **k: None)
    hook = DurableHook(lambda: durable)  # type: ignore[arg-type,return-value]
    call = SimpleNamespace(
        mode="direct",
        name="get_weather",
        adapter="pydantic",
        args={},
        frames=(),
        call_id=None,
        risk="read_only",
    )
    with pytest.raises(DurableError, match="direct-mode @ call to get_weather"):
        hook.tool_call_sync(call, lambda: None)
