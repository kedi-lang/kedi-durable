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
