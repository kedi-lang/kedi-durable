from __future__ import annotations

from pathlib import Path

import pytest
from kedi.errors import KediExecutionError
from kedi.lang.parser import parse_program

from kedi_durable import seam
from kedi_durable.engine import DurableError, DurableRun
from kedi_durable.program import program_files, refuse_unsupported
from kedi_durable.runner import ProgramChanged, run
from kedi_durable.store import Journal

HELPER = "> profile: helper:\n  > instructions: Be brief.\n"


@pytest.mark.parametrize(
    ("source", "what"),
    [
        (f"{HELPER}> session [chat]: helper:\n  >> Greet the user.\n> close: chat\n", "> session"),
        ("[s: Stream[str]] << Tell a story\n= <s>\n", "Stream["),
        ("> settings:\n  early_fields: enabled\n[a] << hi\n", "early_fields"),
        ("> settings:\n  realtime: enabled\n", "realtime"),
        ("> profile: lead:\n    > subagent: helper\n", "> subagent:"),
        (f"{HELPER}> task [t]: helper:\n    >> The issue is [x: str].\n", "> task"),
        ("> use: get_weather\n>> The forecast is [weather @get_weather].\n", "tool capture"),
        ("[speech: Audio] << Say hello\n= <speech>\n", "Audio"),
        (">> Say [speech: list[Audio]].\n", "Audio"),
        (">> Tell [s: `Stream[str]`].\n", "Stream["),
        ("@f(x: str) -> Stream[str]:\n  = <x>\n", "Stream["),
        ("[a @get_weather] << hi\n", "tool capture"),
        ("> history:\n    enabled: true\n    compaction_mode: native\n", "native compaction"),
        ("> history:\n    enabled: true\n    compaction_mode: `MODE`\n", "native compaction"),
        ("> profile: coder:\n    > codemode: enabled\n", "code mode"),
        ("> codemode:\n    preload_tools: lookup\n", "code mode"),
    ],
)
def test_programs_using_what_is_not_durable_are_refused_before_any_request(
    source: str, what: str
) -> None:
    with pytest.raises(DurableError, match="not durable yet") as info:
        refuse_unsupported(Path("p.kedi"), parse_program(source))
    assert what in str(info.value)


@pytest.mark.parametrize(
    "source",
    [
        "[a] << Say hi\n= <a>\n",
        # Decisions that are the same on every attempt are durable as they are.
        "> approval: allow\n> hooks: disabled\n[a] << hi\n",
        "> approval: deny\n[a] << hi\n",
        "> codemode: disabled\n[a] << hi\n",
        "> history:\n    enabled: true\n    compaction_mode: disabled\n",
        # Names that a prompt, a comment or Python only mentions.
        "# > task or Stream[str]\n[a] << What is a \\> session?\n= `'Stream[str]'`\n",
        "~Clip(sound: Audio)\n@f(x: Audio) -> str:\n  = `'a'`\n",
        # Approval handlers, judges, hooks and guards: their decisions are recorded.
        "> approval: `approve`\n> hooks:\n    pre_tool_use: `check`\n> guards:\n    pre_tool_use: kind\n",
    ],
)
def test_a_plain_program_passes(source: str) -> None:
    refuse_unsupported(Path("p.kedi"), parse_program(source))


def test_the_first_line_that_is_not_durable_is_named() -> None:
    source = "[a] << hi\n> codemode: enabled\n> settings:\n  realtime: enabled\n"
    with pytest.raises(DurableError, match=r"p\.kedi:2 uses code mode"):
        refuse_unsupported(Path("p.kedi"), parse_program(source))


def test_an_imported_module_is_checked_and_is_part_of_the_program(tmp_path: Path) -> None:
    """The check reads every module the program imports, through other modules too, and an
    edit to one is an edit to the program."""
    (tmp_path / "inner.kedi").write_text("@ask(x: str) -> str:\n  = <x>\n> export:\n  ask\n")
    (tmp_path / "outer.kedi").write_text("> import: inner\n> export:\n  ask\n")
    program = tmp_path / "p.kedi"
    program.write_text("> import: outer\n= done\n")
    assert list(program_files(program)) == ["p.kedi", "outer.kedi", "inner.kedi"]
    first = run(program, run_id="r", journal=tmp_path / "j.sqlite")
    assert first.result == "done"
    (tmp_path / "inner.kedi").write_text("@ask(x: str) -> str:\n  = <x>!\n> export:\n  ask\n")
    with pytest.raises(ProgramChanged, match="^inner.kedi changed since run 'r' last ran"):
        run(program, run_id="r", journal=tmp_path / "j.sqlite")
    (tmp_path / "inner.kedi").write_text(
        "@ask(x: str) -> str:\n  [s: Stream[str]] << Tell <x>\n  = <s>\n> export:\n  ask\n"
    )
    with pytest.raises(DurableError, match="inner.kedi:2 uses a streamed output"):
        run(program, run_id="r2", journal=tmp_path / "j.sqlite")


def test_a_python_module_that_is_not_installed_is_part_of_the_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever imports it: the prelude, a block, another module, a function that has not run."""
    monkeypatch.syspath_prepend(str(tmp_path / "lib"))
    for name, text in {
        "p.kedi": "```\nimport json, helpers\nfrom pack import tools\n```\n"
        "@ask() -> str:\n  ```\n  import inner\n  ```\n  = `helpers.name() + tools.NAME`\n= <ask()>\n",
        "lib/helpers.py": "import pytest\ndef name():\n    import lazy\n    return lazy.NAME\n",
        "lib/lazy.py": "NAME = 'a'\n",
        "lib/pack/__init__.py": "",
        "lib/pack/tools.py": "from . import names\nfrom .names import NAME\nfrom .names import *\n",
        "lib/pack/names.py": "NAME = 'b'\n",
        "lib/pack/unused.py": "",
        "lib/unused.py": "",
        "inner.py": "import nowhere\n",  # beside the program, not on the path
    }.items():
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
    program = tmp_path / "p.kedi"
    assert list(program_files(program)) == [
        "p.kedi",
        "inner.py",
        "lib/helpers.py",
        "lib/lazy.py",
        "lib/pack/__init__.py",
        "lib/pack/names.py",
        "lib/pack/tools.py",
    ]
    program.write_text(program.read_text().replace("  ```\n  import inner\n  ```\n", ""))
    assert run(program, run_id="r", journal=tmp_path / "j.sqlite").result == "ab"
    (tmp_path / "lib/pack/names.py").write_text("NAME = 'c'\n")
    (tmp_path / "lib/unused.py").write_text("X = 1\n")
    with pytest.raises(ProgramChanged, match="^lib/pack/names.py changed since run 'r' last ran"):
        run(program, run_id="r", journal=tmp_path / "j.sqlite")


def test_a_module_that_cannot_be_found_stops_the_run(tmp_path: Path) -> None:
    program = tmp_path / "p.kedi"
    program.write_text("> import: missing_module\n= done\n")
    with pytest.raises(DurableError, match="imports 'missing_module', which a durable run cannot"):
        run(program, run_id="r", journal=tmp_path / "j.sqlite")


def test_the_harness_adapters_start_inside_a_durable_run(tmp_path: Path) -> None:
    """Claude, an ACP agent and an A2A agent pass the seam, turn by turn: none is refused."""
    from kedi.agent_adapter.adapters.a2a import A2AAdapter
    from kedi.agent_adapter.adapters.acp import ACPAdapter
    from kedi.agent_adapter.adapters.claude import ClaudeAdapter

    seam.install()
    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        durable = DurableRun(journal, "r", {}, lambda: "")
        seam.activate(durable)
        try:
            for adapter in (ClaudeAdapter, ACPAdapter, A2AAdapter):
                adapter()
        finally:
            seam.deactivate(durable)


def test_a_package_adapter_with_a_python_class_refuses_to_start_inside_a_durable_run(
    tmp_path: Path,
) -> None:
    """A package's JSON-RPC bridge is durable turn by turn; its Python adapter class does not
    pass the seam."""
    from kedi.packages.adapters import PackageAdapter

    seam.install()
    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        durable = DurableRun(journal, "r", {}, lambda: "")
        PackageAdapter("pkg", "agent", "agent", class_path="pkg.module:Agent")  # no run: fine
        seam.activate(durable)
        try:
            PackageAdapter("pkg", "bridge", "agent", command=("node", "bridge.js"))
            with pytest.raises(DurableError, match="Python adapter class is not durable yet"):
                PackageAdapter("pkg", "agent", "agent", class_path="pkg.module:Agent")
        finally:
            seam.deactivate(durable)


def test_a_direct_mode_tool_call_is_refused_at_the_hook(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from kedi_durable.engine import DurableRun
    from kedi_durable.hooks import DurableHook
    from kedi_durable.store import Journal

    call = SimpleNamespace(
        mode="direct",
        name="get_weather",
        adapter="pydantic",
        args={},
        frames=(),
        call_id=None,
        risk="read_only",
    )
    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        _, recorded = journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        run = DurableRun(journal, "r", recorded, lambda: "site")
        with pytest.raises(DurableError, match="direct-mode @ call to get_weather"):
            DurableHook(lambda: run).tool_call_sync(call, lambda: None)
        assert run.stopped is not None


def test_a_resume_with_other_package_versions_stops_unless_lenient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run's records hold objects of Kedi, Pydantic and the adapter: another version of one
    stops a strict resume and warns on a lenient one. A run recorded before versions were noted
    names them as unknown. The result of a finished run is read by any version."""
    from kedi_durable import runner

    program = tmp_path / "p.kedi"
    program.write_text("```\nimport os\n```\n`os.environ['READY']`\n= done\n")
    journal = tmp_path / "j.sqlite"
    real = runner.versions()
    assert {"kedi", "pydantic", "pydantic-ai-slim", "langchain-core", "kedi-durable"} <= set(real)
    monkeypatch.setattr(runner, "versions", lambda: {**real, "kedi": "0.0.0"})
    for run_id in ("r", "ended"):
        with pytest.raises(KediExecutionError, match="READY"):
            run(program, run_id=run_id, journal=journal)
    monkeypatch.setenv("READY", "1")
    assert run(program, run_id="ended", journal=journal).result == "done"
    monkeypatch.setattr(runner, "versions", lambda: real)
    with Journal(journal, fullfsync=False) as store:
        before = store.runs()
        assert run(program, run_id="ended", journal=store).result == "done"
        with pytest.raises(runner.RunChanged):
            run(program, run_id="r", journal=store)
        assert store.runs() == before  # neither start ran, and neither left a trace
    with pytest.raises(runner.RunChanged, match=rf"kedi 0\.0\.0 \(now {real['kedi']}\)"):
        run(program, run_id="r", journal=journal)
    lenient = run(program, run_id="r", journal=journal, divergence="lenient")
    assert lenient.result == "done"
    assert "started with kedi 0.0.0" in capsys.readouterr().err

    monkeypatch.setattr(runner, "versions", dict)
    monkeypatch.delenv("READY")
    with pytest.raises(KediExecutionError, match="READY"):
        run(program, run_id="old", journal=journal)
    monkeypatch.setattr(runner, "versions", lambda: real)
    with pytest.raises(runner.RunChanged, match=r"kedi unknown \(now "):
        run(program, run_id="old", journal=journal)


def test_an_auto_procedure_runs_durably_only_once_generated(tmp_path: Path) -> None:
    """Kedi generates a `> auto:` procedure outside the run's records, so a run that would
    generate one stops first; once it is generated and validated, it is ordinary code."""
    from kedi.codegen.manager import CodegenManager
    from kedi.codegen.mock_agents import MockPassingAgent

    from kedi_durable import runner

    program = tmp_path / "p.kedi"
    program.write_text(
        "@echo(x: str) -> str:\n  > auto:\n    Return x unchanged.\n= <`echo('a')`>\n"
    )
    journal = tmp_path / "j.sqlite"
    with pytest.raises(DurableError, match="the `> auto:` procedure echo is not generated yet"):
        run(program, run_id="r", journal=journal)
    manager = CodegenManager(MockPassingAgent())
    manager.write_cache(program, "echo", "", "@echo(x: str) -> str:\n  = <x>\n", validated=True)
    assert run(program, run_id="r", journal=journal).result == "a"
    # The generated code is part of the program: generating it again is an edit.
    manager.write_cache(program, "echo", "", "@echo(x: str) -> str:\n  = <x>!\n", validated=True)
    with pytest.raises(runner.ProgramChanged):
        run(program, run_id="r", journal=journal)

    module = tmp_path / "helpers.kedi"
    module.write_text(
        "@shout(x: str) -> str:\n  > auto:\n    Return x in capitals.\n> export:\n  shout\n"
    )
    outer = tmp_path / "outer.kedi"
    outer.write_text("> import: helpers\n= done\n")
    with pytest.raises(DurableError, match="helpers.kedi: the `> auto:` procedure shout"):
        run(outer, run_id="r2", journal=journal)
