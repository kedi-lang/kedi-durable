"""A run goes on with a program that was edited: what finished before the first step that changed
stays done, and nothing that finished after it is done twice before somebody says so."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from starts import SEND, Folder, Start

pytestmark = pytest.mark.skipif("sys.platform == 'win32'", reason="a start is a fork")

PROGRAM = f"""```{SEND}```
[a] << first
`send(a)`
> loop [i]: `range(2)`:
  [x] << mail <i>
  `send(x)`
`jsn.dumps(1)`
= done
"""
SENT = ["ok: first", "ok: mail 0", "ok: mail 1"]
THE_LOOP = "Python at line 8 (range(2)); Python at line 10 (send(x)) (2 times)"
Edit = Callable[[str], str]


@pytest.fixture
def stopped(tmp_path: Path) -> Folder:
    """A run that sent three mails, and stopped at a typo in its next line."""
    made = Folder(tmp_path / "program", PROGRAM)
    first = made.start()
    assert first.sent == SENT and "NameError" in (first.error or ""), first.stderr
    return made


def mended(folder: Folder, edit: Edit, **options: bool) -> Start:
    folder.program = edit(folder.program.replace("jsn.dumps(1)", "str(1)"))
    return folder.start(divergence="lenient", **options)


@pytest.mark.parametrize(
    ("edit", "more"),
    [
        pytest.param(lambda text: text, [], id="the_line_that_failed"),
        pytest.param(lambda text: text.replace("`send(a)`\n", ""), [], id="one_taken_out"),
        pytest.param(
            lambda text: text.replace("= done", "`send('the end')`\n= done"),
            ["the end"],
            id="one_added_at_the_end",
        ),
        pytest.param(
            lambda text: text.replace("= done", "@last() -> str:\n  = done\n= <last()>"),
            [],
            id="a_procedure_added",
        ),
        pytest.param(
            lambda text: text.replace("    return", "return").replace(
                "def send", "import json as jsn\ndef send"
            ),
            [],
            id="the_block",
        ),
    ],
)
def test_what_had_finished_stays_done(stopped: Folder, edit: Edit, more: list[str]) -> None:
    again = mended(stopped, edit)
    assert (again.result, again.sent, again.asked) == ("done", [*SENT, *more], []), again.stderr


@pytest.mark.parametrize(
    ("edit", "repeats", "sent"),
    [
        pytest.param(
            lambda text: text.replace("<< first", "<< one"),
            f"Python at line 7 (send(a)); {THE_LOOP}; 3 model requests",
            ["ok: one", "ok: mail 0", "ok: mail 1"],
            id="the_first_prompt",
        ),
        pytest.param(
            lambda text: text.replace("> loop", "`send('and')`\n> loop"),
            f"{THE_LOOP}; 2 model requests",
            ["and", "ok: mail 0", "ok: mail 1"],
            id="a_line_between",
        ),
        pytest.param(
            lambda text: text.replace("range(2)", "range(3)"),
            f"{THE_LOOP}; 2 model requests",
            ["ok: mail 0", "ok: mail 1", "ok: mail 2"],
            id="the_header_of_the_loop",
        ),
        pytest.param(  # the first item has what follows that line: only the second one
            lambda text: text.replace("  `send(x)`\n", "  `send(x)`\n  `str(x)`\n"),
            "Python at line 10 (send(x)); 1 model request",
            ["ok: mail 1"],
            id="a_line_in_the_loop",
        ),
        pytest.param(
            lambda text: text.replace("send(a)", "send(a + '!')"),
            f"Python at line 7 (send(a)); {THE_LOOP}; 2 model requests",
            ["ok: first!", "ok: mail 0", "ok: mail 1"],
            id="a_line_that_sent_one_itself",
        ),
    ],
)
def test_what_comes_after_a_change_is_done_again_once_somebody_says_so(
    stopped: Folder, edit: Edit, repeats: str, sent: list[str]
) -> None:
    for _ in range(2):  # (the question stays the same)
        asked = mended(stopped, edit)
        said = f"These had finished, and run again then: {repeats}. Look at what that did."
        assert (asked.sent, asked.asked) == (SENT, []) and said in (asked.error or ""), asked.error
        edit = lambda text: text  # noqa: E731
    agreed = mended(stopped, edit, go_back=True)
    assert (agreed.result, agreed.sent) == ("done", [*SENT, *sent]), agreed.stderr
    assert agreed.stderr.count("run again then") == 1, agreed.stderr
    later = stopped.start()  # and no later start comes back to that
    assert (later.result, later.sent) == ("done", agreed.sent)


def test_a_line_that_came_back_has_its_record(stopped: Folder) -> None:
    """It was not there as the last line ran, which knows nothing of it then."""
    text = stopped.program
    out = text.replace("`send(a)`\n", "").replace("`jsn", "`send('last')`\n`jsn")
    stopped.program = out
    assert stopped.start(divergence="lenient").sent == [*SENT, "last"]
    stopped.program = text.replace("`jsn", "`send('last')`\n`str").replace("str.dumps", "str")
    asked = stopped.start(divergence="lenient")
    assert "(send('last')). Look at" in (asked.error or "") and asked.sent == [*SENT, "last"]
    agreed = stopped.start(divergence="lenient", go_back=True)
    assert (agreed.result, agreed.sent) == ("done", [*SENT, "last", "last"]), agreed.stderr


TOOLS = f"""```{SEND}```
> import: lib/notes
@note(x: str) -> str:
  `send(x)`
  [f] << about <x>
  = <f>
> approval: allow
> use: note
[r] << CALL note {{"x": "1"}} CALL note {{"x": "2"}}
`send(last(r))`
`jsn.dumps(1)`
= done
"""
MODULE = "> export:\n  last\n@last(text: str) -> str:\n  [x] << the last word\n  = <x>\n"


@pytest.fixture
def with_tools(tmp_path: Path) -> Folder:
    made = Folder(tmp_path / "program", TOOLS, {"lib/notes.kedi": MODULE})
    first = made.start(mode="agent")
    assert sorted(first.sent) == ["1", "2", "ok: the last word"], first.stderr
    return made


def test_a_step_changed_in_a_tool_leaves_the_calls_and_what_they_did_before_it(
    with_tools: Folder,
) -> None:
    """The model's answer is made of what the calls return, so the line after it runs again too."""
    with_tools.program = TOOLS.replace("<< about", "<< more about").replace("jsn.dumps", "str")
    asked = with_tools.start(mode="agent", divergence="lenient")
    assert "send(last(r))" in (asked.error or "") and len(asked.sent) == 3, asked.error
    agreed = with_tools.start(mode="agent", divergence="lenient", go_back=True)
    assert agreed.result == "done" and len(agreed.sent) == 4, agreed.stderr
    assert {"more about 1", "more about 2"} < {*agreed.asked}


def test_a_line_that_had_finished_replays_whole(with_tools: Folder) -> None:
    """It called a procedure of another file, whose prompt is another one now. What it did stays
    done, and a later call of the procedure has the new prompt."""
    with_tools.program = TOOLS.replace("jsn.dumps", "str")
    with_tools.write({"lib/notes.kedi": "# a note\n" + MODULE})
    moved = with_tools.copy("moved").start(mode="agent", divergence="lenient")
    assert (moved.result, moved.asked, len(moved.sent)) == ("done", [], 3), moved.stderr
    with_tools.program = TOOLS.replace("jsn.dumps(1)", "send(last(r))")
    with_tools.write({"lib/notes.kedi": MODULE.replace("the last", "a last")})
    changed = with_tools.start(mode="agent", divergence="lenient")
    assert changed.sent[2:] == ["ok: the last word", "ok: a last word"], changed.stderr
    assert (changed.result, changed.asked) == ("done", ["a last word"])
