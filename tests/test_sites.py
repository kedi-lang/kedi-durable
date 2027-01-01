"""How a program's statements are named: by their text, wherever they stand in the file."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kedi_durable.sites import Sites, Versions, kedi_files

PROGRAM = """\
```
LIMIT = 2
```
~City(name: str)
> profile: short:
    > model: openai/gpt-6-luna
@ask(x: str) -> str:
  [f] << Name a fruit for <x>
  = <f>
> loop [i]: `range(LIMIT)`:
  [x] << mail <i>
  `send(x)`
  `send(x)`
> if: `LIMIT > 1`:
  [c: City] << Where is <x>?
> else:
  [c: City] << Where is <x>?
= <`c.name`>, <`c.name`>
"""
FILE = "program.kedi"


def names(text: str, *, file: str = FILE, more: dict[str, str] | None = None) -> dict[str, str]:
    """The name of each statement, by its text (the second one of two alike as ``text #2``)."""
    sites, raw = Sites({file: text, **(more or {})}), text.encode()
    found: dict[str, str] = {}
    for statement in sites._statements[file]:
        said = raw[statement.start : statement.end].decode().splitlines()[0]
        while said in found:
            said += " #2"
        found[said] = statement.name
    return found


def test_every_statement_has_a_name_of_its_own() -> None:
    found = names(PROGRAM)
    assert len(set(found.values())) == len(found) == 14
    assert all(len(name) == 10 for name in found.values())


@pytest.mark.parametrize(
    "edit, renamed",
    [
        (lambda text: "# mended\n\n" + text, set()),
        (lambda text: text.replace("LIMIT = 2", "LIMIT = 3\nOTHER = 1"), set()),
        (lambda text: text.replace("gpt-6-luna", "gpt-6-terra"), set()),
        (lambda text: text.replace("  = <f>", "  # a note\n  = <f>  "), set()),
        (lambda text: text.replace("[f] << Name a fruit", "[f] << Name two"), {"[f] << Name"}),
        # What stands in a loop is done for each of its items: others, with another header.
        (lambda text: text.replace("range(LIMIT)", "range(4)"), {"> loop", "[x] <<", "`send(x)`"}),
        (lambda text: text.replace("  [x] << mail", "  [x] << a mail"), {"[x] << "}),
        # Of two alike the first one is the one that stands first.
        (lambda text: text.replace("  `send(x)`\n", "", 1), {"`send(x)` #2"}),
        (lambda text: text.replace("> if: `LIMIT > 1`", "> if: `LIMIT`"), {"> if", "[c: City]"}),
    ],
)
def test_an_edit_leaves_the_names_of_the_others(edit: Any, renamed: set[str]) -> None:
    before, after = names(PROGRAM), names(edit(PROGRAM))
    gone = {said for said, name in before.items() if name not in after.values()}
    assert all(any(said.startswith(start) for start in renamed) for said in gone), gone
    assert all(any(said.startswith(start) for said in gone) for start in renamed), gone


def test_an_edit_in_the_else_branch_leaves_the_other_one() -> None:
    edited = PROGRAM.replace(
        "> else:\n  [c: City] << Where", "> else:\n  [c: City] << Tell me where"
    )
    before, after = names(PROGRAM), names(edited)
    assert before["[c: City] << Where is <x>?"] == after["[c: City] << Where is <x>?"]


def test_a_statement_of_an_imported_file_is_another_one() -> None:
    sites = Sites({FILE: "[a] << One\n", "lib/inner.kedi": "[a] << One\n"})
    here, there = sites.name(FILE, 0, 10), sites.name("lib/inner.kedi", 0, 10)
    assert here != there and sites.has(here) and sites.has(there)
    assert not Sites({FILE: "[a] << One\n"}).has(there)


def test_a_part_of_a_statement_is_named_after_it() -> None:
    sites, last = Sites({FILE: PROGRAM}), PROGRAM.index("= <`c.name`>, <`c.name`>")
    first, second = (PROGRAM.index("`c.name`", last + n) for n in (0, 5))
    whole = sites.name(FILE, last, len(PROGRAM))
    one, two = (sites.name(FILE, at, at + 8) for at in (first, second))
    assert one.startswith(f"{whole}.") and two == f"{one}-1"
    assert sites.has(one) and sites.has(whole)


def test_a_part_of_a_definition_is_in_it_as_long_as_it_says_the_same() -> None:
    """A definition keeps its name when its header or a setting changes, not so that part."""
    text = "> profile: short:\n    > model: `MODEL`\n    > effort: `EFFORT`\n"
    sites = Sites({FILE: text})
    model, effort = (
        sites.name(FILE, text.index(line), text.index(line) + len(line))
        for line in ("> model: `MODEL`", "> effort: `EFFORT`")
    )
    edited = Sites({FILE: "# a note\n" + text.replace("`MODEL`", "`OTHER`")})
    assert (sites.has(model), sites.has(effort)) == (True, True)
    assert (edited.has(model), edited.has(effort)) == (False, True)


def test_what_stands_in_no_known_file_is_named_by_its_offset() -> None:
    sites = Sites({FILE: PROGRAM})
    assert sites.name("a form", 12, 20) == "+12" and sites.has("+12") and sites.has("")


def test_a_file_that_does_not_parse_has_no_statements() -> None:
    """A version that another Kedi wrote: none of what it did is known."""
    sites = Sites({FILE: "> loop\n"})
    assert sites.name(FILE, 0, 4) == "+0" and not sites.has(names(PROGRAM)["~City(name: str)"])


def test_the_files_with_statements() -> None:
    files = {"p.kedi": "a", "p.val.kedi": "b", "p.cache.kedi": "c", "notes.py": "d"}
    assert kedi_files(files) == {"p.kedi": "a", "p.cache.kedi": "c"}


# A run's steps in an edited program --------------------------------------------------------------

LOOP = "> loop [i]: `range(3)`:\n  [x] << mail <i>\n  `send(x)`\n`log(1)`\n"


def versions(before: str, now: str) -> Versions:
    return Versions(Path("/p"), {1: {FILE: before}, 2: {FILE: now}}, 2)


def key(kind: str, text: str, *frames: tuple[str, str], call: str = "", n: int = 0) -> str:
    """A unit's key, as Kedi's call path and the names give it: of each frame its kind and label,
    and the text of its statement."""
    spans = {said: statement for said, statement in names(text).items()}
    path = ">".join(f"{k}::{label}@{spans.get(said, '')}" for k, label, said in frames)  # type: ignore[misc]
    return f"{kind}:program::top-level program@>{path}{call or f'#{n}'}"


def step(text: str, n: int, said: str, k: str = "python_side_effects") -> str:
    loop = next(line for line in text.splitlines() if line.startswith("> loop"))
    return key(
        "python", text, ("loop", "loop", loop), ("iteration", f"iteration {n}", ""), (k, "s", said)
    )  # type: ignore[arg-type]


def test_a_step_is_gone_or_new_with_a_statement_around_it() -> None:
    edited = versions(LOOP, LOOP.replace("range(3)", "range(5)"))
    was, now = (
        step(LOOP, 1, "`send(x)`"),
        step(LOOP.replace("range(3)", "range(5)"), 1, "`send(x)`"),
    )
    assert edited.is_gone(was, 1) and edited.is_new(now, 1)
    assert not edited.is_gone(now, 2) and not edited.is_new(now, 2)
    moved = versions(LOOP, f"# a note\n{LOOP}")
    assert not moved.is_gone(was, 1) and not moved.is_new(was, 1)


def test_what_the_program_comes_to_first() -> None:
    now = versions(LOOP, LOOP)
    send, request = (
        (lambda n: step(LOOP, n, "`send(x)`")),
        (lambda n: step(LOOP, n, "[x] << mail <i>")),
    )
    last = key("python", LOOP, ("python_side_effects", "s", "`log(1)`"))  # type: ignore[arg-type]
    in_order = [request(1), send(1), request(2), send(2), send(10), last]
    for at, one in enumerate(in_order):
        for other in in_order[at + 1 :]:
            assert now.comes_before(one, 1, other) is True
            assert now.comes_before(other, 1, one) is False
        assert now.comes_before(one, 1, one) is False


def test_an_edited_statement_comes_where_the_old_one_was() -> None:
    edited = LOOP.replace("mail <i>", "letter <i>")
    now = versions(LOOP, edited)
    request = step(edited, 2, "[x] << letter <i>")
    for n, said, before in (
        (1, "`send(x)`", True),
        (2, "[x] << mail <i>", False),
        (2, "`send(x)`", False),
        (3, "[x] << mail <i>", False),
    ):
        assert now.comes_before(step(LOOP, n, said), 1, request) is before, (n, said)


def test_which_of_two_calls_at_one_place_came_first_is_not_known_here() -> None:
    now = versions("[x] << Call note\n", "[x] << Call note\n")
    said = ("template", "raw invoke x", "[x] << Call note")
    calls = [key("tool", "[x] << Call note\n", said, call=f":call-{n}") for n in "ab"]  # type: ignore[arg-type]
    assert now.comes_before(calls[0], 1, calls[1]) is None


def test_the_name_of_a_span_that_kedi_hands_over(tmp_path: Path) -> None:
    now = Versions(tmp_path, {1: {FILE: PROGRAM}})
    at = PROGRAM.index("`send(x)`")
    span = SimpleNamespace(source_path=str(tmp_path / FILE), start_byte=at, end_byte=at + 9)
    assert now.name(span) == names(PROGRAM)["`send(x)`"]
    assert now.name(None) == ""
