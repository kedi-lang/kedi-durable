"""What a later start has of the values that the preludes made at the first one."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from starts import SEND, Folder, goes_on


def program(block: str, body: str) -> str:
    return f"```{SEND}{block.strip()}\n```\n{body.strip()}\n"


@pytest.fixture
def folder(tmp_path: Path) -> Callable[..., Folder]:
    return lambda source, files=None: Folder(tmp_path / "first", source, files)


def _journal(folder: Folder) -> bytes:
    kept = [path for path in (folder.path / ".kedi").rglob("*") if path.is_file()]
    return b"".join(path.read_bytes() for path in kept)


def test_values_that_share_an_object_still_do(folder: Callable[..., Folder]) -> None:
    source = program(
        """
import json
ROWS = json.loads(open("rows.json").read())
BY_NAME = {row["name"]: row for row in ROWS}
""",
        """
[x] << about ada
`send(x)`
`BY_NAME["ada"].update(age=37)`
[y] << age <`str(ROWS[0]["age"])`>
`send(y)`
= `f"{ROWS[0] is BY_NAME['ada']} {ROWS}"`
""",
    )
    made = folder(source, {"rows.json": '[{"name": "ada", "age": 36}]'})

    def older(cut: Folder) -> None:
        cut.write({"rows.json": '[{"name": "ada", "age": 90}, {"name": "zoe", "age": 1}]'})

    whole = goes_on(made, older)
    assert whole.result == "True [{'name': 'ada', 'age': 37}]"


def test_the_values_of_a_module_are_those_of_the_first_start_too(
    folder: Callable[..., Folder],
) -> None:
    files = {
        "lib/notes.kedi": """
```
TOPICS = open("topics").read().split()
```
@first(rows: int) -> str:
  = `TOPICS[rows]`
> export:
  first
""",
        "topics": "cats dogs",
    }
    source = "> import: lib/notes\n" + program(
        "HERE = open('topics').read()",
        "[x] << about <`first(0)`>\n`send(x)`\n[y] << about <`first(1)`>\n`send(y)`\n= `HERE`",
    )
    made = folder(source, files)
    assert goes_on(made, lambda cut: cut.write({"topics": "owls bees"})).result == "cats dogs"


def test_what_no_record_holds_is_made_again_from_what_was_put_back(
    folder: Callable[..., Folder],
) -> None:
    source = program(
        """
import sqlite3, time
RUN = time.time_ns()
DB = sqlite3.connect(f"{RUN}.db")
DB.execute("create table if not exists notes(text)")
OTHER = sqlite3.connect("other.db")
OPENED = open("opened").read()
""",
        """
[x] << one
`DB.execute("insert into notes values (?)", (x,)) and DB.commit()`
[y] << two
`DB.execute("insert into notes values (?)", (y,)) and DB.commit()`
= `str(DB.execute("select text from notes").fetchall())`
""",
    )
    made = folder(source, {"opened": "once"})
    for step in range(1, 5):
        cut = made.copy(f"cut-{step}")
        assert cut.start(dies_at=step).died
        again = cut.start()
        assert again.result == "[('ok: one',), ('ok: two',)]", (step, again.error, again.stderr)


CITY = program(
    """
import os, json
CITY = os.environ["CITY"]
GREETING = f"Hello {CITY}"
ROWS = open("rows").read().split()
MAIL = [GREETING, *ROWS]
""",
    """
[x] << one
`send(x)`
[y] << two
= `f"{GREETING} {ROWS} {MAIL}"`
""",
)


def test_what_is_made_from_another_variable_is_new(folder: Callable[..., Folder]) -> None:
    made = folder(CITY, {"rows": "ada ben"})
    assert made.start(dies_at=2, env={"CITY": "Paris"}).died
    made.write({"rows": "zoe"})
    again = made.start(env={"CITY": "Rome"})
    assert again.result == "Hello Rome ['ada', 'ben'] ['Hello Rome', 'ada', 'ben']", again.error


def test_data_that_was_loaded_with_a_key_is_kept_and_the_key_is_not(
    folder: Callable[..., Folder],
) -> None:
    source = program(
        """
import os
API_KEY = os.environ["API_KEY"]
class Client:
    def __init__(self, key):
        self.key = key
    def rows(self):
        return open("rows").read().split()
CLIENT = Client(API_KEY)
ROWS = CLIENT.rows()
URL = f"https://example.org/?key={API_KEY}"
CONFIG = {"url": "https://example.org", "headers": {"x": open("header").read()}}
""",
        """
[x] << one
`send(x)`
[y] << two
= `f"{ROWS} {CLIENT.key[-5:]} {URL[-5:]} {CONFIG['headers']['x'][-5:]}"`
""",
    )
    made = folder(source, {"rows": "ada ben", "header": "Bearer key-number-one-11111"})
    assert made.start(dies_at=2, env={"API_KEY": "key-number-one-11111"}).died
    made.write({"rows": "zoe", "header": "Bearer key-number-two-22222"})
    again = made.start(env={"API_KEY": "key-number-two-22222"})
    assert again.result == "['ada', 'ben'] 22222 22222 22222", again.error
    assert b"key-number" not in _journal(made)


def test_a_value_that_is_too_large_to_be_kept_has_to_be_the_same(
    folder: Callable[..., Folder],
) -> None:
    source = program(
        'TEXT = open("text").read()\nSIZE = len(TEXT)\nROWS = open("rows").read()',
        "[x] << one\n`send(x)`\n[y] << two\n= `f'{SIZE} {TEXT[0]} {ROWS}'`",
    )
    size = (16 << 20) + 1
    made = folder(source, {"text": "a" * size, "rows": "ada"})
    assert made.start(dies_at=2).died
    assert len(_journal(made)) < 1 << 20
    same = made.copy("same")
    assert same.start().result == f"{size} a ada"
    made.write({"text": "b" * (size + 1), "rows": "ben"})
    again = made.start()
    assert "'TEXT' changed since the first start" in (again.error or "")
    assert again.asked == []
    again = made.start(divergence="lenient")
    assert again.result == f"{size + 1} b ada", again.error


@pytest.mark.parametrize(
    "then, now, result",
    [
        ("LIMIT = 2", "LIMIT = 3", "3 ['ada', 'ben']"),
        ("LIMIT = 2", "LIMIT = 2\nROWS.append('new')", "2 ['zoe', 'new']"),
        ("LIMIT = 2", "LIMIT = 2\nfor row in range(LIMIT):\n    ROWS.pop()", "2 []"),
        ("LIMIT = 2\nROWS.reverse()", "LIMIT = 2", "2 ['zoe']"),
        ("LIMIT = 2", "LIMIT = 2  # a remark\n\nEXTRA = 1", "2 ['ada', 'ben']"),
    ],
    ids=["another_line", "changes_it", "changes_it_in_a_loop", "changed_it", "a_new_line"],
)
def test_only_what_an_edit_touches_is_new(
    folder: Callable[..., Folder], then: str, now: str, result: str
) -> None:
    body = "[x] << one\n`send(x)`\n[y] << two\n= `f'{LIMIT} {ROWS}'`"
    source = program(f'ROWS = open("rows").read().split()\n{then}', body)
    made = folder(source, {"rows": "ada ben"})
    assert made.start(dies_at=2).died
    made.write({"rows": "zoe" if "range" not in now else "zoe yan"})
    made.program = source.replace(then, now)
    again = made.start(divergence="lenient")
    assert (again.result, again.sent) == (result, ["ok: one"]), again.error


def test_an_edit_starts_from_what_the_version_before_it_had(folder: Callable[..., Folder]) -> None:
    """Also if the program is edited twice, or a start of the new version dies at once."""
    body = "[x] << one\n`send(x)`\n[y] << two\n`send(y)`\n= `f'{ROWS} {LIMIT}'`"
    source = program('ROWS = open("rows").read()\nLIMIT = open("limit").read()', body)
    made = folder(source, {"rows": "first", "limit": "1"})
    assert made.start(dies_at=2).died
    made.program = source.replace('open("limit").read()', 'open("limit").read() + "!"')
    made.write({"rows": "second", "limit": "2"})
    assert made.start(dies_at=1, divergence="lenient").died
    made.write({"rows": "third", "limit": "3"})
    again = made.start(divergence="lenient")
    assert again.result == "first 2!", (again.error, again.stderr)


def test_a_module_goes_on_with_its_own_first_values(folder: Callable[..., Folder]) -> None:
    """A module starts before the program does: its lines can have run when a start dies, and the
    program is edited, before the program made its own values."""
    files = {
        "notes.kedi": """
```
SEEN = []
TOPICS = open("topics").read().split()
```
[x] << a note on <`TOPICS[0]`>
`SEEN.append(x)`
@first() -> str:
  = `f"{SEEN} {TOPICS}"`
> export:
  first
""",
        "topics": "cats",
    }
    source = "> import: notes\n" + program(
        "HERE = open('topics').read()", "[y] << two\n`send(y)`\n= `f'{first()} {HERE}'`"
    )
    made = folder(source, files)
    for step in range(1, 6):
        cut = made.copy(f"cut-{step}")
        assert cut.start(dies_at=step).died
        cut.write({"topics": "owls"})
        cut.program = source.replace("read()'", "read()'  # a remark").replace("= `f'", "= `'-' f'")
        again = cut.start(divergence="lenient")
        here = "owls" if step < 4 else "cats"
        assert again.result == f"-['ok: a note on cats'] ['cats'] {here}", (step, again.error)
