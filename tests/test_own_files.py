"""The program's own Python files: what they define goes on like what a prelude does."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from starts import SEND, Folder, goes_on
from test_lines_that_fail import AT_ONCE, FAILS, HALF_DONE, PROGRAM

BODY = """
`send(add("Ankara"))`
[x] << one
`send(add(x))`
[y] << two
`send(add(y))`
= `str(add("Izmir"))`
"""


@pytest.fixture
def folder(tmp_path: Path) -> Callable[..., Folder]:
    def made(block: str, body: str, files: dict[str, str]) -> Folder:
        source = f"```{SEND}{block.strip()}\n```\n{body.strip()}\n"
        return Folder(tmp_path / "first", source, files)

    return made


KEPT = {
    "two_functions_and_a_cell": """
def counter():
    count = 0
    def up(x):
        nonlocal count
        count += 1
    def seen():
        return count
    return up, seen
up, seen = counter()
def add(x):
    up(x)
    return f"{x} {seen()}"
""",
    "a_function_that_a_function_closes_over": """
def outer():
    def inner():
        kept = {}
        def put(x):
            kept[x] = len(kept)
            return kept
        return put
    put = inner()
    def add(x):
        return put(x)
    return add
add = outer()
""",
    "a_decorated_function": """
from functools import wraps
import contextlib
def counts(function):
    calls = 0
    @wraps(function)
    def call(x):
        nonlocal calls
        calls += 1
        return f"{calls} {function(x)}"
    return call
@counts
def add(x, seen=[]):
    seen.append(x)
    return seen
""",
    "a_library_around_it": """
from contextlib import contextmanager
@contextmanager
def noting(x, *, notes=[]):
    notes.append(x)
    yield notes
def add(x):
    with noting(x) as notes:
        return notes
""",
    "a_method": """
class Notes:
    every = []
    def add(self, x, seen={}):
        seen[x] = 1
        self.every.append(x)
        return f"{seen} {self.every}"
    @staticmethod
    def count(x, *, count=[0]):
        count[0] += 1
        return count[0]
    @classmethod
    def last(cls, x, was=[None]):
        before, was[0] = was[0], x
        return before
def add(x):
    return f"{Notes().add(x)} {Notes.count(x)} {Notes.last(x)}"
""",
    "an_object_of_its_class": """
class Box:
    def __init__(self):
        self.items = []
BOX = Box()
SAME = [BOX]
def add(x):
    SAME[0].items.append(x)
    return [item for box in (BOX, *SAME) for item in box.items]
""",
}


@pytest.mark.parametrize("notes", KEPT.values(), ids=KEPT.keys())
@pytest.mark.parametrize("where", ["module", "block"])
def test_what_a_function_keeps_goes_on(
    folder: Callable[..., Folder], notes: str, where: str
) -> None:
    block = "from notes import add" if where == "module" else notes
    goes_on(folder(block, BODY, {"notes.py": notes}))


@pytest.mark.parametrize(
    "block, call, files",
    [
        ("import notes", "notes.add", {"notes.py": "ALL = []\n"}),
        (
            "import app.notes",
            "app.notes.add",
            {"app/__init__.py": "", "app/notes.py": "ALL = []\n"},
        ),
        (
            "from app import notes as n",
            "n.add",
            {"app/__init__.py": "", "app/notes.py": "ALL = []\n"},
        ),
        (
            "from app import add",
            "add",
            {
                "app/__init__.py": "from .notes import add",
                "app/notes.py": "from . import store\nALL = store.ALL\n",
                "app/store.py": "ALL = []\n",
            },
        ),
        (
            "def add(x):\n    from app.notes import add\n    return add(x)",
            "add",
            {"app/__init__.py": "", "app/notes.py": "ALL = []\n"},
        ),
    ],
    ids=["a_module", "a_package", "another_name", "one_that_imports_another", "in_a_function"],
)
def test_a_file_is_found_by_the_code_that_uses_it(
    folder: Callable[..., Folder], block: str, call: str, files: dict[str, str]
) -> None:
    add = "def add(x):\n    ALL.append(x)\n    return ALL\n"
    notes = next(name for name in files if name.endswith("notes.py"))
    made = folder(block, BODY.replace("add(", f"{call}("), {**files, notes: files[notes] + add})
    assert goes_on(made).result == "['Ankara', 'ok: one', 'ok: two', 'Izmir']"


def test_a_file_that_a_line_imports_first(folder: Callable[..., Folder]) -> None:
    """It runs again in a later start, where its line replays: before anything needs its values."""
    body = """
[x] << one
```
import notes
notes.add(x)
send(notes.RUN == notes.FIRST)
```
[y] << two
`send(NOTES().add(y))`
= `f"{NOTES().ALL} {NOTES().RUN == NOTES().FIRST}"`
"""
    notes = """
import uuid
RUN = uuid.uuid4().hex
FIRST = RUN
ALL = [RUN == FIRST]
def add(x):
    ALL.append(x)
    return ALL
"""
    block = "def NOTES():\n    import notes\n    return notes"
    assert goes_on(folder(block, body, {"notes.py": notes})).result == (
        "[True, 'ok: one', 'ok: two'] True"
    )


def test_a_file_has_the_data_of_the_first_start(folder: Callable[..., Folder]) -> None:
    """What the prelude takes out of it, or makes of it, too."""
    files = {
        "config.py": 'import time\nROWS = open("rows").read().split()\nSTARTED = time.time_ns()\n',
        "rows": "ada ben",
    }
    block = """
from config import ROWS, STARTED
import config
FIRST = ROWS[0]
SAME = ROWS is config.ROWS and STARTED == config.STARTED
"""
    made = folder(block, "[x] << one\n`send(x)`\n[y] << two\n= `f'{FIRST} {ROWS} {SAME}'`", files)
    whole = goes_on(made, lambda cut: cut.write({"rows": "zoe yan"}))
    assert whole.result == "ada ['ada', 'ben'] True"


def test_an_edited_file_makes_new_what_it_changed(folder: Callable[..., Folder]) -> None:
    config = (
        'ROWS = open("rows").read().split()\nLIMIT = 1\ndef cut(rows):\n    return rows[:LIMIT]\n'
    )
    made = folder(
        "from config import ROWS, cut\nFIRST = cut(ROWS)",
        "[x] << one\n`send(x)`\n[y] << two\n= `f'{FIRST} {ROWS}'`",
        {"config.py": config, "rows": "ada ben"},
    )
    assert made.start(dies_at=2).died
    made.write({"config.py": config.replace("LIMIT = 1", "LIMIT = 2"), "rows": "zoe"})
    again = made.start(divergence="lenient")
    assert again.result == "['ada', 'ben'] ['ada', 'ben']", again.error
    assert "config made another ROWS than at the first start" in again.stderr


def test_a_run_goes_back_to_what_such_a_file_held(tmp_path: Path) -> None:
    """Two tools are at work on a list of the file, and one fails. The next start stops, and goes
    back to before both once it may."""
    source = PROGRAM.replace("ONE", HALF_DONE).replace("TWO", FAILS).replace("ASKS", AT_ONCE)
    _, store, body = source.split("```", 2)
    made = Folder(tmp_path / "first", f"```\nfrom store import *\n```{body}", {"store.py": store})
    options: dict[str, Any] = {"mode": "agent", "script": "programs"}
    whole = made.copy("whole").start(**options)
    assert whole.error is None, whole.error
    assert "down" in (made.start(env={"DOWN": "1"}, **options).error or "")
    assert "would have it twice" in (made.start(**options).error or "")
    assert made.start(go_back=True, **options).result == whole.result
    assert made.start(**options).result == whole.result
