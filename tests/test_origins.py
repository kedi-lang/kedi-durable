"""What the values of the preludes are made from, as the code says it."""

from __future__ import annotations

import ast

import pytest

from kedi_durable.origins import UNKNOWN, Origins, Source


def origins(main: str, **own: str) -> Origins:
    sources = {f"py:{name}": Source(text) for name, text in own.items()}
    return Origins({**sources, "main": Source(main)}, {name: f"py:{name}" for name in own})


def names(found: set[tuple[str, str]]) -> set[str]:
    return {name if module == "main" else f"{module}.{name}" for module, name in found}


def test_a_line_says_what_it_makes_changes_and_reads() -> None:
    found = origins(
        """
ROWS = [{"n": 1}]
T = {}
for row in ROWS:
    row["n"] = 2
    T[row["n"]] = 1
L = [x.pop() for x in ROWS]
def fill():
    global N
    N = 1
    ROWS.append(3)
fill()
print(L)
KEEP = lambda: T.clear()
"""
    )
    lines = {line.node.lineno: line for line in found.lines}
    assert names(lines[4].binds) == {"row"}
    assert names(lines[4].changes) >= {"ROWS", "T"}
    assert (names(lines[7].binds), names(lines[7].changes)) == ({"L"}, {"ROWS"})
    assert names(lines[8].makes) == {"fill"}
    assert names(lines[12].changes) == {"N", "ROWS"}
    assert names(lines[13].changes) == set()
    assert names(lines[14].makes) == {"KEEP"}


def test_an_edit_makes_new_what_reads_it_and_nothing_else() -> None:
    before = """
import random
ROWS = open("rows").read().split()
LIMIT = 2
FIRST = ROWS[:LIMIT]
RUN = random.random()
def pick(rows): return rows[:LIMIT]
TOP = pick(ROWS)
"""
    now = origins(before.replace("LIMIT = 2", "LIMIT = 4  # more"))
    lines = now.changed_since(origins(before))
    assert names(now.made_from(set(), lines)) == {"LIMIT", "FIRST", "pick", "TOP"}
    assert origins(before + "# a remark\n").changed_since(origins(before)) == []


def test_an_edit_reaches_through_a_file_of_the_program() -> None:
    main = "import notes\nfrom notes import LIMIT as most\nA = notes.ROWS\nB = most\nC = notes"
    before = origins(main, notes="ROWS = [1]\nLIMIT = 2")
    now = origins(main, notes="ROWS = [1]\nLIMIT = 3")
    new = names(now.made_from(set(), now.changed_since(before)))
    assert new >= {"py:notes.LIMIT", "most", "B", "C"}
    assert "A" not in new and "py:notes.ROWS" not in new


@pytest.mark.parametrize(
    "line, variables, plain",
    [
        ('X = os.environ["KEY"]', {"KEY"}, True),
        ('X = os.getenv("KEY", "none")', {"KEY"}, True),
        ('X = getenv("KEY")', {"KEY"}, True),
        ('X = environ.get("KEY") or "none"', {"KEY"}, True),
        ('X = dict(os.environ)["KEY"]', {UNKNOWN}, True),
        ('X = [os.environ[name] for name in ("A", "B")]', {UNKNOWN}, False),
        ('X = "KEY" in os.environ', {"KEY"}, True),
        ('X = {"key": f"Bearer {K}"}', {"K"}, True),
        ('X = Path(K) / "rows"', {"K"}, True),
        ('X = (Path(K) / "rows").read_text()', {"K"}, False),
        ('X = [int(K.strip()), *K.split(",")[1:]]', {"K"}, True),
        ("X = connect(K)", {"K"}, False),
        ("X = 3", set(), True),
        ("X = open('rows').read()", set(), False),
    ],
)
def test_what_comes_from_the_environment(line: str, variables: set[str], plain: bool) -> None:
    found = origins(
        "import os\nfrom os import environ, getenv\nfrom pathlib import Path\n"
        f'from db import connect\nK = os.environ["K"]\n{line}'
    )
    assert found.variables(("main", "X")) == variables
    assert found.is_plain(("main", "X")) is plain


def test_settings_come_from_the_environment() -> None:
    config = """
from pydantic_settings import BaseSettings
class Settings(BaseSettings):
    api_key: str
settings = Settings()
"""
    found = origins("from config import settings\nX = settings.api_key", config=config)
    assert found.variables(("main", "X")) == {UNKNOWN}
    assert found.is_plain(("main", "X"))


def test_what_no_record_holds_is_made_again_from_its_first_line_on() -> None:
    found = origins(
        """
from datetime import datetime
import sqlite3, functools
RUN = datetime.now()
FILE = f"{RUN}.db"
DB = sqlite3.connect(FILE)
DB.execute("create table t(x)")
OTHER = sqlite3.connect("fixed")
COUNT = [0]
def save(x): DB.execute("insert", x)
query = functools.partial(save, 1)
COUNT.append(len(FILE))
"""
    )
    unkept = {"DB", "OTHER", "query"}
    lines = found.again({("main", "RUN"), ("main", "FILE")}, lambda name: name[1] in unkept)
    assert [ast.unparse(line.node) for line in lines] == [
        "DB = sqlite3.connect(FILE)",
        "DB.execute('create table t(x)')",
        "query = functools.partial(save, 1)",
    ]
