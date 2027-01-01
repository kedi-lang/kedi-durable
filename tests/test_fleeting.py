"""Values that are used up, and that no record can hold: a run does not begin with one."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from starts import SEND, Folder, goes_on


@pytest.fixture
def folder(tmp_path: Path) -> Callable[..., Folder]:
    def made(block: str, body: str = "= `1`") -> Folder:
        source = f"```{SEND}{block}\n```\n[x] << one\n{body}\n"
        return Folder(tmp_path / "first", source, {"rows.csv": "ada,1\nben,2\n"})

    return made


@pytest.mark.parametrize(
    "line, what",
    [
        ("IT = (i for i in range(9))", "a generator"),
        ("IT = {'rows': [(i for i in range(9))]}", "a generator"),
        ("IT = zip((i for i in range(9)), 'abc')", "an iterator (zip)"),
        ("IT = map(lambda row: row, [1, 2])", "an iterator (map)"),
        ("IT = iter([1, 2])", "an iterator (list_iterator)"),
        ("IT = open('rows.csv')", "an open file"),
        ("IT = open('rows.csv')\nnext(IT)", "an open file"),
        ("import csv\nIT = csv.reader(open('rows.csv'))", "a csv.reader"),
        ("import csv\nIT = csv.DictReader(open('rows.csv'))\nIT = [IT.reader]", "a csv.reader"),
        ("import queue\nIT = queue.SimpleQueue()", "a queue"),
        ("import sqlite3\nIT = sqlite3.connect(':memory:')", "a database in memory"),
        (
            "class Rows:\n    def __init__(self):\n        self.rows = (i for i in 'ab')\nIT = Rows()",
            "a generator",
        ),
    ],
)
def test_a_run_does_not_begin_with(folder: Callable[..., Folder], line: str, what: str) -> None:
    first = folder(line).start()
    assert f"'IT' is or holds {what}." in (first.error or ""), first.error
    assert first.asked == []


@pytest.mark.parametrize(
    "line",
    [
        "IT = (i for i in range(3))\nROWS = list(IT)",
        "IT = open('rows.csv')\nROWS = IT.read()",
        "IT = open('rows.csv')\nROWS = [row for row in IT]",
        "import csv\nIT = open('rows.csv')\nAT = csv.reader(IT)\nROWS = list(AT)",
        "with open('rows.csv') as IT:\n    ROWS = IT.read()",
        "import io\nIT = io.StringIO('ada')",
        "import sys\nIT = [sys.stdout, sys.stdin]",
        "import sqlite3\nIT = sqlite3.connect('data').cursor()",
        "import threading\nIT = {'lock': threading.Lock(), 'rows': iter([])}",
        "import asyncio\nIT = asyncio.Queue()\nIT.put_nowait(1)",
        "import itertools\nIT = itertools.count(1)",
    ],
)
def test_a_run_may_have(folder: Callable[..., Folder], line: str) -> None:
    first = folder(line).start()
    assert first.result == "1", first.error


def test_random_goes_on_where_it_was(folder: Callable[..., Folder]) -> None:
    """Also if a library draws from it, or a tool, and with a name taken out of the module."""
    block = """
import random
from random import choice
random.seed(7)
ROWS = list(range(1000))
def deal():
    random.shuffle(ROWS)
    return ROWS[:3]
"""
    body = """
`send(f"{x} {random.random()}")`
[y] << two
`send(f"{y} {choice(ROWS)}")`
`send(deal())`
[z] << three
= `f"{z} {choice(ROWS)} {deal()} {random.getrandbits(64)}"`
"""
    goes_on(folder(block, body.strip()))


def test_a_seed_that_a_line_sets_holds(folder: Callable[..., Folder]) -> None:
    body = "`random.seed(3 if x else 0)`\n[y] << two\n= `f'{y} {random.random()}'`"
    assert goes_on(folder("import random", body)).result == "ok: two 0.23796462709189137"
