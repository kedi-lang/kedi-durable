"""What runs on every start writes nothing: see ``test_changed_worlds`` for the plain cases."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from starts import Folder

NOTES = 'from pathlib import Path\nPath("report").write_text("city")\ndef add(x):\n    return x\n'


@pytest.fixture
def start(tmp_path: Path) -> Callable[..., tuple[str, str]]:
    def start(block: str, line: str = "`1`", notes: str = NOTES) -> tuple[str, str]:
        """What the run says, and what the report holds then."""
        source = f"```\n{block}\n```\n[x] << one\n[y: Any] = {line}\n= <x>\n"
        made = Folder(tmp_path / "first", source, {"notes.py": notes, "report": "as it was"})
        first = made.start()
        return first.error or str(first.result), (made.path / "report").read_text()

    return start


def test_a_python_file_of_the_program(start: Callable[..., tuple[str, str]]) -> None:
    error, report = start("import notes")
    assert "notes.py opens 'report' for writing, in line 2" in error
    assert report == "as it was"


def test_one_that_a_line_imports_first(start: Callable[..., tuple[str, str]]) -> None:
    error, report = start("def add(x):\n    import notes\n    return notes.add(x)", "`add(x)`")
    assert "notes.py opens 'report' for writing, in line 2" in error
    assert report == "as it was"


@pytest.mark.parametrize(
    "block",
    [
        'def save(x):\n    with open("report", "w") as out:\n        out.write(x)\nsave("new")',
        'try:\n    open("report", "w")\nexcept Exception:\n    pass',
        'import shutil\nshutil.copy("notes.py", "report")',
        'import os\nos.replace("notes.py", "report")',
        'import os\nos.open("report", os.O_WRONLY | os.O_TRUNC)',
    ],
    ids=["by_a_function", "and_catches_it", "a_copy", "another_in_its_place", "os_open"],
)
def test_a_prelude(start: Callable[..., tuple[str, str]], block: str) -> None:
    error, report = start(block)
    assert "Move it to a line of the program" in error
    assert report == "as it was"


@pytest.mark.parametrize(
    "block, line",
    [
        ("from functools import partial", '`open("report", "w").write("new")`'),
        ('def save(x):\n    return open("report", "w").write(x)', '`save("new")`'),
        ("import notes", '`notes.save("new")`'),
    ],
    ids=["itself", "by_a_function_of_the_prelude", "by_a_file_of_the_program"],
)
def test_a_line_may_write(start: Callable[..., tuple[str, str]], block: str, line: str) -> None:
    notes = 'def save(x):\n    with open("report", "w") as out:\n        out.write(x)\n'
    assert start(block, line, notes) == ("ok: one", "new")


@pytest.mark.parametrize(
    "block",
    [
        'ROWS = open("report").read()',
        "import tempfile\nOUT = tempfile.mkdtemp()\nFILE = tempfile.NamedTemporaryFile()",
        'import sqlite3\nDB = sqlite3.connect("data")\nDB.execute("create table t(x)")',
        'import os\nos.makedirs("a/b", exist_ok=True)\nNULL = open(os.devnull, "w")',
    ],
    ids=["reads", "what_python_throws_away", "a_database", "folders_and_nothing"],
)
def test_a_prelude_may(start: Callable[..., tuple[str, str]], block: str) -> None:
    assert start(block) == ("ok: one", "as it was")
