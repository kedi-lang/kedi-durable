"""A run goes on as it began, though the world is another one by then.

Between two starts of a run files come and go, the clock moves, a set gets another order, the
provider fails and the program is mended. Each program here is cut after each of its steps, its
world changes, and it is started again. Then it gives what it gives when nothing cuts it, and did
to the world what it does then. Where it cannot, it says so before it does anything else.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from starts import DIED, SEND, Folder, goes_on

pytestmark = pytest.mark.skipif("sys.platform == 'win32'", reason="a start is a fork")


def item(number: int) -> pytest.MarkDecorator:
    """A fault that is known, by its number in kedi-lang/kedi#496."""
    return pytest.mark.xfail(strict=True, reason=f"kedi-lang/kedi#496, item {number}")


def program(block: str, body: str) -> str:
    return f"```{SEND}{block.strip()}\n```\n{body.strip()}\n"


@pytest.fixture
def folder(tmp_path: Path) -> Callable[..., Folder]:
    return lambda source, **files: Folder(tmp_path / "program", source, files.get("files"))


# The block reads what has changed -----------------------------------------------------------------

INBOX = {f"inbox/{name}.txt": f"letter {name}" for name in "abcd"}


def arrives(folder: Folder) -> None:
    folder.write({"inbox/aa.txt": "a new letter", "rows.csv": "zoe\nada\nben\n", "city": "Rome"})


@pytest.mark.parametrize(
    ("block", "body"),
    [
        pytest.param(
            'from pathlib import Path\nFILES = sorted(Path("inbox").glob("*.txt"))',
            """
[n: int] = `0`
> loop [file]: `FILES`:
  [x] << read <`file.stem`>
  `send(f"{file.stem} {x}")`
  `file.unlink()`
  `n += 1`
= <n> files
""",
            id="files_it_takes_away",
            marks=item(2),
        ),
        pytest.param(
            'from pathlib import Path\nFILES = sorted(Path("inbox").glob("*.txt"))',
            """
[files: list[Any]] = `FILES`
[n: int] = `0`
> loop [file]: `files`:
  [x] << read <`file.stem`>
  `send(f"{file.stem} {x}")`
  `file.unlink()`
  `n += 1`
= <n> files
""",
            id="files_a_binding_holds",
            marks=item(2),
        ),
        pytest.param(
            'ROWS = open("rows.csv").read().split()',
            """
[n: int] = `0`
> loop [row]: `ROWS`:
  [x] << hello <row>
  `send(f"{row}: {x}")`
  `n += 1`
= <n> mails
""",
            id="rows_of_a_table",
            marks=item(2),
        ),
        pytest.param(
            'CITY = open("city").read()\nBOOK = {"city": CITY, "seen": []}\nSEEN = BOOK["seen"]',
            """
`SEEN.append(BOOK["city"])`
[x] << weather in <`CITY`>
`send(x)`
`SEEN.append(x)`
= `f"{BOOK} {SEEN is BOOK['seen']}"`
""",
            id="values_that_share_an_object",
            marks=item(2),
        ),
    ],
)
def test_what_the_block_read_stays_as_it_was(
    folder: Callable[..., Folder], block: str, body: str
) -> None:
    files = {**INBOX, "rows.csv": "ada\nben\n", "city": "Paris"}
    goes_on(folder(program(block, body), files=files), arrives)


def test_what_a_line_read_stays_as_it_was(folder: Callable[..., Folder]) -> None:
    body = """
[n: int] = `0`
> loop [file]: `sorted(Path("inbox").glob("*.txt"))`:
  [x] << read <`file.stem`>
  `send(f"{file.stem} {x}")`
  `file.unlink()`
  `n += 1`
= <n> files
"""
    goes_on(folder(program("from pathlib import Path", body), files=INBOX), arrives, first=2)


@item(2)
def test_chance_and_the_clock_are_those_of_the_first_start(folder: Callable[..., Folder]) -> None:
    block = """
import random, time, uuid
PICKED = random.sample(range(1000), 3)
NAME = f"{time.time_ns()}-{uuid.uuid4().hex}"
"""
    body = """
> loop [i]: `PICKED`:
  [x] << about <i>
  `send(f"{NAME} {i} {x}")`
= `f"{NAME} {PICKED}"`
"""
    made = folder(program(block, body))
    for step in range(1, 8):
        cut = made.copy(f"cut-{step}")
        assert cut.start(dies_at=step).died
        began = cut.sent
        again = cut.start()
        name, picked = (again.result or " ").split(" ", 1)
        assert again.sent == [f"{name} {i} ok: about {i}" for i in eval(picked)], began


@pytest.mark.parametrize("seed", [1, 2])
def test_a_secret_from_the_environment_is_the_new_one_and_no_record_holds_it(
    folder: Callable[..., Folder], seed: int
) -> None:
    block = 'import os\nKEY = os.environ["KEY"]\nHEADERS = {"key": f"Bearer {KEY}"}'
    body = """
[x] << one
`send(x)`
[y] << two
`send(len(HEADERS["key"]))`
= <x> <y>
"""
    made = folder(program(block, body))
    assert made.start(dies_at=2, env={"KEY": "first-secret"}).died
    again = made.start(seed=seed, env={"KEY": "the-second-secret"})
    assert (again.result, again.sent) == ("ok: one ok: two", ["ok: one", "24"]), again.error
    kept = [path for path in (made.path / ".kedi").rglob("*") if path.is_file()]
    journal = b"".join(path.read_bytes() for path in kept)
    assert b"first-secret" not in journal and b"the-second-secret" not in journal


# What a loop goes over ----------------------------------------------------------------------------

LOOP = """
[out: list[Any]] = `[]`
> loop [x]: `{over}`:
  `send(x)`
  [y] << about <x>
  `out.append(y)`
= `out`
"""
MAP = """
[out: list[Any]] = `[]`
> loop [x]: `{over}`:
  [y] << about <x>
> map:
  `send(x)`
  `out.append(y)`
= `out`
"""
ORDERS = {
    "a_set": "set('abcdef')",
    "a_frozenset": "frozenset('abcdef')",
    "a_set_of_the_block": "LETTERS",
    "items_of_a_dict": "STOCK.items()",
    "keys_of_a_dict": "STOCK.keys()",
    "enumerate": "enumerate(['a', 'b', 'c'])",
    "zip": "zip('abc', [1, 2, 3])",
    "reversed": "reversed(['a', 'b', 'c'])",
    "enumerate_of_a_set": "enumerate(set('abcdef'))",
}


@pytest.mark.parametrize("shape", [LOOP, MAP], ids=["loop", "map"])
@pytest.mark.parametrize("over", ORDERS.values(), ids=ORDERS.keys())
@item(1)
def test_a_loop_goes_over_the_same_items_in_the_same_order(
    folder: Callable[..., Folder], shape: str, over: str
) -> None:
    block = 'LETTERS = set("abcdef")\nSTOCK = {"apples": 3, "pears": 0, "plums": 7}'
    goes_on(folder(program(block, shape.format(over=over))))


@pytest.mark.parametrize(
    "over",
    [
        "rows",
        pytest.param("enumerate(rows)", marks=item(1)),
        pytest.param("iter(rows)", marks=item(1)),
    ],
)
def test_a_loop_meets_what_its_body_adds(folder: Callable[..., Folder], over: str) -> None:
    body = f"""
[rows: list[int]] = `[1, 2]`
> loop [x]: `{over}`:
  `send(x)`
  [y] << about <x>
  `rows.append(len(rows) + 1) if len(rows) < 4 else None`
= `rows`
"""
    assert len(goes_on(folder(program("", body))).sent) == 4


# The program's own Python files -------------------------------------------------------------------


@pytest.mark.parametrize(
    "notes",
    [
        pytest.param("NOTES = []\ndef add(x):\n    NOTES.append(x)\n    return NOTES", id="a_list"),
        pytest.param(
            "def counter():\n    seen = []\n    def add(x):\n        nonlocal seen\n"
            "        seen = [*seen, x]\n        return seen\n    return add\nadd = counter()",
            id="a_closure",
        ),
        pytest.param("def add(x, seen=[]):\n    seen.append(x)\n    return seen", id="a_default"),
        pytest.param(
            "COUNT = 0\ndef add(x):\n    global COUNT\n    COUNT += 1\n    return COUNT",
            id="a_global",
        ),
    ],
)
@pytest.mark.parametrize("where", ["module", "block"])
def test_a_function_goes_on_with_what_it_kept(
    folder: Callable[..., Folder], notes: str, where: str, request: pytest.FixtureRequest
) -> None:
    kept_by_name = "a_list" in request.node.name or "a_global" in request.node.name
    if where == "module" or not kept_by_name:
        request.applymarker(item(3))
    block = "from notes import add" if where == "module" else notes
    body = """
`send(add("Ankara"))`
[x] << one
`send(add("Oslo"))`
[y] << two
= `add("Izmir")`
"""
    goes_on(folder(program(block, body), files={"notes.py": notes}))


# A request fails ----------------------------------------------------------------------------------

MAILS = """
[sent: list[int]] = `[]`
> loop [i]: `[1, 2, 3, 4, 5]`:
  [x] << mail <i>
> map:
  `(str(x), send(i), sent.append(i))`
= `sorted(sent)`
"""
ALONE = """
> loop [i]: `[1, 2, 3, 4, 5]`:
  [x] << mail <i>
> map:
  `(str(x), send(i))`
= done
"""
TWO_STEPS = """
[sent: list[int]] = `[]`
> loop [i]: `[1, 2, 3, 4, 5]`:
  [x] << hello <i>
> map:
  `sent.append(-i)`
  [y] << mail <i> <x>
  `(str(y), send(i), sent.append(i))`
= `sorted(sent)`
"""


@pytest.mark.parametrize("failing", [("mail 3",), ("mail 3", "mail 5"), ("mail 1",)], ids=str)
@pytest.mark.parametrize(
    "body",
    [
        pytest.param(MAILS, id="a_shared_list", marks=item(4)),
        pytest.param(ALONE, id="nothing_shared"),
        pytest.param(TWO_STEPS, id="a_step_before_the_request", marks=item(4)),
    ],
)
def test_a_failed_request_of_a_map_is_all_that_is_left_to_do(
    folder: Callable[..., Folder], body: str, failing: tuple[str, ...]
) -> None:
    made = folder(program("", body))
    first = made.start(fails=failing)
    assert "ModelHTTPError" in (first.error or "")
    again = made.start()
    assert again.error is None, again.error
    assert sorted(again.asked) == sorted(p for p in first.asked if any(f in p for f in failing))
    assert sorted(again.sent) == ["1", "2", "3", "4", "5"]
    assert made.start().asked == []


def test_a_request_that_always_fails_does_not_hold_back_the_others(
    folder: Callable[..., Folder],
) -> None:
    made = folder(program("", MAILS))
    for _ in range(3):
        assert "ModelHTTPError" in (made.start(fails=("mail 3",)).error or "")
    assert sorted(made.start(fails=("mail 3",)).sent) == ["1", "2", "4", "5"]


@item(22)
def test_a_run_that_caught_the_error_of_a_request_ends(folder: Callable[..., Folder]) -> None:
    body = """
[x] << hello
[told: str] = ```
try:
    return str(x)
except Exception:
    return "no answer"
```
`send(told)`
= <told>
"""
    made = folder(program("", body))
    first = made.start(fails=("hello",))
    assert (first.result, first.sent) == ("no answer", ["no answer"]), first.error
    again = made.start()
    assert (again.result, again.sent, again.asked) == ("no answer", ["no answer"], [])


# The program is mended ----------------------------------------------------------------------------

TYPO = program(
    "LIMIT = 2",
    """
[n: int] = `0`
> loop [i]: `range(LIMIT)`:
  [x] << mail <i>
  `send(i)`
  `n += 1`
= `jsn.dumps(n)`
""",
)


@pytest.mark.parametrize(
    "mend",
    [
        pytest.param(lambda text: text.replace("jsn.dumps(n)", "str(n)"), id="in_its_place"),
        pytest.param(
            lambda text: "# mended\n\n" + text.replace("jsn.dumps(n)", "str(n)"),
            id="below_a_comment",
            marks=item(5),
        ),
        pytest.param(
            lambda text: text.replace("LIMIT", "import json as jsn\nLIMIT", 1),
            id="in_the_block",
            marks=item(5),
        ),
    ],
)
def test_a_mended_program_does_not_do_again_what_it_did(
    folder: Callable[..., Folder], mend: Callable[[str], str]
) -> None:
    made = folder(TYPO)
    assert "NameError" in (made.start().error or "")
    made.program = mend(made.program)
    again = made.start(divergence="lenient")
    assert (again.result, again.sent, again.asked) == ("2", ["0", "1"], []), again.stderr


@item(2)
def test_a_line_of_the_block_that_was_changed_counts(folder: Callable[..., Folder]) -> None:
    files = {"rows.csv": "ada\nben\ncem\ndan\n"}
    source = program(
        'ROWS = open("rows.csv").read().split()\nLIMIT = 2\nFIRST = ROWS[:LIMIT]',
        """
> loop [row]: `FIRST`:
  [x] << hello <row>
  `send(row)`
= `jsn.dumps(len(FIRST))`
""",
    )
    made = folder(source, files=files)
    assert made.start().sent == ["ada", "ben"]
    arrives(made)  # the rows of the first start hold; the new limit does too
    made.program = source.replace("LIMIT = 2", "LIMIT = 4").replace("jsn.dumps", "str")
    again = made.start(divergence="lenient")
    assert (again.result, again.sent) == ("4", ["ada", "ben", "cem", "dan"]), again.stderr


@item(5)
def test_nothing_finished_runs_again_before_somebody_says_so(
    folder: Callable[..., Folder],
) -> None:
    """A step above the finished ones is another one now: they could depend on it."""
    made = folder(TYPO)
    made.start()
    made.program = TYPO.replace("mail <i>", "letter <i>").replace("jsn.dumps(n)", "str(n)")
    again = made.start(divergence="lenient")
    assert again.sent == ["0", "1"], "it sent the mails again, and asked nobody"
    assert "send(i)" in (again.error or "")


@item(29)
def test_a_line_that_reads_another_value_stops_the_run(folder: Callable[..., Folder]) -> None:
    source = program(
        'import os\nCITY = os.environ["CITY"]', "`send(CITY)`\n[x] << hello\n`send(x)`\n= <x>"
    )
    made = folder(source)
    assert made.start(dies_at=2, env={"CITY": "Paris"}).died
    again = made.start(env={"CITY": "Rome"})
    assert "CITY" in (again.error or "") and "Rome" not in (again.error or "")
    assert (again.sent, again.asked) == (["Paris"], [])


# The power goes in the middle of a line -----------------------------------------------------------


@pytest.mark.parametrize("attempt", range(5))
def test_lines_that_had_ended_do_not_run_again(folder: Callable[..., Folder], attempt: int) -> None:
    body = f"""
> loop [i]: `range(1, 7)`:
  `send(i)`
  `os._exit({DIED}) if i == 4 and not os.path.exists("cut") else None`
= done
"""
    made = folder(program("import os", body.replace("os._exit(", "(open('cut', 'w'), os._exit(")))
    made.program = made.program.replace(f"({DIED}) if", f"({DIED})) if")
    assert made.start().died
    assert made.start().sent == ["1", "2", "3", "4", "5", "6"]


# What the block does to the world, and what no record can hold ------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        'OUT = open("report", "w")',
        'OUT = open("report", "a")',
        'Path("report").write_text("city")',
        'Path("old").unlink(missing_ok=True)',
    ],
)
@item(7)
def test_a_block_that_writes_is_refused_at_the_first_start(
    folder: Callable[..., Folder], line: str
) -> None:
    made = folder(
        program(f"from pathlib import Path\n{line}", "[x] << one\n`send(x)`\n= <x>"),
        files={"report": "as it was", "old": "as it was"},
    )
    first = made.start()
    assert first.error is not None and "program.kedi:7" in first.error, first.error
    assert (first.sent, first.asked) == ([], [])
    assert (made.path / "report").read_text() == (made.path / "old").read_text() == "as it was"


@pytest.mark.parametrize(
    "line",
    [
        'Path("out").mkdir(exist_ok=True)',
        'import logging\nlogging.basicConfig(filename="run.log")',
        'def save(x):\n    Path("report").write_text(x)',
    ],
    ids=["a_folder", "a_library_s_log", "a_function_that_writes"],
)
def test_a_block_may_still(folder: Callable[..., Folder], line: str) -> None:
    source = program(f"from pathlib import Path\n{line}", "[x] << one\n`send(x)`\n= <x>")
    assert folder(source).start().result == "ok: one"


@pytest.mark.parametrize(
    "line",
    [
        "IT = (i for i in range(9))",
        "IT = iter(open('rows.csv'))",
        "import queue\nIT = queue.Queue()\nIT.put(1)\nnext = lambda q: q.get()",
    ],
    ids=["a_generator", "an_open_file", "a_queue"],
)
@item(8)
def test_a_value_no_record_can_hold_is_refused_at_the_first_start(
    folder: Callable[..., Folder], line: str
) -> None:
    made = folder(
        program(line, "[x] << one\n`send(next(IT))`\n= <x>"), files={"rows.csv": "ada\nben\n"}
    )
    first = made.start()
    assert "IT" in (first.error or ""), first.error
    assert (first.sent, first.asked) == ([], [])


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(
            "import itertools\nIT = itertools.count(1)\ndraw = lambda: next(IT)", id="count"
        ),
        pytest.param(
            "import random\nrandom.seed(3)\ndraw = lambda: random.randint(0, 9999)",
            id="random",
            marks=item(8),
        ),
        pytest.param(
            "import random\nDICE = random.Random(3)\ndraw = lambda: DICE.randint(0, 9999)",
            id="a_random_of_its_own",
        ),
        pytest.param(
            "import sqlite3\nDB = sqlite3.connect('data')\n"
            "draw = lambda: DB.execute('select 7').fetchone()[0]",
            id="a_connection",
        ),
    ],
)
def test_what_a_program_draws_from_goes_on(folder: Callable[..., Folder], line: str) -> None:
    body = "`send(draw())`\n[x] << one\n`send(draw())`\n[y] << two\n= `draw()`"
    goes_on(folder(program(line, body)))


# What the program says, and what it holds ---------------------------------------------------------


@item(9)
def test_every_start_says_what_it_is(folder: Callable[..., Folder]) -> None:
    made = folder(program('print("the block ran")', "[x] << one\n`send(x)`\n[y] << two\n= <y>"))
    journal = str(made.path / ".kedi" / "durable.sqlite")
    first = made.start(dies_at=2)
    assert "run 'run' is new" in first.stderr and journal in first.stderr
    again = made.start()
    assert "run 'run' goes on" in again.stderr and journal in again.stderr
    ended = made.start()
    assert "run 'run' has finished" in ended.stderr and journal in ended.stderr
    assert (ended.result, "the block ran" in ended.stdout) == ("ok: two", False)


@pytest.mark.parametrize(
    "line", ["# Stream[str] docs", "`'Stream[str]'`", "[x] << what is Stream[str]?"]
)
@item(14)
def test_a_name_that_is_only_mentioned_refuses_nothing(
    folder: Callable[..., Folder], line: str
) -> None:
    assert folder(f"{line}\n= ok\n").start().result == "ok"
