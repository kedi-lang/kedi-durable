"""A step that ended is compared by what it reads too, not only by its text."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from starts import SEND, Folder


@pytest.fixture
def folder(tmp_path: Path) -> Callable[..., Folder]:
    def made(block: str, body: str, **files: str) -> Folder:
        source = f"```{SEND}import os\n{block}\n```\n{body.strip()}\n"
        return Folder(tmp_path / "first", source, {f"{n}.py": text for n, text in files.items()})

    return made


CITY = 'CITY = os.environ["CITY"]'
PARIS, ROME = {"CITY": "Paris"}, {"CITY": "Rome"}
REST = "\n[x] << hello\n`send(x)`\n= <x>"


@pytest.mark.parametrize(
    "block, line, value",
    [
        (f"{CITY}\ndef mail():\n    send(CITY)", "`mail()`", "'CITY'"),
        (f'{CITY}\nTO = {{"city": CITY, "n": 1}}', "`send(TO)`", "'TO'"),
        (f"{CITY}\nclass Mail:\n    city = CITY", "`send(Mail.city)`", "'Mail.city'"),
        ("from config import CITY", "`send(CITY)`", "'CITY'"),
        ("import config", "`send(config.CITY)`", "'CITY' of the module config"),
        (CITY, "[to: str] = <CITY>\n`send(to)`", "'to'"),
        (CITY, "@mail(to: str) -> str:\n  `send(to)`\n  = ok\n[m: str] = <mail(<CITY>)>", "'to'"),
        ('CITIES = os.environ["CITY"].split()', "[y] << visit <CITIES>\n`send(y)`", "'CITIES'"),
        (CITY, "> loop [c]: `[CITY]`:\n  `send(c)`", "'CITY'"),
    ],
    ids=["a_function", "a_dict", "a_class", "a_file", "of_a_file", "a_text", "an_argument"]
    + ["a_template", "a_loop"],
)
def test_a_step_that_read_something_else_stops_the_run(
    folder: Callable[..., Folder], block: str, line: str, value: str
) -> None:
    made = folder(block, line + REST, config=f"import os\n{CITY}\n")
    first = made.start(dies_at=3 if "<<" in line else 2, env=PARIS)
    assert first.died, first.error
    for _ in range(2):  # it is no other value the next time either
        again = made.start(env=ROME)
        assert value in (again.error or ""), again.error
        assert "--lenient" in (again.error or "")
        assert "Rome" not in (again.error or "")
        assert (again.sent, again.asked) == (first.sent, [])
    assert made.start(env=PARIS).error is None, "the old value is right again"


def test_a_lenient_run_does_it_again_once_somebody_says_so(folder: Callable[..., Folder]) -> None:
    made = folder(CITY, "[y] << one\n`send(y)`\n`send(CITY)`" + REST)
    assert made.start(dies_at=3, env=PARIS).died
    assert "send(CITY)" in (made.start(env=ROME, divergence="lenient").error or "")
    again = made.start(env=ROME, divergence="lenient", go_back=True)
    assert again.sent == ["ok: one", "Paris", "Rome", "ok: hello"], again.error
    assert made.start(env=ROME).error is None


@pytest.mark.parametrize(
    "block, line, env",
    [
        ('API_KEY = os.environ["API_KEY"]', "`send(len(API_KEY))`", "API_KEY"),
        ('KEY = os.environ["API_KEY"]', "[key: str] = <KEY>\n`send(len(key))`", "API_KEY"),
        ('H = {"to": "x", "auth": os.environ["API_KEY"]}', "`send(len(H))`", "API_KEY"),
        ("ALL = dict(os.environ)", "`send(len(ALL) > 1)`", "CITY"),
        (f"{CITY}\nOTHER = 1", "`send(OTHER)`", "CITY"),
        ('OLD = os.environ["CITY"] == "London"', "`send(OLD)`", "CITY"),
    ],
    ids=["a_key", "a_key_in_a_binding", "a_key_in_a_dict", "all", "not_read", "the_same"],
)
def test_a_run_goes_on(folder: Callable[..., Folder], block: str, line: str, env: str) -> None:
    made = folder(block, line + REST)
    assert made.start(dies_at=2, env={env: "the first secret"}).died
    again = made.start(env={env: "another one of them"})
    assert again.error is None, again.error
    assert len(again.sent) == 2
    kept = b"".join(
        path.read_bytes() for path in made.path.glob(".kedi/*.sqlite*") if path.is_file()
    )
    assert b"first secret" not in kept


def test_what_lines_beside_each_other_assign_is_left_out(folder: Callable[..., Folder]) -> None:
    """A tool assigns what the line after the request reads, before it or after."""
    body = """
[n: int] = `0`
@fetch(x: str) -> str:
  `wait(x)`
  `n += 1`
  = done <x>
> approval: allow
> use: fetch
[r] << Call fetch(a) and fetch(b)
[s] << Name a fruit for Oslo
`send(n)`
= `f"{r} {s} {n}"`
"""
    wait = "import time\ndef wait(x):\n    time.sleep(0.05 if x == 'a' else 0.3)"
    made = folder(wait, body)
    for steps in range(3, 9):
        cut = made.copy(f"cut_{steps}")
        cut.start(dies_at=steps, mode="agent", script="programs")
        again = cut.start(mode="agent", script="programs")
        assert again.error is None, (steps, again.error)
