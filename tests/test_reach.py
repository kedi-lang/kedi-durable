"""Which of a prelude's values code can reach through the names in it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from kedi_durable.reach import Values

PRELUDE = """
log = []
rows = [1]

def by_name(): return log
def by_attribute(item): return item.log
def by_method(item): return item.log()
def by_import():
    from logging import log
    return log
def assigns():
    global log
    log = [1]
def deletes():
    global log
    del log
def inside(): return [lambda: log for _ in "ab"]
def in_a_class():
    class Kept:
        held = log
    return Kept
def everything(): return globals()["log"]
def no_eval(model): return model.eval(rows)
"""


@pytest.mark.parametrize(
    ("tool", "reached"),
    [
        ("by_name", {"log"}),
        ("by_attribute", set()),
        ("by_method", set()),
        ("by_import", set()),
        ("assigns", {"log"}),
        ("deletes", {"log"}),
        ("inside", {"log"}),
        ("in_a_class", {"log"}),
        ("no_eval", {"rows"}),
    ],
)
def test_a_name_counts_where_it_is_looked_up_as_a_global(tool, reached):
    prelude = {"__name__": "prelude"}
    exec(PRELUDE, prelude)
    values = Values({"main": SimpleNamespace(_prelude_env=prelude, _import_env={})})
    # The function is a value of the prelude itself.
    assert {name for _, name in values.reach(prelude[tool])} - {tool} == reached
    assert {("main", "log"), ("main", "rows")} <= values.reach(prelude["everything"])
