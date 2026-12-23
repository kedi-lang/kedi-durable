"""What the program does to the values its prelude defines is there again after a resume (#119).

The prelude runs again on every attempt and starts its values over. Each test runs a program whole,
and once more cut twice at its last request: the third attempt must end with the values of the
whole run.
"""

from __future__ import annotations

import json

import pytest
from conftest import Attempt, Harness


def program(prelude: str, lines: str, values: str) -> str:
    """A program that shows ``values`` after its last request, where the tests cut it."""
    block = f"```\n{prelude.strip()}\n```\n" if prelude else ""
    return (
        f"{block}~Weather(summary: str, temp: int)\n{lines.strip()}\n"
        f"[b] << Name a fruit for Oslo\n= <`(b, {values})[1]`> / <b>\n"
    )


def attempts(harness: Harness, adapter: str, source: str, **env: str) -> list[Attempt]:
    """The whole run, and the third attempt of one that is cut twice."""
    whole = harness.run(adapter, "text", "whole", PROGRAM=source, **env)
    for phase in ("run", "resume"):
        cut = harness.run(adapter, "text", PROGRAM=source, CRASH="fruit", PHASE=phase, **env)
        assert cut.returncode == 17, (phase, cut.outcome, cut.stderr[-2000:])
    return [whole, harness.run(adapter, "text", PROGRAM=source, PHASE="resume", **env)]


def assert_same_values(
    harness: Harness, adapter: str, source: str, values: str, **env: str
) -> None:
    whole, resumed = attempts(harness, adapter, source, **env)
    assert whole.outcome.get("result") == f"{values} / fig-Oslo-run", whole.outcome
    assert resumed.outcome.get("result") == f"{values} / fig-Oslo-resume", resumed.outcome


HELPERS = {
    "helpers.kedi": (
        "```\nWORDS = []\ndef keep(x):\n    WORDS.append(x)\n    return x\n"
        "def words():\n    return list(WORDS)\n```\n> export:\n  keep\n  words\n"
    ),
    # This one's own code runs when it is imported, and it imports the other one.
    "counter.kedi": (
        "```\nN = {'n': 0}\ndef count():\n    N['n'] += 1\n    return N['n']\n```\n"
        "> import: helpers\n`keep('own ' + str(count()))`\n> export:\n  count\n"
    ),
}

LINES = {
    # What a class or a function of the prelude keeps in its attributes.
    "class_attribute": (
        """
class Reg:
    n = 0
    items = []
    @classmethod
    def add(cls, x):
        cls.n += 1
        cls.items.append(x)
        return x
""",
        "[p: str] = `Reg.add('p')`\n[a] << Say hi, <p>",
        "[Reg.n, Reg.items]",
        '[1,["p"]]',
    ),
    "function_attribute": (
        "def bump():\n    bump.n += 1\n    return str(bump.n)\nbump.n = 0",
        "[p: str] = `bump()`\n[a] << Say hi, <p>",
        "[bump.n]",
        "[1]",
    ),
    # A value that another one holds: they stay one object.
    "held_value": (
        """
LOG = []
class Notes:
    def __init__(self, log):
        self.log = log
    def note(self, x):
        self.log.append(x)
        return x
NOTES = Notes(LOG)
""",
        "[p: str] = `NOTES.note('p')`\n[a] << Say hi, <p>",
        "[LOG, NOTES.log is LOG]",
        '[["p"],true]',
    ),
    "one_list_with_two_names": (
        "A = []\nB = A",
        "[p: str] = `A.append('p') or 'p'`\n[a] << Say hi, <p>",
        "[B, A is B]",
        '[["p"],true]',
    ),
    # Another object, or none, under the name.
    "assigned": (
        "LOG = []\nHOLDS = {'log': LOG}\ndef start(x):\n    global LOG\n    LOG = [x]\n    return x",
        "[p: str] = `start('p')`\n`LOG.append('q')`\n[a] << Say hi, <p>",
        "[LOG, HOLDS]",
        '[["p","q"],{"log":[]}]',
    ),
    "deleted": (
        "LOG = []\nOLD = [1]\ndef drop():\n    global OLD\n    LOG.append(OLD)\n    del OLD\n"
        "    return 'p'\ndef left():\n    return [LOG, 'OLD' in globals()]",
        "[p: str] = `drop()`\n[a] << Say hi, <p>",
        "left()",
        "[[[1]],false]",
    ),
    "through_globals": (
        "LOG = []",
        "[p: str] = `globals()['LOG'].append('p') or 'p'`\n[a] << Say hi, <p>",
        "LOG",
        '["p"]',
    ),
    # An object that is more than its attributes, and one that leaves its client out of a pickle.
    "random": (
        "import random\nRNG = random.Random(7)",
        "[p: float] = `RNG.random()`\n[a] << Say hi",
        "[p, RNG.random()]",
        "[0.32383276483316237,0.15084917392450192]",
    ),
    "client_left_out": (
        """
import threading
class Client:
    def __init__(self):
        self.lock, self.sent = threading.Lock(), []
    def __getstate__(self):
        return {'sent': self.sent}
    def send(self, x):
        with self.lock:
            self.sent.append(x)
        return x
CLIENT = Client()
""",
        "[p: str] = `CLIENT.send('p')`\n[a] << Say hi, <p>",
        "[CLIENT.send('q'), CLIENT.sent]",
        '["q",["p","q"]]',
    ),
    # A binding of a prelude value that nothing can change keeps the first attempt's.
    "id_of_the_run": (
        "import os\nfrom uuid import NAMESPACE_DNS, uuid5\n"
        "def made(phase):\n    return uuid5(NAMESPACE_DNS, phase)\n"
        "RUN_ID = made(os.environ.get('PHASE', 'run'))",
        "[mine: Any] = `RUN_ID`\n[a] << Say hi",
        "mine == made('run')",
        "true",
    ),
    # Values of the modules the program imports, changed by their functions.
    "module_value": (
        "from harness_tools import counted",
        "> import: helpers\n[p: str] = `keep('p')`\n[a] << Say hi, <p>",
        "words()",
        '["p"]',
    ),
    "two_modules": (
        "",
        "> import: helpers\n> import: counter\n[p: str] = `keep(str(count()))`\n[a] << Say hi, <p>",
        "[words(), count()]",
        '[["own 1","2"],3]',
    ),
}


@pytest.mark.parametrize("case", LINES)
def test_what_a_line_does_to_the_preludes_values_is_done_again(harness: Harness, case: str) -> None:
    prelude, lines, values, expected = LINES[case]
    source = program(prelude, lines, values)
    modules = json.dumps(HELPERS if "> import: helpers" in lines else {})
    assert_same_values(harness, "pydantic", source, expected, MODE="direct", MODULES=modules)


def test_a_value_that_can_no_longer_be_recorded_stops_the_run(harness: Harness) -> None:
    """A resume would start the value over, without what the line put into it."""
    source = program(
        "import threading\nBOX = {'n': 0}\ndef fill():\n    BOX['n'] += 1\n"
        "    BOX['lock'] = threading.Lock()\n    return 'p'",
        "[p: str] = `fill()`\n[a] << Say hi, <p>",
        "BOX['n']",
    )
    stopped = harness.run("pydantic", "text", PROGRAM=source, MODE="direct")
    error = stopped.outcome.get("error", "")
    assert "Unrecordable" in error and "'BOX'" in error, stopped.outcome


INNER = """```
LOG = []
def add(x):
    LOG.append(x)
    return x
```
[p: str] = `add('p')`
= <p>
"""


def test_a_program_that_runs_inside_another_must_leave_its_own_values(harness: Harness) -> None:
    """The prelude compiles it, and a line runs it: a second run of it would find ``LOG`` as the
    first one left it, which a resume does not know."""
    source = program(
        "from harness_tools import STATE\nfrom kedi.lang import compile_program, parse_program\n"
        "INNER = compile_program(parse_program((STATE / 'inner.kedi').read_text()))",
        "[p: str] = `INNER.run_main()`\n[a] << Say hi, <p>",
        "p",
    )
    modules = {"inner.kedi": INNER.replace("LOG.append(x)", "pass")}
    env = {"PROGRAM": source, "MODE": "direct"}
    fine = harness.run("pydantic", "text", "fine", MODULES=json.dumps(modules), **env)
    assert fine.outcome.get("result") == "p / fig-Oslo-run", fine.outcome
    for phase in ("run", "resume"):
        stopped = harness.run(
            "pydantic", "text", MODULES=json.dumps({"inner.kedi": INNER}), PHASE=phase, **env
        )
        error = stopped.outcome.get("error", "")
        assert "'LOG' in the prelude of a program that runs inside" in error, stopped.outcome


TOOLS = [
    ("pydantic", "prelude_tool", '["a"]'),
    ("langchain", "prelude_tool", '["a"]'),
    ("pydantic", "prelude_method_tool", '["a"]'),
    ("langchain", "prelude_method_tool", '["a"]'),
    ("jsonrpc", "prelude_tool_bridge", '["a"]'),
    ("jsonrpc", "prelude_tool_fails_bridge", '["a"]'),
    ("pydantic", "prelude_hook", '["h"]'),
    ("langchain", "prelude_hook", '["h"]'),
    ("pydantic", "prelude_hook_procedure", '["pre","in","post"]'),
    ("langchain", "prelude_hook_procedure", '["pre","in","post"]'),
    ("pydantic", "prelude_approval", '["q"]'),
    ("langchain", "prelude_approval", '["q"]'),
]


@pytest.mark.parametrize(("adapter", "variant", "values"), TOOLS)
def test_what_a_tool_or_a_handler_does_to_the_preludes_values_is_done_again(
    harness: Harness, adapter: str, variant: str, values: str
) -> None:
    """Their units replay from what they returned, and the prelude makes the value again: a resume
    went on with ``[]``, also after a tool that changed the value and then failed inside a harness
    turn."""
    whole = harness.run(adapter, variant, "whole")
    assert whole.outcome.get("result") == f"{values} / fig-Oslo-run", whole.outcome
    for phase in ("run", "resume"):
        cut = harness.run(adapter, variant, CRASH="fruit", PHASE=phase)
        assert cut.returncode == 17, (phase, cut.outcome, cut.stderr[-2000:])
    last = harness.run(adapter, variant, PHASE="resume")
    assert last.outcome.get("result") == f"{values} / fig-Oslo-resume", last.outcome


def test_what_the_steps_of_a_harness_do_to_the_preludes_values_is_done_again(
    harness: Harness,
) -> None:
    """The program's hooks and approval handler run inside the turn for a tool of the harness's
    own. The turn's record holds what they did; a turn that was cut makes the steps again."""
    values = json.dumps(
        [f"{step} {word}" for word in ("one", "two") for step in STEPS], separators=(",", ":")
    )
    whole = harness.run("native", "native_prelude", "whole")
    assert whole.outcome.get("result") == f"{values} / fig-run", whole.outcome
    for phase, point in (("run", "native_two"), ("resume", "fruit"), ("resume", "fruit")):
        cut = harness.run("native", "native_prelude", CRASH=point, PHASE=phase)
        assert not cut.outcome, (phase, cut.outcome, cut.stderr[-2000:])
    last = harness.run("native", "native_prelude", PHASE="resume")
    assert last.outcome.get("result") == f"{values} / fig-resume", last.outcome


STEPS = ("before", "asked", "after")


# A binding that holds a prelude's value, or a method of one: they stay one object.
KEEPER = """
class Keeper:
    def __init__(self):
        self.items = []
    def keep(self, x):
        self.items.append(x)
        return x
KEEPER = Keeper()
LOG = []
"""

ALIASES = {
    "object": ("[k: Keeper] = `KEEPER`\n[p: str] = `k.keep('p')`", "k.items, KEEPER.items"),
    "any": ("[mine: Any] = `LOG`\n`mine.append('p')`", "mine, LOG"),
    "method": ("[keep: Callable] = `KEEPER.keep`\n[p: str] = `keep('p')`", "KEEPER.items, ['p']"),
}


@pytest.mark.parametrize("case", ALIASES)
def test_a_binding_that_is_a_value_of_the_prelude_stays_it(harness: Harness, case: str) -> None:
    lines, values = ALIASES[case]
    source = program(KEEPER, f"{lines}\n[a] << Say hi", f"[{values}]")
    assert_same_values(harness, "pydantic", source, '[["p"],["p"]]', MODE="direct")
