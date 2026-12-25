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
    # Its class takes a lock to be written, and the units inside a line end while the line has it.
    "lock_held_by_the_line": (
        """
import threading
class Store:
    def __init__(self):
        self.lock, self.items = threading.Lock(), []
    def __getstate__(self):
        with self.lock:
            return {'items': list(self.items)}
    def fill(self, ask, x):
        with self.lock:
            self.items.append(ask(x))
STORE = Store()
""",
        "@ask(x: str) -> str:\n  [a] << Say hi, <x>\n  [n: int] = `len(STORE.items)`\n  = <x> <n>\n"
        "`STORE.fill(ask, 'p')`\n`STORE.fill(ask, 'q')`",
        "STORE.items",
        '["p 0","q 1"]',
    ),
    # What that class leaves out can be a number that it works out again from the rest.
    "stale_cache": (
        """
from functools import cached_property
class Doc:
    def __init__(self, words):
        self.words = words
    @cached_property
    def count(self):
        return len(self.words)
    def add(self, word):
        self.words.append(word)
        self.__dict__.pop('count', None)
        return word
    def __getstate__(self):
        return {'words': self.words}
DOC = Doc(['zero'])
FIRST = DOC.count
""",
        "[p: str] = `DOC.add('p')`\n[a] << Say hi, <p>",
        "DOC.count",
        "2",
    ),
    # Objects that hold their parts for ever, or that others are a view of.
    "tuple_with_attributes": (
        "from collections import namedtuple\nclass State(namedtuple('State', 'log')):\n    pass\n"
        "STATE = State([])",
        "[p: str] = `STATE.log.append('p') or 'p'`\n[a] << Say hi, <p>",
        "[STATE.log.append('q'), STATE.log]",
        '[null,["p","q"]]',
    ),
    "namespace_and_view": (
        "from types import MappingProxyType, SimpleNamespace\nCONFIG = {'n': 0}\n"
        "SHOWN = MappingProxyType(CONFIG)\nSTATE = SimpleNamespace(n=0)\n"
        "def bump():\n    CONFIG['n'] += 1\n    STATE.n += 1\n    return SHOWN['n'] + STATE.n",
        "[state: Any] = `STATE`\n[p: int] = `bump()`\n[a] << Say hi, <p>",
        "[bump(), state.n]",
        "[4,2]",
    ),
    # A class whose objects are their own attributes, or that pickle cannot make again.
    "own_attributes": (
        "class Settings(dict):\n    def __init__(self, **items):\n        super().__init__(items)\n"
        "        self.__dict__ = self\nCONFIG = Settings(n=1)\nBOX = [Settings(n=5)]\n"
        "def bump():\n    CONFIG.n += 1\n    BOX.append(Settings(n=BOX[-1].n + 1))\n    return 'p'",
        "[p: str] = `bump()`\n[a] << Say hi, <p>",
        "[bump(), CONFIG['n'], [b['n'] for b in BOX]]",
        '["p",3,[5,6,7]]',
    ),
    "made_with_arguments": (
        """
from collections import OrderedDict
class Missing(Exception):
    def __init__(self, name, code):
        super().__init__(f'{name} is missing')
        self.name, self.code = name, code
class Cache(OrderedDict):
    def __init__(self, size):
        super().__init__()
        self.size = size
CACHE, FAILED = Cache(2), []
def put(key):
    CACHE[key] = 1
    FAILED.append(Missing(key, 404))
    return key
""",
        "[p: str] = `put('p')`\n[a] << Say hi, <p>",
        "[put('q'), list(CACHE), CACHE.size, [e.code for e in FAILED]]",
        '["q",["p","q"],2,[404,404]]',
    ),
    # A name that stands for a module, a function or a method, and a class inside a class.
    "module_on_first_use": (
        "js = None\ndef text(x):\n    global js\n    if js is None:\n        import json as js\n"
        "    return js.dumps(x)",
        "[p: str] = `text(1)`\n[a] << Say hi, <p>",
        "text(2)",
        "2",
    ),
    "function_chosen": (
        "PICK = None\ndef fast(x):\n    return 'fast ' + x\ndef slow(x):\n    return 'slow ' + x\n"
        "PICK = slow\ndef choose():\n    global PICK\n    PICK = fast\n    return 'p'",
        "[p: str] = `choose()`\n[a] << Say hi, <p>",
        "PICK('1')",
        "fast 1",
    ),
    "class_inside_a_class": (
        "class Config:\n    class Limits:\n        used = 0\n"
        "def use():\n    Config.Limits.used += 1\n    return 'p'",
        "[p: str] = `use()`\n[a] << Say hi, <p>",
        "[use(), Config.Limits.used]",
        '["p",2]',
    ),
    # The same contents, held in another way.
    "held_twice_from_now_on": (
        "STATE = {'default': [], 'current': []}\ndef use_default():\n"
        "    STATE['current'] = STATE['default']\n    return 'p'",
        "[p: str] = `use_default()`\n[a] << Say hi, <p>",
        "[STATE['current'].append('q'), STATE]",
        '[null,{"default":["q"],"current":["q"]}]',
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
