"""Pickle that names the program's own classes, and what a Python unit records."""

from __future__ import annotations

import os
import types
from concurrent.futures import Future
from typing import Any

import pytest

from kedi_durable import bindings, codec
from kedi_durable.hooks import DurableHook, _python_label


class Runtime:
    """The parts of a running Kedi program the codec reads."""

    def __init__(self, prelude: dict[str, Any], types_: dict[str, Any] | None = None) -> None:
        self._prelude_env = prelude
        self._import_env: dict[str, Any] = {}
        self._type_env_stack = [types_ or {}]


def program_classes() -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    exec(  # noqa: S102 - classes defined the way a prelude defines them
        "class Point:\n    def __init__(self, x):\n        self.x = x\n"
        "def double(v):\n    return 2 * v\n",
        namespace,
    )
    synthetic = types.new_class("Weather")
    synthetic.__module__ = "_kedi_type_introspection_Weather_123"
    return {"Point": namespace["Point"], "double": namespace["double"], "Weather": synthetic}


def test_program_classes_and_functions_round_trip_by_name() -> None:
    first = program_classes()
    data = codec.dumps(
        {"p": first["Point"](3), "f": first["double"], "w": first["Weather"]},
        Runtime(
            {"Point": first["Point"], "double": first["double"]}, {"Weather": first["Weather"]}
        ),
        what="Python at line 1",
    )
    # Another attempt defines the classes again; the record names them, so it finds the new ones.
    again = program_classes()
    value = codec.loads(
        data,
        Runtime(
            {"Point": again["Point"], "double": again["double"]}, {"Weather": again["Weather"]}
        ),
    )
    assert type(value["p"]) is again["Point"] and value["p"].x == 3
    assert value["f"] is again["double"] and value["w"] is again["Weather"]


def test_a_value_pickle_cannot_write_names_the_unit() -> None:
    with pytest.raises(codec.Unrecordable, match="Python at line 4 left a value"):
        codec.dumps((i for i in range(2)), Runtime({}), what="Python at line 4")
    stray = program_classes()["Point"]
    with pytest.raises(codec.Unrecordable, match="line 5 left a value .* the class 'Point' has no"):
        codec.dumps(stray(1), Runtime({}), what="Python at line 5")
    unnamed = eval("lambda call: True", {"__builtins__": {}})
    assert unnamed.__module__ is None
    with pytest.raises(codec.Unrecordable, match="the function '<lambda>' has no name"):
        codec.dumps(unnamed, Runtime({}), what="Python at line 6")


def test_a_class_the_program_no_longer_defines_is_refused_on_load() -> None:
    first = program_classes()
    data = codec.dumps(first["Point"](1), Runtime({"Point": first["Point"]}), what="x")
    with pytest.raises(codec.Unrecordable, match="no longer defines"):
        codec.loads(data, Runtime({}))


def test_a_pending_promise_is_left_alone_by_a_snapshot_and_resolved_in_a_record() -> None:
    from kedi.promise import KediPromise

    future: Future[Any] = Future()
    promise = KediPromise(future, "a")
    assert codec.snapshot([promise], Runtime({})) is codec.OPAQUE
    assert not future.done()
    future.set_result({"a": "hi"})
    assert codec.loads(codec.dumps([promise], Runtime({}), what="x"), Runtime({})) == ["hi"]
    assert codec.snapshot("text", Runtime({})) is codec.SKIP
    assert codec.snapshot([1], Runtime({})) == codec.snapshot([1], Runtime({}))
    # A state is told for an immutable value too, and not for one that holds a pending promise.
    assert codec.state("text", Runtime({})) == codec.state("text", Runtime({}))
    assert codec.state("text", Runtime({})) != codec.state("other", Runtime({}))
    pending: Future[Any] = Future()
    assert codec.state([KediPromise(pending, "a")], Runtime({})) is None


class Line:
    """A Python line of a program, as Kedi hands it over: the names in it, and the bindings."""

    runtime = None

    def __init__(self, held: dict[str, Any], *names: str) -> None:
        self.held = held
        self._names = frozenset(names)

    def names(self) -> frozenset[str]:
        return self._names

    def bindings(self) -> dict[str, Any]:
        return dict(self.held)

    def rebind(self, rebound: dict[str, Any], changed: dict[str, Any]) -> None:
        self.held.update({**rebound, **changed})


def test_a_record_keeps_assignments_changes_and_shared_objects() -> None:
    shared: list[str] = ["a"]
    other: list[str] = []
    line = Line({"out": shared, "y": 1, "keep": other, "b": None}, "out", "y")
    watch = bindings.Watch(line)
    shared.append("b")  # in place: the code named "out"
    line.held.update(y=2, b=other)  # and it ran `b = keep`
    watch.left()
    record = watch.record(other)
    assert record["rebound"] == {"y": 2}
    # What each assigned binding held before: 1, and None.
    assert record["rebound_from"] == {"y": codec.state(1, None), "b": codec.state(None, None)}
    assert record["shared"] == {"b": "keep"}  # assigned an object "keep" holds: kept by name
    assert record["changed"] == {"out": ["a", "b"]}
    assert record["result"] is None and record["result_alias"] == "keep"
    again = bindings.Watch(line)
    line.held["z"] = ["new"]
    again.left()
    fresh = again.record(["new"])
    assert fresh["rebound"] == {"z": ["new"]} and fresh["result_alias"] is None


def answered(value: Any) -> Any:
    """A binding that holds an answer which has come: Kedi keeps the promise there."""
    from kedi.promise import KediPromise

    future: Future[Any] = Future()
    future.set_result({"w": value})
    return KediPromise(future, "w")


def test_an_answer_changed_in_place_is_recorded_and_changed_again() -> None:
    line = Line({"w": answered({"temp": 21}), "same": None}, "w")
    watch = bindings.Watch(line)
    answer = codec.settled(line.held["w"])
    answer["temp"] = 22
    line.held["same"] = answer  # and it ran `same = w`
    watch.left()
    record = watch.record(answer)
    assert record["changed"] == {"w": {"temp": 22}} and record["shared"] == {"same": "w"}
    assert record["result_alias"] == "w"
    # On a resume the answer is there again, as the model gave it.
    resumed = Line({"w": answered({"temp": 21}), "same": None}, "w")
    held = codec.settled(resumed.held["w"])
    result = bindings.Replay(
        resumed, codec.loads(codec.dumps(record, None, what="x"), None)
    ).apply()
    assert held == {"temp": 22} and result is held and resumed.held["same"] is held


def test_a_change_in_place_keeps_the_object() -> None:
    from pydantic import BaseModel

    from kedi_durable.bindings import change_in_place

    class Model(BaseModel):
        n: int

    class Plain:
        def __init__(self, n: int) -> None:
            self.n = n

    class Slotted:
        __slots__ = ("n",)

    items, table, members, model, plain = [1], {"a": 1}, {1}, Model(n=1), Plain(1)
    assert change_in_place(items, [1, 2]) and items == [1, 2]
    assert change_in_place(table, {"b": 2}) and table == {"b": 2}
    assert change_in_place(members, {3}) and members == {3}
    assert change_in_place(model, Model(n=5)) and model.n == 5
    assert change_in_place(plain, Plain(7)) and plain.n == 7
    assert not change_in_place(Slotted(), Slotted())
    assert not change_in_place(None, [1]) and not change_in_place([1], (1,))


def test_a_python_label_names_the_line_and_the_code() -> None:
    class Span:
        start_line = 7

    class Frame:
        span = Span()

    class Run:
        frames = (Frame(),)
        code = "x" * 80

    assert _python_label(Run()).startswith("Python at line 7 (xxx") and _python_label(
        Run()
    ).endswith("…)")
    Run.frames = ()
    Run.code = "a  +\n b"
    assert _python_label(Run()) == "Python (a + b)"


def test_without_an_active_run_python_runs_unchanged() -> None:
    assert DurableHook(lambda: None).python(object(), lambda: 5) == 5


class FakePython:
    """A Python execution as Kedi hands it to the hook, over a plain dict of bindings."""

    def __init__(self, bindings: dict[str, Any], code: str, run: Any) -> None:
        from kedi.errors import KediTraceFrame

        self.kind, self.code, self.runtime = "side_effects", code, Runtime({})
        self.frames = (KediTraceFrame(kind="python_side_effects", label="python statement"),)
        self._bindings, self._run = bindings, run

    def names(self) -> frozenset[str]:
        return frozenset({"out"})

    def bindings(self) -> dict[str, Any]:
        return dict(self._bindings)

    def rebind(self, rebound: dict[str, Any], changed: dict[str, Any]) -> None:
        self._bindings.update(rebound)
        self._bindings.update(changed)


def test_a_change_replayed_onto_another_state_stops_the_run(tmp_path: Any) -> None:
    from kedi_durable.engine import Divergence, DurableRun
    from kedi_durable.store import Journal

    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        _, recorded = journal.claim_run(
            "r", program="p", program_digest="d", identity="{}", policy="rerun"
        )
        first = DurableRun(journal, "r", recorded, lambda: "s")
        hook = DurableHook(lambda: first)
        bindings: dict[str, Any] = {"out": []}
        hook.python(FakePython(bindings, "out.append(1)", first), lambda: bindings["out"].append(1))
        first._flushed() and first._flushed().result()
        _, recorded = journal.claim_run(
            "r", program="p", program_digest="d", identity="{}", policy="rerun"
        )
        resumed = DurableRun(journal, "r", recorded, lambda: "s")
        hook = DurableHook(lambda: resumed)
        # The list is not empty when the append replays: a unit that ran after it replayed first.
        with pytest.raises(Divergence, match="not in the state it changed it from"):
            hook.python(FakePython({"out": [2]}, "out.append(1)", resumed), lambda: None)
        replay_from_empty = DurableRun(journal, "r", recorded, lambda: "s")
        hook = DurableHook(lambda: replay_from_empty)
        state: dict[str, Any] = {"out": []}
        target = state["out"]
        hook.python(FakePython(state, "out.append(1)", replay_from_empty), lambda: None)
        assert state["out"] is target and target == [1]  # changed in place, not rebound


def test_an_assignment_replayed_over_another_value_stops_the_run(tmp_path: Any) -> None:
    """Two units assign one variable. Replayed in another order, the later one's value would be
    overwritten by the earlier one's with no error: each assignment replays only over the value
    it was made over."""
    from kedi_durable.engine import Divergence, DurableRun
    from kedi_durable.store import Journal

    def claim(journal: Journal) -> DurableRun:
        _, recorded = journal.claim_run(
            "r", program="p", program_digest="d", identity="{}", policy="rerun"
        )
        return DurableRun(journal, "r", recorded, lambda: "s")

    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        first = claim(journal)
        hook = DurableHook(lambda: first)
        bindings: dict[str, Any] = {"n": 0, "out": ["a"]}

        def assign() -> None:
            bindings.update(n=1, out=["a", "b"])

        hook.python(FakePython(bindings, "n = n + 1; out = out + ['b']", first), assign)
        first._flushed() and first._flushed().result()
        for other in ({"n": 5, "out": ["a"]}, {"n": 0, "out": ["z"]}, {"out": ["a"]}):
            resumed = claim(journal)
            hook = DurableHook(lambda resumed=resumed: resumed)
            with pytest.raises(Divergence, match="is not in the state it assigned it from"):
                hook.python(FakePython(dict(other), "n = n + 1; out = out + ['b']", resumed), None)
        resumed = claim(journal)
        state: dict[str, Any] = {"n": 0, "out": ["a"]}
        DurableHook(lambda: resumed).python(
            FakePython(state, "n = n + 1; out = out + ['b']", resumed), None
        )
        assert state == {"n": 1, "out": ["a", "b"]}


def test_a_change_to_a_value_that_refers_to_itself_is_seen() -> None:
    cycle: list[Any] = []
    cycle.append(cycle)
    before = codec.snapshot(cycle, None)
    assert isinstance(before, bytes)
    cycle.append("x")
    assert codec.snapshot(cycle, None) != before


def test_a_kedi_type_the_run_cannot_find_by_name_is_refused_when_recorded() -> None:
    private = types.new_class("Hidden")
    private.__module__ = "_kedi_type_introspection_Hidden_99"
    with pytest.raises(codec.Unrecordable, match="'Hidden' is not bound by that name"):
        codec.dumps(private, Runtime({}), what="x")


def test_a_copy_is_the_same_in_processes_with_another_hash_seed() -> None:
    """A set of strings iterates in an order that depends on the process's hash seed, and a typed
    value holds such a set (the fields it was given). The state a resume compares is told by
    contents, not by that order. Parts of a value that hold no set stay with C pickle."""
    import subprocess
    import sys
    from pathlib import Path

    script = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "from pydantic import BaseModel\n"
        "from kedi_durable import codec\n"
        "class R:\n    _prelude_env = {}\n    _import_env = {}\n    _type_env_stack = [{}]\n"
        "class Report(BaseModel):\n    title: str\n    rows: list[int]\n"
        "class Tags(set):\n    pass\n"
        "Tags.__module__ = '__main__'\n"
        "values = [{'alpha', 'beta', 'gamma', 'delta'}, Report(title='t', rows=[1, 2]),\n"
        "          {'nested': [frozenset({'x', 'y', 'z'})], 'plain': list(range(500))},\n"
        "          [Tags({'alpha', 'beta', 'gamma', 'delta'})]]\n"
        "print([codec.state(value, R()) for value in values])\n"
    )
    src = str(Path(codec.__file__).resolve().parents[1])
    seen = {
        subprocess.run(
            [sys.executable, "-c", script, src],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("1", "2", "3")
    }
    assert len(seen) == 1, seen
    assert not codec._holds_set([1, "a", (2.0, None)]) and codec._holds_set([{"a", "b"}])
    assert not codec._holds_set([set(), {"only"}, frozenset()])  # no order to differ


def test_an_artifact_handle_is_recorded_as_its_inventory_and_id(tmp_path: Any) -> None:
    """A handle in a recorded value is written as the run's inventory session and the
    artifact's id, and loads bound to the inventory the run opened. A handle to an inventory the
    run does not keep cannot be recorded."""
    from kedi import _durability
    from kedi.artifacts.manager import ArtifactManager
    from kedi.artifacts.policy import ArtifactPolicy

    from kedi_durable import seam
    from kedi_durable.engine import DurableRun
    from kedi_durable.inventories import Inventories
    from kedi_durable.store import Journal

    policy = ArtifactPolicy(threshold_bytes=1)
    runtime = Runtime({})
    with Journal(tmp_path / "journal.sqlite", fullfsync=False) as journal:
        run = DurableRun(journal, "r1", {}, lambda: "", artifacts=Inventories(tmp_path / "a", []))
        seam.activate(run)
        _durability._install(DurableHook(seam.active_run))
        try:
            manager = ArtifactManager()
            handle = manager.artifactize("a long value", policy=policy)
            loaded = codec.loads(codec.dumps({"h": handle}, runtime, what="a test"), runtime)["h"]
            assert loaded.manager is manager and loaded.ref == handle.ref
            assert loaded.get_value() == "a long value"
            missing = codec.dumps(handle, runtime, what="a test").replace(
                b"artifact_1", b"artifact_9"
            )
            with pytest.raises(codec.Unrecordable, match="does not hold"):
                codec.loads(missing, runtime)
            outside = ArtifactManager(session_id="its own")
            with pytest.raises(codec.Unrecordable, match="does not keep"):
                codec.dumps(outside.artifactize("a long value", policy=policy), runtime, what="x")
            outside.close()
            manager.close()
        finally:
            _durability._uninstall()
            seam.deactivate(run)
