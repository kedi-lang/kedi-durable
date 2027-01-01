"""Pickle that names the program's own classes, and what a Python unit records."""

from __future__ import annotations

import itertools
import types
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Any

import pytest
from kedi.promise import KediPromise

from kedi_durable import bindings, codec, contents
from kedi_durable.errors import Divergence, Unrecordable
from kedi_durable.hooks import DurableHook, _python_label
from kedi_durable.known import Answer, Known
from kedi_durable.store import RecordedUnit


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
    future: Future[Any] = Future()
    promise = KediPromise(future, "a")
    assert contents.snapshot([promise], Runtime({})) is contents.OPAQUE
    assert not future.done()
    future.set_result({"a": "hi"})
    assert codec.loads(codec.dumps([promise], Runtime({}), what="x"), Runtime({})) == ["hi"]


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

    def assign(self, watch: bindings.Watch, **values: Any) -> None:
        """The line's code assigns these, and Kedi tells of each."""
        with watch.running():
            for name, value in values.items():
                previous, self.held[name] = self.held.get(name), value
                bindings.assigned(self.held, name, previous)

    def rebind(self, rebound: dict[str, Any], changed: dict[str, Any]) -> None:
        self.held.update({**rebound, **changed})


def recorded(answer: Answer) -> RecordedUnit:
    data = answer.written(Known({}, lambda _: None), 7, {})
    return RecordedUnit("python", "done", "d", data, "a line", 7)


def replayed(line: Line, record: RecordedUnit, **told: Any) -> Any:
    def stop(error: Exception) -> Exception:
        return error

    run: Any = SimpleNamespace(stop=stop, preludes=None)
    replay = bindings.Replay(line, record, **told)
    astray = replay.astray(run, "a line")
    if astray is not None:
        raise Divergence(astray)
    return replay.apply(run, "a line")["result"]


def test_a_record_keeps_assignments_changes_and_shared_objects() -> None:
    def program() -> Line:
        return Line({"out": ["a"], "y": 1, "keep": [], "b": None}, "out", "y")

    line = program()
    watch = bindings.Watch(line)
    line.held["out"].append("b")  # in place: the code named "out"
    line.assign(watch, y=2, b=line.held["keep"], z=["new"])  # and it ran `b = keep`
    record = recorded(watch.record("a line", line.held["keep"]))
    again = program()
    out, keep = again.held["out"], again.held["keep"]
    assert replayed(again, record) is keep and again.held["b"] is keep
    assert again.held["out"] is out == ["a", "b"]
    assert (again.held["y"], again.held["z"]) == (2, ["new"])
    for other in ({"y": 5}, {"b": 0}, {"out": ["z"]}):
        strayed = program()
        strayed.held.update(other)
        with pytest.raises(Divergence, match="is not in the state it"):
            replayed(strayed, record)


def test_what_runs_beside_a_line_can_assign_and_declare_bindings() -> None:
    """Their own records have that. The line's says what the line assigned, and code inside it."""
    line = Line({"mine": 0, "inner": 0, "theirs": 0}, "mine")
    outer = bindings.Watch(line)
    line.held.update(theirs=1, new="declared")
    line.assign(outer, mine=1)
    with outer.running():
        inside = bindings.Watch(line)
    line.assign(inside, inner=1)
    assert inside.record("a line", None).value["rebound"] == {"inner": 1}
    record = recorded(outer.record("a line", None))
    again = Line({"mine": 0, "inner": 0, "theirs": 5}, "mine")
    replayed(again, record)
    assert again.held == {"mine": 1, "inner": 1, "theirs": 5}


def test_a_line_ends_after_another_one_gave_its_bindings_other_values() -> None:
    """On a resume too. What it began with is told where it began, and what it had changed of that
    changes again, in no binding any more. If units went on without it, it can take the place of
    what those did."""
    line = Line({"n": 0, "rows": [1], "more": [1]}, "n", "rows", "more")
    watch, rows = bindings.Watch(line), line.held["rows"]
    line.held.update(n=5, rows=[2], more=[2])
    rows.append("mine")
    line.assign(watch, n=1, more=[1, "mine"])
    record = recorded(watch.record("a line", None))
    for late in (False, True):
        again = Line({"n": 0, "rows": [1], "more": [1]}, "n", "rows", "more")
        rows = again.held["rows"]
        began = bindings.Replay(again, record)
        again.held.update(n=5, rows=[2], more=[2])
        if late:
            with pytest.raises(Divergence, match="is not in the state it"):
                replayed(again, record, began=began, late=True)
        else:
            replayed(again, record, began=began)
            assert again.held == {"n": 1, "rows": [2], "more": [1, "mine"]}
            assert rows == [1, "mine"]


def test_every_object_that_a_line_changes_stays_the_object_it_is() -> None:
    """The line changes a row of a list, and what a set holds; it takes the row out, puts it into
    another list, and returns a part of it."""

    def program() -> Line:
        rows = [{"n": [1]}, {"n": [2]}]
        return Line({"rows": rows, "first": rows[0], "seen": {1}, "to": []}, "rows", "seen", "to")

    line = program()
    watch = bindings.Watch(line)
    rows, seen, to = (line.held[name] for name in ("rows", "seen", "to"))
    rows[0]["n"].append(5)
    rows[0]["to"] = to
    to.append(rows.pop(0))
    seen.add(2)
    record = recorded(watch.record("a line", to[0]["n"]))
    again = program()
    held = dict(again.held)
    first, second = held["rows"]
    assert replayed(again, record) is first["n"] and first["n"] == [1, 5]
    assert again.held["rows"] is held["rows"] and held["rows"] == [second]
    assert again.held["first"] is first and held["to"][0] is first and first["to"] is held["to"]
    assert held["seen"] == {1, 2}


def test_an_iterator_that_only_a_binding_holds_gives_way_to_its_later_self() -> None:
    """It cannot be given its later state in place. Where something else holds it too, that one
    would keep the old state: the run stops."""

    def program(**more: Any) -> Line:
        return Line({"numbers": itertools.count(1), **more}, "numbers")

    line = program()
    watch = bindings.Watch(line)
    record = recorded(watch.record("a line", next(line.held["numbers"])))
    again = program(other=[1])
    assert replayed(again, record) == 1 and next(again.held["numbers"]) == 2
    held = program()
    held.held["other"] = [held.held["numbers"]]
    with pytest.raises(Unrecordable, match=r"changed an object \(count\) that cannot be given"):
        replayed(held, record)


@pytest.mark.parametrize("numbers", [(), (5,), (3, -2), (0.5, 0.25), (2**70,)])
def test_a_counter_goes_on(numbers: tuple[Any, ...]) -> None:
    """Python 3.14's pickle cannot write one."""
    counter = itertools.count(*numbers)
    next(counter)
    again = codec.loads(codec.dumps(counter, Runtime({}), what="a counter"), Runtime({}))
    assert [next(again) for _ in range(3)] == [next(counter) for _ in range(3)]


def answered(value: Any) -> Any:
    """A binding that holds an answer which has come: Kedi keeps the promise there."""
    future: Future[Any] = Future()
    future.set_result({"w": value})
    return KediPromise(future, "w")


def test_an_answer_changed_in_place_is_recorded_and_changed_again() -> None:
    line = Line({"w": answered({"temp": 21}), "same": None}, "w")
    watch = bindings.Watch(line)
    answer = codec.settled(line.held["w"])
    answer["temp"] = 22
    line.assign(watch, same=answer)  # and it ran `same = w`
    record = recorded(watch.record("a line", answer))
    # On a resume the answer is there again, as the model gave it.
    resumed = Line({"w": answered({"temp": 21}), "same": None}, "w")
    held = codec.settled(resumed.held["w"])
    result = replayed(resumed, record)
    assert held == {"temp": 22} and result is held and resumed.held["same"] is held


def test_a_value_holds_a_preludes_object_by_its_name() -> None:
    log, runtime, name = ["a"], Runtime({}), (0, ("main", "LOG"), 0)
    own = codec.Own({id(log): (name, log)})
    mine = {"log": log, "n": 2}
    data, before = codec.dumps(mine, runtime, what="x", own=own), contents.state(mine, runtime, own)
    log.append("b")
    assert contents.state(mine, runtime, own) == before  # what became of LOG is told for LOG
    again: list[str] = []
    assert codec.loads(data, runtime, {name: again}.get)["log"] is again
    with pytest.raises(Unrecordable, match="an object of the prelude's"):
        codec.loads(data, runtime)


def test_what_a_value_holds() -> None:
    log: list[str] = []
    answered: Future[Any] = Future()
    answered.set_result({"w": [log]})
    here, deep = {id(log): log}, {"deep": [(log,)]}
    for value in (deep, KediPromise(answered, "w"), log):
        assert codec.held_in([value], {}, here) == here
    assert codec.held_in([deep], here, {id(deep): deep}) == {id(deep): deep}  # and no further
    assert not codec.held_in([["other"]], here) and not codec.held_in([deep], {})
    pending: Future[Any] = Future()
    assert not codec.held_in([KediPromise(pending, "x")], here)
    error = ValueError(log)
    try:
        raise error
    except ValueError:  # it holds a traceback now, and that the whole program
        assert codec.held_in([error, (i for i in ())], here) == here


def test_what_a_record_waits_for() -> None:
    import threading

    future: Future[Any] = Future()
    threading.Timer(0.05, future.set_result, [{"x": 1}]).start()
    codec.settle([{"deep": [KediPromise(future, "x")]}])
    assert future.done()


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

    def caught(self, error: BaseException) -> bool:
        return False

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
        _, recorded = journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        first = DurableRun(journal, "r", recorded, lambda: "s")
        hook = DurableHook(lambda: first)
        bindings: dict[str, Any] = {"out": []}
        hook.python(FakePython(bindings, "out.append(1)", first), lambda: bindings["out"].append(1))
        first.ended()
        _, recorded = journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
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
    from kedi_durable.bindings import assigned
    from kedi_durable.engine import Divergence, DurableRun
    from kedi_durable.store import Journal

    def claim(journal: Journal) -> DurableRun:
        _, recorded = journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        return DurableRun(journal, "r", recorded, lambda: "s")

    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        first = claim(journal)
        hook = DurableHook(lambda: first)
        bindings: dict[str, Any] = {"n": 0, "out": ["a"]}

        def assign() -> None:
            for name, value in {"n": 1, "out": ["a", "b"]}.items():
                previous, bindings[name] = bindings[name], value
                assigned(bindings, name, previous)

        hook.python(FakePython(bindings, "n = n + 1; out = out + ['b']", first), assign)
        first.ended()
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


def test_a_kedi_type_the_run_cannot_find_by_name_is_refused_when_recorded() -> None:
    private = types.new_class("Hidden")
    private.__module__ = "_kedi_type_introspection_Hidden_99"
    with pytest.raises(codec.Unrecordable, match="'Hidden' is not bound by that name"):
        codec.dumps(private, Runtime({}), what="x")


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
