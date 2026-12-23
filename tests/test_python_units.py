"""Python in the program body is a unit: what finished does not run again on resume (#119).

Each test runs the program in a subprocess, kills it at a known point, and resumes it in another.
"""

from __future__ import annotations

import pytest
from conftest import Harness

ADAPTERS = ["pydantic", "langchain"]


def effects(harness: Harness, name: str) -> list[str]:
    return [e["phase"] for e in harness.effects() if e.get("tool") == name]


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("variant", ["world", "world_inline"])
def test_python_that_changed_the_world_does_not_run_again(
    harness: Harness, adapter: str, variant: str
) -> None:
    """Python empties a work folder and an agent's tool files a report there; the run dies on the
    next request. Before Python was recorded, the resume emptied the folder again while the tool
    replayed, and the run ended with no report and no error."""
    crashed = harness.run(adapter, variant, CRASH="fruit")
    assert crashed.returncode == 17
    resumed = harness.run(adapter, variant, PHASE="resume")
    assert resumed.outcome.get("result") == "fig-Oslo-resume / report saved: true", resumed.outcome
    assert effects(harness, "reset_workdir") == ["run"]
    assert effects(harness, "file_report") == ["run"]
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_the_prelude_runs_on_every_attempt(harness: Harness, adapter: str) -> None:
    """The documented limit: the prelude rebuilds the program in memory and runs again, so an
    effect it has outside the program repeats."""
    harness.run(adapter, "world_prelude", CRASH="fruit")
    resumed = harness.run(adapter, "world_prelude", PHASE="resume")
    assert resumed.outcome.get("result") == "fig-Oslo-resume / report saved: false", resumed.outcome
    assert effects(harness, "reset_workdir") == ["run", "resume"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_iterations_in_flight_at_once_keep_their_own_units(harness: Harness, adapter: str) -> None:
    """Both iterations' requests come from one statement and are in flight together. Each
    iteration's units are named by its index: Oslo's answer replays, Lima's runs live, and the
    map stage's Python runs for Lima only."""
    crashed = harness.run(adapter, "map_loop", MODE="direct", CRASH="loop_second")
    assert crashed.returncode == 17
    resumed = harness.run(adapter, "map_loop", MODE="direct", PHASE="resume")
    assert resumed.outcome.get("result") == "fig-Oslo-run / fig-Lima-resume", resumed.outcome
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_values_of_program_classes_replay_in_another_process(
    harness: Harness, adapter: str
) -> None:
    """A prelude class and a ~Type have no module a second process can import. Their values
    replay as the same classes, and the code that made them does not run again."""
    crashed = harness.run(adapter, "classes", MODE="direct", CRASH="fruit")
    assert crashed.returncode == 17
    resumed = harness.run(adapter, "classes", MODE="direct", PHASE="resume")
    assert resumed.outcome.get("result") == "Point 3 / Weather cold / fig-Oslo-resume", (
        resumed.outcome
    )
    assert effects(harness, "point") == ["run"]
    assert effects(harness, "cold") == ["run"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_change_in_place_reaches_what_else_holds_the_object(
    harness: Harness, adapter: str
) -> None:
    """Python appends to a loop's value, which is an element of an outer list. On replay the
    append is made in place again, so the outer list sees it."""
    harness.run(adapter, "nested_change", MODE="direct", CRASH="fruit")
    resumed = harness.run(adapter, "nested_change", MODE="direct", PHASE="resume")
    assert resumed.outcome.get("result") == '[["x"],["x"]] / fig-Oslo-resume', resumed.outcome
    assert effects(harness, "x") == ["run", "run"]  # the appends replayed; they did not run


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_value_that_cannot_be_recorded_stops_the_first_attempt(
    harness: Harness, adapter: str
) -> None:
    attempt = harness.run(adapter, "generator", MODE="direct")
    error = attempt.outcome.get("error", "")
    assert "Unrecordable" in error and "cannot record" in error and "Python at line" in error, error


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_python_that_died_midway_is_asked_about_under_ask(harness: Harness, adapter: str) -> None:
    """Under ``ask`` a Python unit's start is on disk before it runs. Python that started and
    never finished has an unknown outcome: without a terminal the resume stops; with ``rerun``
    it runs again with a warning."""
    crashed = harness.run(
        adapter, "python_block", MODE="direct", CRASH="python_block", POLICY="ask"
    )
    assert crashed.returncode == 17
    asked = harness.run(adapter, "python_block", MODE="direct", PHASE="ask")
    assert "UnknownOutcome" in asked.outcome.get("error", ""), asked.outcome
    rerun = harness.run(adapter, "python_block", MODE="direct", PHASE="rerun", POLICY="rerun")
    assert rerun.outcome.get("result") == "hi!", rerun.outcome
    assert "Python at line" in rerun.stderr and "never finished" in rerun.stderr
    assert effects(harness, "block") == ["run", "rerun"]
    assert harness.requests("rerun") == []  # "Say hi" replays


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("mode", ["direct", "agent"])
def test_an_output_schema_that_changed_is_part_of_the_request(
    harness: Harness, adapter: str, mode: str
) -> None:
    """The prelude runs on every attempt, and here it gives the output class another field. The
    recorded answer was for the first schema, so the strict run stops instead of replaying it
    (LangChain's digests used to leave the schema out, and replayed it)."""
    variant = "typed_by_python" if mode == "direct" else "typed_by_python_agent"
    harness.run(adapter, variant, MODE=mode, CRASH="fruit")
    resumed = harness.run(adapter, variant, MODE=mode, PHASE="resume")
    assert "Divergence" in resumed.outcome.get("error", ""), resumed.outcome
    assert harness.requests("resume") == []


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_resume_with_other_settings_is_refused(harness: Harness, adapter: str) -> None:
    harness.run(adapter, "plain", MODE="direct", CRASH="fruit")
    resumed = harness.run(adapter, "plain", MODE="agent", PHASE="resume")
    error = resumed.outcome.get("error", "")
    assert "RunChanged" in error and "mode 'direct' (now 'agent')" in error, error
    assert harness.requests("resume") == []


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_map_continuations_replay_in_the_order_they_ran(harness: Harness, adapter: str) -> None:
    """Lima's answer comes before Oslo's. A durable run runs map continuations in source order,
    so the appends are made, and replayed, Oslo first; the run then dies on the next request."""
    harness.run(adapter, "parallel_map_order", MODE="direct", CRASH="paris")
    resumed = harness.run(adapter, "parallel_map_order", MODE="direct", PHASE="resume")
    assert resumed.outcome.get("result", "").startswith(
        "fig-Oslo-run / fig-Lima-run / apple-resume"
    ), resumed.outcome


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_changes_made_inside_a_procedure_replay_with_the_python_that_called_it(
    harness: Harness, adapter: str
) -> None:
    """A Python line calls a procedure whose Python appends to an outer list. When the line
    replays, the procedure does not run, so the line's record carries the list's new contents."""
    harness.run(adapter, "nested_proc", MODE="direct", CRASH="fruit")
    resumed = harness.run(adapter, "nested_proc", MODE="direct", PHASE="resume")
    assert resumed.outcome.get("result") == '["a"] / fig-Oslo-resume', resumed.outcome
    assert effects(harness, "a") == ["run"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_tool_that_is_a_procedure_replays_through_its_inner_units(
    harness: Harness, adapter: str
) -> None:
    """An agent's tool is a Kedi procedure that appends to an outer list. On resume the finished
    tool runs again with its Python replaying, so the append is made again without running."""
    harness.run(adapter, "procedure_tool", CRASH="fruit")
    resumed = harness.run(adapter, "procedure_tool", PHASE="resume")
    assert resumed.outcome.get("result") == '["a"] / fig-Oslo-resume', resumed.outcome
    assert effects(harness, "a") == ["run"]
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_python_in_an_imported_module_is_recorded(harness: Harness, adapter: str) -> None:
    harness.run(adapter, "imported", MODE="direct", CRASH="fruit")
    resumed = harness.run(adapter, "imported", MODE="direct", PHASE="resume")
    assert resumed.outcome.get("result") == "a+aa / fig-Oslo-resume", resumed.outcome
    assert effects(harness, "a") == ["run"] and effects(harness, "aa") == ["run"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_set_changed_in_place_resumes_in_a_process_with_another_hash_seed(
    harness: Harness, adapter: str
) -> None:
    """A set of strings iterates in an order that depends on the process's hash seed. The state
    a change was made from is told by the set's contents, not by that order."""
    crashed = harness.run(adapter, "tag_set", MODE="direct", CRASH="fruit", PYTHONHASHSEED="1")
    assert crashed.returncode == 17
    resumed = harness.run(adapter, "tag_set", MODE="direct", PHASE="resume", PYTHONHASHSEED="2")
    assert resumed.outcome.get("result") == (
        '["beta","delta","epsilon","gamma","zeta"] / fig-Oslo-resume'
    ), resumed.outcome


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_directives_value_is_recorded_and_does_not_run_again(
    harness: Harness, adapter: str
) -> None:
    """A directive's value computed by Python is a unit: the line that empties the work folder
    for `tool_reason` does not run on resume, so the report the replayed tool filed is there."""
    harness.run(adapter, "world_directive", CRASH="fruit")
    resumed = harness.run(adapter, "world_directive", PHASE="resume")
    assert resumed.outcome.get("result") == "fig-Oslo-resume / report saved: true", resumed.outcome
    assert effects(harness, "reset_workdir") == ["run"]


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize(
    ("variant", "values"),
    [
        ("prelude_values", '[["direct","p1","p2"],2]'),
        ("prelude_inner", '["p"]'),
        ("prelude_class", '["first","p","pq"]'),
        ("prelude_client", "q"),
    ],
)
def test_what_python_does_to_the_preludes_values_is_done_again(
    harness: Harness, adapter: str, variant: str, values: str
) -> None:
    """The prelude runs again on a resume and starts its values over, and the lines that changed
    them replay: a probe saw a resumed run end with an empty list, and no error. What a line did
    to them, itself or through a prelude function or a procedure, is made again."""
    crashed = harness.run(adapter, variant, MODE="direct", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, variant, MODE="direct", PHASE="resume")
    assert resumed.outcome.get("result") == f"{values} / fig-Oslo-resume", resumed.outcome


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_tool_that_failed_after_writing_replays_up_to_its_failure(
    harness: Harness, adapter: str
) -> None:
    """The model reads the tool's error and goes on. On resume the finished call runs again to
    make its write, and stops where it failed: the failing step does not run for real."""
    crashed = harness.run(adapter, "failing_note", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, "failing_note", PHASE="resume")
    assert resumed.outcome.get("result") == '["a"] / fig-Oslo-resume', resumed.outcome
    assert effects(harness, "a") == ["run"] and effects(harness, "step_a") == ["run"]


@pytest.mark.parametrize("variant", ["tool_line_fails", "called_line_fails"])
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_what_a_line_changed_before_it_failed_is_changed_again(
    harness: Harness, adapter: str, variant: str
) -> None:
    """The model reads a tool's error, or Python catches a procedure's, and the program goes on
    with what the failing line had changed. The line's record held its error only: a resume went
    on with ``[]``."""
    crashed = harness.run(adapter, variant, CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, variant, PHASE="resume")
    assert resumed.outcome.get("result") == '[["a"],["a"]] / fig-Oslo-resume', resumed.outcome


@pytest.mark.parametrize("variant", ["tool_line_unrecordable", "called_line_unrecordable"])
def test_a_value_a_procedures_line_cannot_record_stops_the_run(
    harness: Harness, variant: str
) -> None:
    """Also when the program catches the error: it would go on without the value on a resume."""
    stopped = harness.run("pydantic", variant)
    assert "a durable run cannot record" in stopped.outcome.get("error", ""), stopped.outcome


@pytest.mark.parametrize(
    ("adapter", "variant"),
    [
        ("pydantic", "prelude_tool"),
        ("langchain", "prelude_tool"),
        ("jsonrpc", "prelude_tool_bridge"),
        ("jsonrpc", "prelude_tool_fails_bridge"),
        ("pydantic", "prelude_hook"),
        ("langchain", "prelude_hook"),
        ("pydantic", "prelude_approval"),
        ("langchain", "prelude_approval"),
    ],
)
def test_a_tool_or_a_handler_that_changes_the_prelude_stops_the_run(
    harness: Harness, adapter: str, variant: str
) -> None:
    """What a tool, a hook's handler or an approval handler does to a prelude value is in no
    record: its unit replays from its result, and the prelude makes the value again. A resume
    went on with that value and no error (``[]`` for ``["a"]``), also after a tool that changed
    it and then failed inside a harness turn. Until the change is recorded, the run stops when
    it is made, and so does every attempt after."""
    name = {"prelude_hook": "'LOG'", "prelude_approval": "'ASKED'"}.get(variant, "'NOTES'")
    for phase in ("run", "resume"):
        stopped = harness.run(adapter, variant, MODE="agent", PHASE=phase)
        error = stopped.outcome.get("error", "")
        assert "does not record that yet" in error, stopped.outcome
        assert name in error, stopped.outcome


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_tool_that_only_reads_the_prelude_runs_and_resumes(
    harness: Harness, adapter: str
) -> None:
    crashed = harness.run(adapter, "prelude_reader", CRASH="fruit")
    assert crashed.returncode == 17
    resumed = harness.run(adapter, "prelude_reader", PHASE="resume")
    assert resumed.outcome.get("result") == "[] / fig-Oslo-resume", resumed.outcome
