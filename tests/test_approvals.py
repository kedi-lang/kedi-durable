"""Approvals. Each covers one run of its call: a call that finished replays with the answer it had,
and one that was cut starts again, so its handler is asked again, and the new answer decides."""

from __future__ import annotations

import pytest
from conftest import Harness

ADAPTERS = ["pydantic", "langchain"]


def phases(harness: Harness, tool: str) -> list[str]:
    return [event["phase"] for event in harness.effects() if event["tool"] == tool]


def assert_replays_whole(harness: Harness, adapter: str, variant: str, result: str) -> None:
    """One more attempt gives the same answer with nothing asked, sent or run."""
    done = len(harness.events())
    again = harness.run(adapter, variant, PHASE="again")
    assert again.outcome.get("result") == result, again.outcome
    assert again.outcome["live"] == 0 and len(harness.events()) == done, harness.events("again")


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize(
    ("crash", "asked", "filed"),
    [
        ("in_approval", ["run", "resume"], ["resume"]),
        ("after_approval", ["run"], ["resume"]),  # given, and not used yet
        ("report_before_effect", ["run", "resume"], ["resume"]),
        ("report_after_effect", ["run", "resume"], ["run", "resume"]),
        ("after_tool_checkpoint", ["run"], ["run"]),
    ],
)
def test_an_approval_covers_one_run_of_its_call(
    harness: Harness, adapter: str, crash: str, asked: list[str], filed: list[str]
) -> None:
    crashed = harness.run(adapter, "approval_allowed", CRASH=crash)
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, "approval_allowed", PHASE="resume")
    result = "fig-Oslo-resume / report saved: true"
    assert resumed.outcome.get("result") == result, resumed.outcome
    assert phases(harness, "approve") == asked
    assert phases(harness, "file_report") == filed
    assert_replays_whole(harness, adapter, "approval_allowed", result)


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_call_a_hook_and_an_approval_decided_replays_with_what_they_made_of_it(
    harness: Harness, adapter: str
) -> None:
    """The hook rewrites the city, the approval is asked about that, and the tool runs with it (and
    with the default the model left out): the call that replays is that one."""
    crashed = harness.run(adapter, "bridge_steps", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, "bridge_steps", PHASE="resume")
    result = "fig-Oslo-resume / report saved: true"
    assert resumed.outcome.get("result") == result, resumed.outcome
    assert phases(harness, "tool_hook") == phases(harness, "approve") == ["run"]
    assert [e["city"] for e in harness.effects() if e["tool"] == "file_report"] == ["ANKARA"]
    assert_replays_whole(harness, adapter, "bridge_steps", result)


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_handler_is_told_what_a_finished_call_was_answered(
    harness: Harness, adapter: str
) -> None:
    """Kedi's terminal handler keeps an "allow for the rest of the run": a resume must give it
    back, though it does not ask."""
    crashed = harness.run(adapter, "approval_remembered", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, "approval_remembered", PHASE="resume")
    assert resumed.outcome.get("result", "").endswith("report saved: true"), resumed.outcome
    told = [e for e in harness.events() if e["kind"] == "restored"]
    assert [(e["phase"], e["tool"], e["decision"]) for e in told] == [
        ("resume", "file_report", "allow")
    ]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_ask_stops_at_a_cut_call_before_its_approval_is_asked(
    harness: Harness, adapter: str
) -> None:
    crashed = harness.run(adapter, "approval_allowed", CRASH="report_after_effect")
    assert crashed.returncode == 17, crashed.outcome
    stopped = harness.run(adapter, "approval_allowed", PHASE="ask", POLICY="ask")
    assert "UnknownOutcome" in stopped.outcome.get("error", ""), stopped.outcome
    assert "tool file_report" in stopped.outcome["error"], stopped.outcome
    assert phases(harness, "approve") == ["run"]
    resumed = harness.run(adapter, "approval_allowed", PHASE="resume", POLICY="rerun")
    assert resumed.outcome["rerun_interrupted"] == 1, resumed.outcome
    assert resumed.stderr.count("started in an earlier attempt") == 1, resumed.stderr


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_stop_inside_a_handler_is_not_the_handlers_error(harness: Harness, adapter: str) -> None:
    """Kedi ends a run whose handler fails, with an error that says so. The run that stops in there
    (at a tool of the agent the handler asks, cut in the first attempt) ends with its own."""
    crashed = harness.run(adapter, "agent_handler", CRASH="tool_after_effect", TOOL_RISK="mutating")
    assert crashed.returncode == 17, crashed.outcome
    stopped = harness.run(adapter, "agent_handler", PHASE="ask", POLICY="ask", TOOL_RISK="mutating")
    error = stopped.outcome.get("error", "")
    assert "UnknownOutcome" in error and "tool lookup" in error, stopped.outcome
    assert "ApprovalHandlerError" not in error and not phases(harness, "file_report")
    resumed = harness.run(
        adapter, "agent_handler", PHASE="resume", POLICY="rerun", TOOL_RISK="mutating"
    )
    result = "fig-Oslo-resume / report saved: true"
    assert resumed.outcome.get("result") == result, resumed.outcome
    assert phases(harness, "file_report") == ["resume"]
    assert_replays_whole(harness, adapter, "agent_handler", result)


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_judge_is_asked_again_about_a_cut_call(harness: Harness, adapter: str) -> None:
    """The judge's request was answered before the crash: that answer is about the first run."""
    crashed = harness.run(adapter, "judged_approval", CRASH="report_before_effect")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, "judged_approval", PHASE="resume")
    result = "fig-Oslo-resume / report saved: true"
    assert resumed.outcome.get("result") == result, resumed.outcome
    assert harness.requests("run").count("judge") == harness.requests("resume").count("judge") == 1
    assert_replays_whole(harness, adapter, "judged_approval", result)


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize(("second", "filed"), [("deny", []), ("edit", ["Izmir"])])
def test_the_second_answer_decides_the_call(
    harness: Harness, adapter: str, second: str, filed: list[str]
) -> None:
    crashed = harness.run(adapter, "approval_allowed", CRASH="report_before_effect")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, "approval_allowed", PHASE="resume", SECOND=second)
    result = f"fig-Oslo-resume / report saved: {str(bool(filed)).lower()}"
    assert resumed.outcome.get("result") == result, resumed.outcome
    assert [e["city"] for e in harness.effects() if e["tool"] == "file_report"] == filed
    assert_replays_whole(harness, adapter, "approval_allowed", result)


@pytest.mark.parametrize("adapter", [*ADAPTERS, "jsonrpc"])
@pytest.mark.parametrize(
    ("second", "log", "ran"),
    [
        ("allow", '["first a","second a"]', ["first a", "second a"]),
        ("edit", '["first b","second b"]', ["first a", "first b", "second b"]),
        ("deny", "[]", ["first a"]),
    ],
)
def test_a_cut_procedure_goes_on_unless_the_second_answer_changes_the_call(
    harness: Harness, adapter: str, second: str, log: str, ran: list[str]
) -> None:
    """A procedure died between its two steps. Allowed again, it goes on after the first; given
    other arguments it is another call, and starts over; denied, it does not run, and what its
    first step did to the program is not there."""
    variant = "bridge_approved_procedure" if adapter == "jsonrpc" else "approved_procedure"
    crashed = harness.run(adapter, variant, CRASH="note_a")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, variant, PHASE="resume", SECOND=second)
    result = f"{log} / fig-Oslo-resume"
    assert resumed.outcome.get("result") == result, resumed.outcome
    assert phases(harness, "approve") == ["run", "resume"]
    assert [e["tool"] for e in harness.effects() if e["tool"] != "approve"] == ran
    assert_replays_whole(harness, adapter, variant, result)


def test_an_approval_inside_a_harness_turn_is_asked_again_when_its_call_was_cut(
    harness: Harness,
) -> None:
    """A bridge's turn dies while its Kedi tool runs. The bridge makes the call again; its hook
    replays, its approval is asked."""
    crashed = harness.run("jsonrpc", "bridge_steps", MODE="agent", CRASH="report_before_effect")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run("jsonrpc", "bridge_steps", MODE="agent", PHASE="resume")
    result = "fig-Oslo-resume / report saved: true"
    assert resumed.outcome.get("result") == result, resumed.outcome
    assert phases(harness, "approve") == ["run", "resume"]
    assert phases(harness, "tool_hook") == ["run"]
    assert_replays_whole(harness, "jsonrpc", "bridge_steps", result)
