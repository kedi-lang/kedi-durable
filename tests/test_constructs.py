"""Kedi constructs beyond requests, tools and Python: each one is crash-tested here, or refused
loudly."""

from __future__ import annotations

import stat
from typing import Any

import pytest
from conftest import Harness

from kedi_durable.inventories import run_directory


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_code_mode_switched_on_from_python_is_refused_at_its_first_cell(
    harness: Harness, adapter: str
) -> None:
    """A cell's variables live in its sandbox: a resume that replays one cell leaves them unset
    for the next (a probe saw NameError in the second cell, with a run that seemed to succeed).
    The source check refuses `> codemode:`; code mode an adapter turns on stops at its first
    cell, before the cell runs."""
    refused = harness.run(adapter, "codemode_python")
    error = refused.outcome.get("error", "")
    assert "code mode is not durable yet" in error, error
    assert harness.effects() == []


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_an_mcp_tool_replays_and_its_server_does_not_run_it_again(
    harness: Harness, adapter: str
) -> None:
    crashed = harness.run(adapter, "mcp", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    assert [e["tool"] for e in harness.effects()] == ["forecast"]
    resumed = harness.run(adapter, "mcp", PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume", resumed.outcome
    assert [e["tool"] for e in harness.effects()] == ["forecast"]
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
@pytest.mark.parametrize("mode", ["direct", "agent"])
def test_an_answer_sent_back_by_retries_replays_with_its_correction(
    harness: Harness, adapter: str, mode: str
) -> None:
    """`> retries: 1`: the first answer misses a field and goes back to the model. Both answers
    are recorded and replay; the correction is not asked again."""
    crashed = harness.run(adapter, "retries", MODE=mode, CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    assert len(harness.events(kind="invalid")) == 1
    resumed = harness.run(adapter, "retries", MODE=mode, PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume", resumed.outcome
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
@pytest.mark.parametrize("mode", ["direct", "agent"])
def test_a_request_with_an_attached_image_replays(
    harness: Harness, adapter: str, mode: str
) -> None:
    """The image a Python line loaded is recorded with the line, and the request it is attached
    to replays: on resume neither runs."""
    crashed = harness.run(adapter, "media", MODE=mode, CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, "media", MODE=mode, PHASE="resume")
    assert resumed.outcome.get("result") == "hi / fig-Oslo-resume", resumed.outcome
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_a_skill_the_agent_read_replays(harness: Harness, adapter: str) -> None:
    """`read_skill` is a read-only tool: its result is recorded, and on resume it replays with
    the requests around it."""
    crashed = harness.run(adapter, "skills", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, "skills", PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume", resumed.outcome
    assert harness.requests("resume") == ["fruit"]
    assert resumed.outcome.get("replayed", 0) >= 3, resumed.outcome


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_a_subagent_from_a_python_capability_is_refused_before_it_runs(
    harness: Harness, adapter: str
) -> None:
    """No source line names it, so the source check cannot see it: the child's first request
    runs inside the delegate_task call, which is not a Kedi procedure, and stops the run before
    it is sent. (`> workflow:` modes need such children too.)"""
    refused = harness.run(adapter, "capability_subagent")
    error = refused.outcome.get("error", "")
    assert "tool delegate_task(" in error and "ran a model request inside it" in error, error
    assert harness.requests("run") == ["tool_call"]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
@pytest.mark.parametrize("variant", ["history_processor", "history_processor_python"])
def test_a_history_processor_runs_again_and_its_requests_replay(
    harness: Harness, adapter: str, variant: str
) -> None:
    """A history processor, a Kedi procedure or a Python function, runs before every request,
    replayed or not: what it returns are the live messages, so its Python is not recorded. The
    requests it shaped replay."""
    crashed = harness.run(adapter, variant, CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, variant, PHASE="resume")
    assert resumed.outcome.get("result") == "hi / 21 / fig-Oslo-resume", resumed.outcome
    assert harness.requests("resume") == ["fruit"]


def _inventory(harness: Harness, run_id: str = "r1") -> dict[str, Any]:
    """The run's first artifact inventory as its journal rows give it on resume."""
    from kedi_durable.inventories import _fold
    from kedi_durable.store import Journal

    with Journal(harness.state / "journal.sqlite", fullfsync=False) as journal:
        return _fold(journal.inventories(run_id))["session_1"]


def _created(inventory: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        (event["ref_id"], event["created_at"])
        for event in inventory["history"]["events"]
        if event["kind"] == "artifact_created"
    ]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
@pytest.mark.parametrize(
    "variant", ["artifact_read", "artifact_read_file", "artifact_stream", "artifact_two"]
)
def test_an_artifact_is_kept_on_disk_and_read_after_a_resume(
    harness: Harness, adapter: str, variant: str
) -> None:
    """A long tool result is kept as an artifact, in the run's directory whatever the store, and
    the inventory is recorded with the tool's unit. After the crash the tool replays, and the
    model's live read_artifact finds the artifact: the same id, made once, in the history once,
    at the time the first attempt made it. Two artifacts from one response keep their ids."""
    crashed = harness.run(adapter, variant, CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    before = _created(_inventory(harness))
    resumed = harness.run(adapter, variant, PHASE="resume")
    cities = "Ankara+Izmir" if variant == "artifact_two" else "Ankara"
    assert resumed.outcome.get("result") == f"21 / fig-Oslo-resume / read {cities}", resumed.outcome
    tool = "big_stream" if variant == "artifact_stream" else "big_lookup"
    assert [e["tool"] for e in harness.effects()] == [tool] * len(cities.split("+"))
    after = _inventory(harness)
    assert _created(after) == before
    assert sorted(ref for ref, _ in before) == [
        f"tool_call_result_{n}" for n in range(1, len(cities.split("+")) + 1)
    ]
    sequences = [event["sequence"] for event in after["history"]["events"]]
    assert sequences == list(range(sequences[0], sequences[0] + len(sequences)))
    folder = run_directory(harness.state / "journal.sqlite", "r1")
    closed = [folder.parent, folder, folder / "session_1"]  # to other users
    assert {stat.S_IMODE(place.stat().st_mode) for place in closed} == {0o700}


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_an_artifact_released_before_the_crash_stays_released(
    harness: Harness, adapter: str
) -> None:
    crashed = harness.run(adapter, "artifact_release", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, "artifact_release", PHASE="resume")
    result = resumed.outcome.get("result", "")
    assert result.startswith("21 / released / fig-Oslo-resume / unread:"), resumed.outcome
    assert "released" in result.split("unread:")[1], resumed.outcome
    records = _inventory(harness)["records"]
    assert [(r["ref_id"], r["status"]) for r in records] == [("tool_call_result_1", "released")]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_an_artifact_no_record_names_is_made_again_under_its_id(
    harness: Harness, adapter: str
) -> None:
    """The process dies after Kedi wrote the artifact, before the tool's unit is recorded: no
    record names the file, so a resume deletes it, the read-only tool runs again, and makes the
    artifact again under the same id."""
    crashed = harness.run(adapter, "artifact_read", CRASH="after_artifact")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, "artifact_read", PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume / read Ankara", resumed.outcome
    assert [e["tool"] for e in harness.effects()] == ["big_lookup", "big_lookup"]
    assert [ref for ref, _ in _created(_inventory(harness))] == ["tool_call_result_1"]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_an_artifact_outlives_a_run_that_failed_and_closed_its_inventory(
    harness: Harness, adapter: str
) -> None:
    """A run that fails closes its inventories as it ends (no kill): that keeps their files, so
    the resume reads the artifact."""
    failed = harness.run(adapter, "artifact_read", FAIL_PRIMARY="quote")
    assert "503" in failed.outcome.get("error", ""), failed.outcome
    resumed = harness.run(adapter, "artifact_read", PHASE="resume")
    assert resumed.outcome.get("result", "").endswith("/ read Ankara"), resumed.outcome
    assert [e["tool"] for e in harness.effects()] == ["big_lookup"]


def test_an_artifact_a_bridge_turns_tool_makes_is_read_after_a_resume(harness: Harness) -> None:
    """The bridge's Kedi tool returns a long result, kept as an artifact. Its call is a unit
    inside the turn, so the inventory is recorded with it; after the crash the turn replays and
    the bridge's model reads the artifact live."""
    crashed = harness.run("jsonrpc", "bridge_artifact", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run("jsonrpc", "bridge_artifact", PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume / read Ankara", resumed.outcome
    assert [e["tool"] for e in harness.effects()] == ["big_lookup"]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_a_long_result_no_file_can_hold_stops_the_run(harness: Harness, adapter: str) -> None:
    """A durable run keeps artifacts on disk: a long tool result that is no text or JSON data
    (a set) cannot be kept, and the tool's unit stops the run, not the model."""
    stopped = harness.run(adapter, "artifact_set")
    error = stopped.outcome.get("error", "")
    assert "cannot keep as an artifact on disk" in error and "big_set" in error, stopped.outcome


def test_an_inventory_opened_while_the_program_runs_stops_the_run(harness: Harness) -> None:
    stopped = harness.run("pydantic", "late_inventory", MODE="direct")
    error = stopped.outcome.get("error", "")
    assert "opened an artifact inventory while it ran" in error, stopped.outcome


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_an_artifact_a_running_unit_made_is_found_again_under_its_id(
    harness: Harness, adapter: str
) -> None:
    """Izmir's artifact is in the inventory Ankara's unit recorded, and the run dies before
    Izmir's unit is recorded. The resume keeps the artifact; the tool, run again, makes the same
    content and finds it under the same id, so there is one artifact for Izmir, made once."""
    crashed = harness.run(adapter, "artifact_two", CRASH="izmir_in_flight")
    assert crashed.returncode == 17, crashed.outcome
    kept = {ref for ref, _ in _created(_inventory(harness))}
    assert len(kept) == 2, kept  # Izmir's, recorded with Ankara's unit
    # The resume sets an expiry the first attempt did not: Izmir's artifact is still found.
    resumed = harness.run(adapter, "artifact_two", PHASE="resume", ARTIFACT_EXPIRY="1h")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume / read Ankara+Izmir", (
        resumed.outcome
    )
    after = _inventory(harness)
    assert sorted(ref for ref, _ in _created(after)) == sorted(kept)
    assert len(after["records"]) == 2


def _metadata(harness: Harness) -> dict[str, Any]:
    import json

    directory = run_directory(harness.state / "journal.sqlite", "r1") / "session_1"
    [path] = directory.glob("*.json")
    return json.loads(path.read_text())


def test_an_artifact_lives_the_whole_run_by_default(harness: Harness) -> None:
    """Kedi's own one-hour default does not apply in a durable run: the artifact has no end."""
    crashed = harness.run("pydantic", "artifact_read", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    assert _metadata(harness)["ref"]["expires_at"] is None


def test_a_long_result_is_an_artifact_in_a_durable_run_with_no_artifacts_block(
    harness: Harness,
) -> None:
    """A program with no `> artifacts:` block has Kedi's default (Kedi #457 gave it to programs
    run from the command line, which is how a durable run runs one): a tool result over 100 KB
    is an artifact. In a durable run it is kept beside the journal and has no end, and a turn of
    the resumed run reads the one a kept call made."""
    crashed = harness.run("claude", "claude_artifact_default", CRASH="huge_Izmir")
    assert crashed.returncode == 17, crashed.outcome
    assert _metadata(harness)["ref"]["expires_at"] is None
    resumed = harness.run("claude", "claude_artifact_default", PHASE="resume")
    assert resumed.outcome.get("result") == "sunny / read Ankara", resumed.outcome
    assert [(e["phase"], e["city"]) for e in harness.effects()] == [
        ("run", "Ankara"),
        ("run", "Izmir"),
        ("resume", "Izmir"),
    ]
    assert sorted(ref for ref, _ in _created(_inventory(harness))) == [
        "tool_call_result_1",
        "tool_call_result_2",
    ]


@pytest.mark.parametrize(
    ("variant", "env", "resume_env", "read"),
    [
        # The run's expiry, recorded at the start: it passes while the run is down.
        ("artifact_read", {"ARTIFACT_EXPIRY": "1s"}, {}, False),
        # The same, and the resume keeps artifacts: the one recorded active lives again.
        ("artifact_read", {"ARTIFACT_EXPIRY": "1s"}, {"KEEP_ARTIFACTS": "1"}, True),
        # The program's own ttl applies when the run sets nothing.
        ("artifact_ttl", {}, {}, False),
        # The run's setting overrides the program's ttl.
        ("artifact_ttl", {"KEEP_ARTIFACTS": "1"}, {}, True),
    ],
)
def test_an_artifacts_lifetime_counts_the_time_the_run_was_down(
    harness: Harness, variant: str, env: dict[str, str], resume_env: dict[str, str], read: bool
) -> None:
    import time

    crashed = harness.run("pydantic", variant, CRASH="fruit", **env)
    assert crashed.returncode == 17, crashed.outcome
    time.sleep(1.5)  # the power comes back later
    resumed = harness.run("pydantic", variant, PHASE="resume", **resume_env)
    result = resumed.outcome.get("result", "")
    if read:
        assert result == "21 / fig-Oslo-resume / read Ankara", resumed.outcome
    else:
        assert "unread" in result and "expired" in result, resumed.outcome
    assert [e["tool"] for e in harness.effects()] == ["big_lookup"]


def test_an_artifact_setting_that_cannot_be_read_is_refused(harness: Harness) -> None:
    refused = harness.run("pydantic", "artifact_read", KEEP_ARTIFACTS="1", ARTIFACT_EXPIRY="1h")
    assert "not both" in refused.outcome.get("error", ""), refused.outcome
    bad = harness.run("pydantic", "artifact_read", ARTIFACT_EXPIRY="soon")
    assert "artifact_expiry" in bad.outcome.get("error", ""), bad.outcome


def test_two_runs_never_share_an_artifact_directory(harness: Harness) -> None:
    """A disk may take ``Job`` and ``job`` for one name, and two journals differ by suffix alone.
    A run deletes files no record of its own names, so it must not find another's."""
    journal = harness.state / "journal.sqlite"
    paths = [run_directory(journal, run_id) for run_id in ("Job", "job", "a/b", "a-b", "..", "")]
    paths.append(run_directory(harness.state / "journal.db", "job"))
    assert len({str(path).casefold() for path in paths}) == len(paths)
    assert all(path.parent.parent == harness.state for path in paths)
    assert harness.run("pydantic", "artifact_read", "Job", CRASH="fruit").returncode == 17
    assert "Izmir" in str(harness.run("pydantic", "artifact_two", "job", PHASE="other").outcome)
    resumed = harness.run("pydantic", "artifact_read", "Job", PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume / read Ankara", resumed.outcome


UNREAD = """```
from harness_tools import counted
```
~Weather(summary: str, temp: int)
[log: list[str]] = `[]`
@note(x: str) -> str:
  > tool:
      risk: read_only
  `log.append(counted(x))`
  [hi] << Say hi
  = noted
> history: enabled
> use: note
[w: Weather] << Note the word a
[b] << Name a fruit for Oslo, after <`w.temp`>
= <`(b, log)[1]`> / <b>
"""


@pytest.mark.parametrize("adapter", ["pydantic", "langchain", "jsonrpc"])
def test_an_answer_nobody_reads(harness: Harness, adapter: str) -> None:
    """A procedure the model calls asks for ``hi`` and never reads it, so the request can end after
    the call around it did. Each attempt replays what the one before recorded."""
    for phase in ("run", "resume"):
        cut = harness.run(adapter, "unread", PROGRAM=UNREAD, CRASH="fruit", PHASE=phase)
        assert cut.returncode == 17, (phase, cut.outcome, cut.stderr[-2000:])
    last = harness.run(adapter, "unread", PROGRAM=UNREAD, PHASE="last")
    assert last.outcome.get("result") == '["a"] / fig-Oslo-last', last.outcome
    assert [effect["phase"] for effect in harness.effects()] == ["run"]
