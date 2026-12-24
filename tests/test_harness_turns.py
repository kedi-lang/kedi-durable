"""A JSON-RPC bridge's turns, crashed and resumed: Kedi's reference bridge (Node.js) in test
mode, so every model request the bridge makes comes back to the scripted model."""

from __future__ import annotations

import json
import shutil

import pytest
from conftest import Harness

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def test_a_finished_turn_replays_whole_and_the_conversation_goes_on(harness: Harness) -> None:
    """The first turn calls a Kedi tool; the run dies in the second. On resume the first turn
    replays without the bridge, the tool does not run again, and the second turn, run again,
    sees the same conversation. A third attempt replays everything."""
    crashed = harness.run("jsonrpc", "bridge", MODE="agent", CRASH="fruit")
    assert crashed.returncode == 17
    resumed = harness.run("jsonrpc", "bridge", MODE="agent", PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume", resumed.outcome
    assert resumed.outcome.get("rerun_interrupted") == 1
    assert [e["phase"] for e in harness.effects() if e["tool"] == "lookup"] == ["run"]
    assert harness.requests("resume") == ["fruit"]
    seen = {e["phase"]: e["messages"] for e in harness.events() if e["kind"] == "seen"}
    assert seen["resume"] == 5  # the first turn's messages, then the second turn's prompt
    again = harness.run("jsonrpc", "bridge", MODE="agent", PHASE="again")
    assert again.outcome.get("result") == "21 / fig-Oslo-resume"
    assert again.outcome.get("live") == 0 and harness.requests("again") == []


def test_a_replayed_turn_counts_its_requests_against_the_budget(harness: Harness) -> None:
    """Three requests are allowed; the program makes four. An uninterrupted run stops at the
    fourth, and so does the resume: the replayed turn counts its two requests again."""
    crashed = harness.run("jsonrpc", "bridge_budget", MODE="agent", CRASH="fruit")
    assert crashed.returncode == 17
    resumed = harness.run("jsonrpc", "bridge_budget", MODE="agent", PHASE="resume")
    assert "RunBudgetExceeded" in resumed.outcome.get("error", ""), resumed.outcome
    assert "raw invoke c" in resumed.outcome["error"] or "Lima" in resumed.outcome["error"]


def test_a_finished_turns_procedure_calls_make_their_writes_again(harness: Harness) -> None:
    """The bridge's turn calls a Kedi procedure twice; each appends to an outer list. The run
    dies after the turn. On resume the turn replays without the bridge, and each call runs again
    with its Python replaying: the appends are made again, and nothing runs twice."""
    crashed = harness.run("jsonrpc", "bridge_notes", MODE="agent", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run("jsonrpc", "bridge_notes", MODE="agent", PHASE="resume")
    assert resumed.outcome.get("result") == '["a","b"] / fig-Oslo-resume', resumed.outcome
    assert [e["tool"] for e in harness.effects()] == ["a", "b"]
    assert harness.requests("resume") == ["fruit"]


def test_a_turn_killed_inside_a_call_is_sent_again_and_its_finished_call_replays(
    harness: Harness,
) -> None:
    """The run dies inside the turn's second call. The bridge sends the turn again from the
    start: the first call replays (its append made again, not run), the second runs again."""
    crashed = harness.run("jsonrpc", "bridge_notes", MODE="agent", CRASH="note_b")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run("jsonrpc", "bridge_notes", MODE="agent", PHASE="resume")
    assert resumed.outcome.get("result") == '["a","b"] / fig-Oslo-resume', resumed.outcome
    assert [e["tool"] for e in harness.effects() if e["tool"] == "a"] == ["a"]


def test_a_call_that_failed_in_a_finished_turn_makes_its_writes_again(harness: Harness) -> None:
    """A procedure appends to an outer list, then fails; the bridge's model reads the error and
    the turn goes on to its answer. A probe saw the append lost on resume, and no error."""
    crashed = harness.run("jsonrpc", "bridge_failing_note", MODE="agent", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run("jsonrpc", "bridge_failing_note", MODE="agent", PHASE="resume")
    assert resumed.outcome.get("result") == '["a"] / fig-Oslo-resume', resumed.outcome
    assert [e["phase"] for e in harness.effects() if e["tool"] in ("a", "step_a")] == ["run"] * 2


def test_an_approval_and_a_hook_inside_a_turn_replay_with_it(harness: Harness) -> None:
    """Inside the first turn Kedi asks an approval handler and runs a pre_tool_use hook before the
    tool files its report. They are part of the turn: on resume none of them runs again."""
    crashed = harness.run("jsonrpc", "bridge_steps", MODE="agent", CRASH="fruit")
    assert crashed.returncode == 17
    first = {e["tool"] for e in harness.effects() if e["phase"] == "run"}
    assert {"approve", "tool_hook", "file_report"} <= first
    resumed = harness.run("jsonrpc", "bridge_steps", MODE="agent", PHASE="resume")
    assert resumed.outcome.get("result") == "fig-Oslo-resume / report saved: true", resumed.outcome
    assert [e for e in harness.effects() if e["phase"] == "resume"] == []


def test_an_acp_prompt_that_finished_replays_and_one_that_was_cut_meets_the_policy(
    harness: Harness,
) -> None:
    """Each prompt to an ACP agent is a turn. The agent cuts the run's power when the second
    prompt reaches it. On resume the first prompt is not sent again; the second never finished,
    and what the agent did with it is unknown: ``ask`` stops, ``rerun`` sends it again."""
    result = "echo:first / echo:Name a fruit for Oslo, after echo:first"
    crashed = harness.run("acp", "acp", CRASH="acp_fruit")
    assert crashed.returncode == -9
    asked = harness.run("acp", "acp", PHASE="ask", POLICY="ask")
    assert "UnknownOutcome" in asked.outcome.get("error", ""), asked.outcome
    resumed = harness.run("acp", "acp", PHASE="resume", POLICY="rerun")
    assert resumed.outcome.get("result") == result, resumed.outcome
    assert (resumed.outcome["replayed"], resumed.outcome["rerun_interrupted"]) == (1, 1)
    sent = [(e["phase"], e["prompt"]) for e in harness.effects() if e.get("tool") == "acp"]
    fruit = "Name a fruit for Osl"
    assert sent == [("run", "first"), ("run", fruit), ("resume", fruit)]
    again = harness.run("acp", "acp", PHASE="again")
    assert again.outcome.get("result") == result and again.outcome["live"] == 0, again.outcome
    assert len(harness.effects()) == 3


def test_an_a2a_message_that_finished_replays_and_one_that_was_cut_meets_the_policy(
    harness: Harness,
) -> None:
    """Each message to an A2A agent is a turn. The run dies while the agent has the second
    message. On resume the first is not sent again, and the second goes on the context the
    replayed first one came back with. What the agent did with the second is unknown: ``ask``
    stops, ``rerun`` sends it again (the agent starts a second task for it)."""
    result = "echo:first / echo:Name a fruit for Oslo, after echo:first"
    crashed = harness.run("a2a", "a2a", CRASH="a2a_fruit")
    assert crashed.returncode == 17
    asked = harness.run("a2a", "a2a", PHASE="ask", POLICY="ask")
    assert "UnknownOutcome" in asked.outcome.get("error", ""), asked.outcome
    resumed = harness.run("a2a", "a2a", PHASE="resume", POLICY="rerun")
    assert resumed.outcome.get("result") == result, resumed.outcome
    assert (resumed.outcome["replayed"], resumed.outcome["rerun_interrupted"]) == (1, 1)
    sent = [
        (e["phase"], e["prompt"], e["context"]) for e in harness.effects() if e.get("tool") == "a2a"
    ]
    fruit = "Name a fruit for Osl"
    assert sent == [
        ("run", "first", None),
        ("run", fruit, "context-1"),
        ("resume", fruit, "context-1"),
    ]
    again = harness.run("a2a", "a2a", PHASE="again")
    assert again.outcome.get("result") == result and again.outcome["live"] == 0, again.outcome


def claude_sessions(harness: Harness, phase: str) -> list[tuple[str | None, bool]]:
    """The Claude queries of a phase: the session each went on from, and whether it was asked to
    continue."""
    return [(e["resumed"], e["continued"]) for e in harness.events(phase, "claude")]


def test_a_claude_turn_that_finished_replays_and_the_one_cut_continues_on_a_session_of_its_own(
    harness: Harness,
) -> None:
    """Two turns of the Claude harness in one conversation; the run dies in the second. On
    resume the first replays without Claude (its tool does not run again). The second is asked
    to continue, on a new session forked from the one its first attempt ran on: a Claude Code
    process that outlived the run may still be writing that one (seen live)."""
    crashed = harness.run("claude", "claude", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    [(_, _), (first_turn, _)] = claude_sessions(harness, "run")
    sessions = [e["session"] for e in harness.events("run", "claude")]
    assert first_turn == sessions[0]  # the second turn forks the first turn's session
    resumed = harness.run("claude", "claude", PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume", resumed.outcome
    assert claude_sessions(harness, "resume") == [(sessions[1], True)]
    assert harness.events("resume", "claude")[0]["session"] not in sessions
    assert [e["phase"] for e in harness.effects() if e.get("tool") == "lookup"] == ["run"]
    again = harness.run("claude", "claude", PHASE="again")
    assert again.outcome.get("result") == "21 / fig-Oslo-resume", again.outcome
    assert again.outcome["live"] == 0 and harness.events("again", "claude") == []


def test_a_codex_turn_that_finished_replays_and_the_one_cut_continues_on_its_thread(
    harness: Harness,
) -> None:
    """Two turns of Codex in one conversation; the run dies in the second. On resume the first
    replays without Codex (its tool does not run again), and Codex is asked to continue the second,
    on the same thread."""
    assert harness.run("codex", "codex", CRASH="fruit").returncode == 17
    resumed = harness.run("codex", "codex", PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume", resumed.outcome
    assert [e["continued"] for e in harness.events("run", "codex")] == [False, False]
    assert [e["continued"] for e in harness.events("resume", "codex")] == [True]
    assert len({e["thread"] for e in harness.events(kind="codex")}) == 1
    assert [e["phase"] for e in harness.effects()] == ["run"]
    again = harness.run("codex", "codex", PHASE="again")
    assert (again.outcome.get("result"), again.outcome["live"]) == ("21 / fig-Oslo-resume", 0)


def test_a_codex_turn_that_finished_unrecorded_is_not_asked_again(harness: Harness) -> None:
    """Codex answered the second turn, and the run died before it recorded that: the thread holds
    the answer."""
    env = {"CRASH": "codex_answered", "CRASH_AT_TURN": "2"}
    assert harness.run("codex", "codex", **env).returncode == 17
    resumed = harness.run("codex", "codex", PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-run", resumed.outcome
    assert harness.events("resume", "codex") == []


@pytest.mark.parametrize(
    ("variant", "fails", "said", "goes_on"),
    [
        pytest.param("codex_seen", {"CODEX_LIMIT": "1"}, "usage limit", True, id="limit"),
        pytest.param("codex_hook_fails", {"HOOK_FAILS": "b"}, "no disk", False, id="hook"),
    ],
)
def test_a_codex_turn_that_failed_goes_on_if_codex_did_not_finish_it(
    harness: Harness, variant: str, fails: dict[str, str], said: str, goes_on: bool
) -> None:
    """A turn that met a limit stays in its thread, and the next start goes on with it. After an
    error of a hook Codex finished the turn, without what the call would have given: that turn
    leaves the thread, and is sent again. Either way the call that had finished is not made again."""
    failed = harness.run("codex", variant, MODE="agent", **fails)
    assert said in failed.outcome.get("error", ""), failed.outcome
    assert len(harness.events("run", "codex_reverted")) == (0 if goes_on else 1)
    resumed = harness.run("codex", variant, PHASE="resume", MODE="agent")
    log = [f"{when} {word}" for word in "ab" for when in ("pre", "in", "post")]
    result = f"{json.dumps(log, separators=(',', ':'))} / fig-Oslo-resume"
    assert resumed.outcome.get("result") == result, resumed.outcome
    assert [e["continued"] for e in harness.events("resume", "codex")] == [goes_on, False]
    assert harness.events("resume", "codex_reverted") == []
    again = harness.run("codex", variant, PHASE="again", MODE="agent")
    assert (again.outcome.get("result"), again.outcome.get("live")) == (result, 0), again.outcome


@pytest.mark.parametrize("cut", ["note_a", "note_b", "codex_answered", "fruit"])
@pytest.mark.parametrize(
    "variant",
    ["codex_seen", "codex_seen_procedure", "codex_seen_procedure_first", "bridge_seen_procedure"],
)
def test_what_the_hooks_of_a_turns_calls_wrote_is_there_once(
    harness: Harness, variant: str, cut: str
) -> None:
    """Hooks add to a list of the prelude before and after each call of a turn, and so does the
    call. Cut before, in or after a call, the resumed run has each entry once, in order. A call's
    id is another one in every attempt: on Codex Kedi makes one up, a bridge gives its model's.
    (Live, a hook with a Kedi procedure stopped every resume.)"""
    adapter = "jsonrpc" if variant.startswith("bridge") else "codex"
    if adapter == "jsonrpc" and cut == "codex_answered":
        pytest.skip("Codex keeps a turn's answer; a bridge does not")
    log = [f"{when} {word}" for word in "ab" for when in ("pre", "in", "post")]
    env = {"CRASH_AT_TURN": "2" if "first" not in variant else "1", "MODE": "agent"}
    assert harness.run(adapter, variant, CRASH=cut, **env).returncode == 17
    resumed = harness.run(adapter, variant, PHASE="resume", MODE="agent")
    result = f"{json.dumps(log, separators=(',', ':'))} / fig-Oslo-resume"
    assert resumed.outcome.get("result") == result, resumed.outcome
    again = harness.run(adapter, variant, PHASE="again", MODE="agent")
    assert (again.outcome.get("result"), again.outcome.get("live")) == (result, 0), again.outcome


@pytest.mark.parametrize("cut", ["note_a2", "note_b2", "fruit"])
@pytest.mark.parametrize("order", ["a1 b1 b2 a2", "b1 a1 b2 a2"])
@pytest.mark.parametrize("adapter", ["codex", "claude", "native"])
def test_calls_that_ran_at_the_same_time_replay_at_the_same_time(
    harness: Harness, adapter: str, order: str, cut: str
) -> None:
    """A harness makes two calls at once, and their steps take turns: each puts a row into a list
    of the prelude, and then changes it there. Live, Codex made two such calls, and a finished turn
    replayed one after the other: the second one's row was in the list already, from a record of
    the first, and no start of the run went on from there."""
    variant = f"{adapter}_beside"
    env = {"MODE": "agent", "ORDER": order, "CLAUDE_TOGETHER": "1"}
    assert harness.run(adapter, variant, CRASH=cut, **env).returncode in (17, -9)
    rows = [["a", 2], ["b", 2]] if order.startswith("a") else [["b", 2], ["a", 2]]
    fruit = "fig-resume" if adapter == "native" else "fig-Oslo-resume"
    result = f"{json.dumps(rows, separators=(',', ':'))} / {fruit}"
    resumed = harness.run(adapter, variant, PHASE="resume", **env)
    assert resumed.outcome.get("result") == result, resumed.outcome
    again = harness.run(adapter, variant, PHASE="again", **env)
    assert (again.outcome.get("result"), again.outcome.get("live")) == (result, 0), again.outcome
    assert sorted(e["tool"] for e in harness.effects()) == ["a1", "a2", "b1", "b2"]


@pytest.mark.parametrize("cut", ["note_b", "codex_between"])
@pytest.mark.parametrize("variant", ["codex_seen", "codex_seen_procedure"])
def test_codex_is_told_what_the_calls_of_a_cut_script_returned(
    harness: Harness, variant: str, cut: str
) -> None:
    """Codex made both calls from one script, and its model reads nothing of a script that was cut.
    Live, it answered "the interruption returned no results, so I can't tell which calls
    finished", and the run ended with that. The continue message says what the calls returned."""
    env = {"MODE": "agent", "CODEX_SCRIPT": "1"}
    assert harness.run("codex", variant, CRASH=cut, **env).returncode == 17
    resumed = harness.run("codex", variant, PHASE="resume", **env)
    log = [f"{when} {word}" for word in "ab" for when in ("pre", "in", "post")]
    result = f"{json.dumps(log, separators=(',', ':'))} / fig-Oslo-resume"
    assert resumed.outcome.get("result") == result, resumed.outcome
    assert [e["phase"] for e in harness.effects() if e["tool"] == "a"] == ["run"]
    again = harness.run("codex", variant, PHASE="again", **env)
    assert (again.outcome.get("result"), again.outcome.get("live")) == (result, 0), again.outcome


@pytest.mark.parametrize("cut", ["note_b", "codex_between"])
def test_a_run_that_stops_inside_a_codex_turn_ends_the_turn_there(
    harness: Harness, cut: str
) -> None:
    """Asked to continue, the model makes a finished call again, and the run stops, since it cannot
    tell whether that is the same call. Live, the model read the error, answered without that
    call, and the next start took this answer as the turn's. The turn ends where the run stops,
    so each start stops again, until a lenient one takes the call as the same."""
    env = {"MODE": "agent", "CODEX_SCRIPT": "again"}
    assert harness.run("codex", "codex_seen_procedure", CRASH=cut, **env).returncode == 17
    for phase in ("resume", "second"):
        stopped = harness.run("codex", "codex_seen_procedure", PHASE=phase, **env)
        assert "cannot tell which" in stopped.outcome.get("error", ""), stopped.outcome
        assert len(harness.events(phase, "codex_interrupted")) == 1
        assert not [e for e in harness.events(phase, "request") if e["reply"] == "final"]
    lenient = harness.run(
        "codex", "codex_seen_procedure", PHASE="lenient", DIVERGENCE="lenient", **env
    )
    log = [f"{when} {word}" for word in "ab" for when in ("pre", "in", "post")]
    result = f"{json.dumps(log, separators=(',', ':'))} / fig-Oslo-lenient"
    assert lenient.outcome.get("result") == result, lenient.outcome
    assert [e["phase"] for e in harness.effects() if e["tool"] == "a"] == ["run"]
    again = harness.run("codex", "codex_seen_procedure", PHASE="again", **env)
    assert (again.outcome.get("result"), again.outcome.get("live")) == (result, 0), again.outcome


@pytest.mark.parametrize("stops", ["pre", "post", "line", "swallowed", "wrapped"])
def test_the_call_a_run_stopped_in_is_told_as_interrupted(harness: Harness, stops: str) -> None:
    """The call the run stopped in has no result, whatever its code made of the run's error: it is
    not recorded, and Codex is never told that error as the call's answer."""
    env = {"MODE": "agent", "CODEX_SCRIPT": "1"}
    interrupted = [['{"x": "a"}', "finished"], ['{"x": "b"}', "was interrupted"]]
    for phase, told in (("run", []), ("resume", interrupted), ("second", interrupted)):
        stopped = harness.run("codex", "codex_stops", PHASE=phase, STOPS=stops, **env)
        assert "Unrecordable" in stopped.outcome.get("error", ""), stopped.outcome
        assert harness.events(phase, "codex")[-1]["told"] == told
    last = harness.run("codex", "codex_stops", PHASE="last", **env)
    log = [f"{when} {word}" for word in "ab" for when in ("pre", "post")]
    result = f"{json.dumps(log, separators=(',', ':'))} / fig-Oslo-last"
    assert last.outcome.get("result") == result, last.outcome


def test_a_run_that_stops_in_an_approval_of_codexs_own_tool_ends_the_turn_there(
    harness: Harness,
) -> None:
    """The handler changes a value of the prelude, which a turn Codex can go on with does not
    record. Codex gets no answer to its request: declined, it would end its turn without the
    command, and the next start would take that for the turn's answer."""
    for phase in ("run", "resume"):
        stopped = harness.run("codex", "codex_native", PHASE=phase, MODE="agent")
        error = stopped.outcome.get("error", "")
        assert "changed while approval of codex.command_execution" in error, stopped.outcome
        assert len(harness.events(phase, "codex_interrupted")) == 1
    assert harness.events(kind="ran") == []


@pytest.mark.parametrize("event", ["pre_tool_use", "post_tool_use"])
def test_a_run_that_stops_inside_a_claude_turn_ends_the_turn_there(
    harness: Harness, event: str
) -> None:
    """Claude would read the error, go on with tools of its own, and answer without the call. The
    next start goes on from its last result, which would be one of those, and took such an answer
    as the turn's. Now each start stops: at the hook, or (the call finished before its last hook
    ran) because Claude makes a finished call again."""
    changed = f"'LOG' changed while {event} hooks of the claude turn ran"
    twice = "cannot tell which" if event == "post_tool_use" else changed
    for phase, reason in (("run", changed), ("resume", twice), ("again", twice)):
        stopped = harness.run("claude", f"claude_{event}", PHASE=phase)
        assert reason in stopped.outcome.get("error", ""), stopped.outcome
        assert not [e for e in harness.events(phase, "request") if e["reply"] == "final"]


def test_a_harness_can_be_the_runs_own_agent(harness: Harness) -> None:
    """``kedi PROGRAM --agent claude --durable``: no `> agent:` in the program."""
    env = {"MODE": "agent", "DEFAULT": "claude"}
    crashed = harness.run("claude", "claude_default", CRASH="fruit", **env)
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run("claude", "claude_default", PHASE="resume", **env)
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume", resumed.outcome
    assert [e["phase"] for e in harness.effects()] == ["run"]
    again = harness.run("claude", "claude_default", PHASE="again", **env)
    assert (again.outcome.get("result"), again.outcome["live"]) == ("21 / fig-Oslo-resume", 0)


@pytest.mark.parametrize("survivor", ["", "1"])
def test_a_claude_turn_cut_inside_a_call_keeps_its_finished_call_and_makes_the_cut_one_again(
    harness: Harness, survivor: str
) -> None:
    """Claude calls a Kedi procedure twice inside its turn; the run dies in the second call.
    Asked to continue, Claude makes that call again and leaves the first alone. The first call's
    append is made again from its record, not run, before the second call runs.

    ``survivor``: the Claude Code process outlived the run and went on by itself: it made the
    cut call again and was refused. Live, a continue that read the refusal never made the call,
    and the run ended without its write. The continue's session ends at the first call's
    result, so it holds neither."""
    crashed = harness.run("claude", "claude_notes", CRASH="note_b")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run("claude", "claude_notes", PHASE="resume", FAKE_CLAUDE_ORPHAN=survivor)
    assert resumed.outcome.get("result") == '["a","b"] / fig-Oslo-resume', resumed.outcome
    assert [e["phase"] for e in harness.effects() if e["tool"] == "a"] == ["run"]
    first, second = harness.events("resume", "claude")
    assert first["continued"] and first["resumed"] == harness.events("run", "claude")[0]["session"]
    assert first["held"] == 3  # the request, the first call and its result
    assert not second["continued"] and second["resumed"] == first["session"]


def test_a_claude_continue_that_is_cut_too_goes_on_from_what_the_first_attempt_kept(
    harness: Harness,
) -> None:
    """The run dies in the turn's second call, and again there while Claude continues. The
    third attempt forks the second's session up to the first call's result: the continue
    message of the second attempt is not what it keeps."""
    assert harness.run("claude", "claude_notes", CRASH="note_b").returncode == 17
    assert harness.run("claude", "claude_notes", PHASE="resume", CRASH="note_b").returncode == 17
    resumed = harness.run("claude", "claude_notes", PHASE="resume2")
    assert resumed.outcome.get("result") == '["a","b"] / fig-Oslo-resume2', resumed.outcome
    assert [e["phase"] for e in harness.effects() if e["tool"] == "a"] == ["run"]
    [cut] = harness.events("resume", "claude")
    third = harness.events("resume2", "claude")[0]
    assert third["continued"] and third["resumed"] == cut["session"] and third["held"] == 3


def test_a_run_started_over_in_a_new_journal_does_not_continue_the_first_runs_sessions(
    harness: Harness,
) -> None:
    """The journal is deleted, and the run is started again with the same id at the same path.
    Claude's sessions of the first run are still there. Named from the path and the id alone,
    the new run's turns found them, were asked to continue, and the run ended without its
    procedure's writes (``[]``) and with no error."""
    first = harness.run("claude", "claude_notes")
    assert first.outcome.get("result") == '["a","b"] / fig-Oslo-run', first.outcome
    for path in harness.state.glob("journal.sqlite*"):
        if path.is_file():
            path.unlink()
    second = harness.run("claude", "claude_notes", PHASE="second")
    assert second.outcome.get("result") == '["a","b"] / fig-Oslo-second', second.outcome
    assert not any(e["continued"] for e in harness.events("second", "claude"))
    assert [e["phase"] for e in harness.effects() if e["tool"] == "a"] == ["run", "second"]


@pytest.mark.parametrize("survivor", ["", "1"])
def test_an_artifact_a_kept_call_of_a_claude_turn_made_is_read_after_the_resume(
    harness: Harness, survivor: str
) -> None:
    """Claude's turn makes two long reports, each kept as an artifact, and the run dies in the
    second. The turn continues: its first call is kept, not made again, so nothing makes that
    call's artifact anew. The next turn reads it from the resumed run's store."""
    crashed = harness.run(
        "claude", "claude_artifact", CRASH="big_Izmir", FAKE_CLAUDE_ORPHAN=survivor
    )
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run("claude", "claude_artifact", PHASE="resume")
    assert resumed.outcome.get("result") == "sunny / read Ankara", resumed.outcome
    assert [(e["phase"], e["city"]) for e in harness.effects()] == [
        ("run", "Ankara"),
        ("run", "Izmir"),
        ("resume", "Izmir"),
    ]
    assert harness.events("resume", "claude")[0]["continued"]


def test_a_claude_turn_cut_inside_a_mutating_tool_meets_the_policy(harness: Harness) -> None:
    """The run dies inside a mutating tool Claude called. What the turn did is unknown: ``ask``
    stops. ``rerun`` asks Claude to continue, and the call it makes again runs again."""
    env = {"TOOL_RISK": "mutating"}
    crashed = harness.run("claude", "claude", CRASH="tool_after_effect", **env)
    assert crashed.returncode == 17, crashed.outcome
    asked = harness.run("claude", "claude", PHASE="ask", POLICY="ask", **env)
    assert "UnknownOutcome" in asked.outcome.get("error", ""), asked.outcome
    assert harness.events("ask", "claude") == []
    rerun = harness.run("claude", "claude", PHASE="rerun", POLICY="rerun", **env)
    assert rerun.outcome.get("result") == "21 / fig-Oslo-rerun", rerun.outcome
    assert rerun.outcome["rerun_interrupted"] == 2  # the turn, and the call inside it
    assert [e["phase"] for e in harness.effects() if e.get("tool") == "lookup"] == ["run", "rerun"]
