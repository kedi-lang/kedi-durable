"""A task an A2A agent works on goes on when the run that asked for it dies, or loses sight of it. A
real agent, a process of its own: the resumed run follows its task instead of starting another."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from threading import Thread

import pytest
from conftest import Attempt, Harness


class Agent:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            self.port = free.getsockname()[1]
        self.start()

    def start(self) -> None:
        script = Path(__file__).with_name("a2a_agent.py")
        self.process = subprocess.Popen(
            [sys.executable, str(script), str(self.port), str(self.folder)]
        )
        self.wait(lambda: socket.create_connection(("127.0.0.1", self.port), 0.2).close() is None)

    def stop(self) -> None:
        self.process.kill()
        self.process.wait()

    def log(self) -> list[str]:
        file = self.folder / "agent.log"
        return file.read_text().splitlines() if file.exists() else []

    def go(self, how: str = "answer") -> None:
        (self.folder / "go").write_text(how)

    @staticmethod
    def wait(ready: Callable[[], bool]) -> None:
        until = time.monotonic() + 30
        while time.monotonic() < until:
            try:
                if ready():
                    return
            except OSError:
                pass
            time.sleep(0.05)
        raise AssertionError("the agent did not get there")


@pytest.fixture
def agent(tmp_path: Path) -> Iterator[Agent]:
    folder = tmp_path / "agent"
    folder.mkdir()
    agent = Agent(folder)
    yield agent
    agent.stop()


def ask(harness: Harness, agent: Agent, phase: str, **env: str) -> Attempt:
    source = (
        f"> agent: a2a:\n    endpoint: http://127.0.0.1:{agent.port}\n"
        f"    task_timeout: {env.pop('TIMEOUT', '60')}\n    poll_interval: 0.05\n"
        "[a] << Count the apples\n= <a>\n"
    )
    return harness.run("pydantic", "a2a_task", PROGRAM=source, PHASE=phase, **env)


ANSWER = "Count the apples: 7"


def test_a_task_that_ended_while_the_run_was_down_gives_its_answer(
    harness: Harness, agent: Agent
) -> None:
    """``ask`` has nothing to ask: the message is not sent again."""
    assert ask(harness, agent, "run", CRASH="turn_work").returncode == 17
    agent.go()
    agent.wait(lambda: agent.log() == ["started", "ended"])
    resumed = ask(harness, agent, "resume", POLICY="ask")
    assert resumed.outcome.get("result") == ANSWER, resumed.outcome
    assert "following that" in resumed.stderr
    assert (resumed.outcome["live"], resumed.outcome["rerun_interrupted"]) == (1, 0)
    assert agent.log() == ["started", "ended", "followed"]
    again = ask(harness, agent, "again")
    assert again.outcome.get("result") == ANSWER and again.outcome["live"] == 0, again.outcome


def test_a_task_that_is_still_worked_on_is_followed_after_every_crash(
    harness: Harness, agent: Agent
) -> None:
    for phase in ("run", "resume", "resume"):  # a resume dies too, before the task ends
        point = "turn_work" if phase == "run" else "turn_follows"
        assert ask(harness, agent, phase, CRASH=point).returncode == 17, phase
    last: list[Attempt] = []
    thread = Thread(target=lambda: last.append(ask(harness, agent, "resume")))
    thread.start()
    agent.wait(lambda: agent.log()[-1] == "followed")
    agent.go()
    thread.join()
    assert last[0].outcome.get("result") == ANSWER, last[0].outcome
    assert agent.log() == ["started", "followed", "ended"]


def test_a_task_that_took_too_long_is_followed_by_the_next_attempt(
    harness: Harness, agent: Agent
) -> None:
    """The request failed, and its task goes on."""
    failed = ask(harness, agent, "run", TIMEOUT="3")
    assert "A2ATaskTimeoutError" in failed.outcome.get("error", ""), failed.outcome
    agent.go()
    resumed = ask(harness, agent, "resume", TIMEOUT="3")
    assert resumed.outcome.get("result") == ANSWER, resumed.outcome
    assert agent.log().count("started") == 1


def test_a_message_that_failed_before_its_task_had_a_name_meets_the_policy(
    harness: Harness, agent: Agent
) -> None:
    """The agent has the message, and works on it. The run knows of nothing to follow."""
    mute = agent.folder / "mute"
    mute.touch()
    failed = ask(harness, agent, "run", TIMEOUT="3")
    assert "A2ATaskTimeoutError" in failed.outcome.get("error", ""), failed.outcome
    for _ in range(2):
        asked = ask(harness, agent, "ask", POLICY="ask", TIMEOUT="3")
        assert "UnknownOutcome a2a turn started in an" in asked.outcome.get("error", "")
    assert agent.log() == ["started"]
    mute.unlink()
    agent.go()
    resumed = ask(harness, agent, "resume", POLICY="rerun", TIMEOUT="3")
    assert resumed.outcome.get("result") == ANSWER, resumed.outcome
    assert resumed.outcome["rerun_interrupted"] == 1
    assert agent.log().count("started") == 2


def test_a_task_that_failed_is_asked_for_again(harness: Harness, agent: Agent) -> None:
    agent.go("fail")
    failed = ask(harness, agent, "run")
    assert "A2ARemoteTaskError no apples" in failed.outcome.get("error", ""), failed.outcome
    agent.go()
    resumed = ask(harness, agent, "resume", POLICY="ask")
    assert resumed.outcome.get("result") == ANSWER, resumed.outcome
    assert agent.log() == ["started", "ended"] * 2


def test_a_task_its_agent_forgot_meets_the_policy(harness: Harness, agent: Agent) -> None:
    """The agent started again too, and kept nothing: what became of the task is unknown."""
    assert ask(harness, agent, "run", CRASH="turn_work").returncode == 17
    agent.stop()
    agent.start()
    agent.go()
    for _ in range(2):
        asked = ask(harness, agent, "ask", POLICY="ask")
        assert "UnknownOutcome a2a turn started in an" in asked.outcome.get("error", "")
    assert agent.log().count("started") == 1
    resumed = ask(harness, agent, "resume", POLICY="rerun")
    assert resumed.outcome.get("result") == ANSWER, resumed.outcome
    assert resumed.outcome["rerun_interrupted"] == 1
    assert agent.log().count("started") == 2
