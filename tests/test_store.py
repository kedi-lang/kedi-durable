from __future__ import annotations

import asyncio
import fcntl
import multiprocessing
import os
import signal
import sqlite3
import stat
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kedi_durable import locks, store
from kedi_durable.store import SCHEMA_VERSION, Journal, JournalError, RecordedUnit, RunInUse

SRC = Path(__file__).resolve().parents[1] / "src"


def unit(payload: str = "p", status: str = "done") -> RecordedUnit:
    return RecordedUnit("model", status, "d", payload, "a model request")


def test_a_new_journal_has_the_schema_and_its_version(tmp_path: Path) -> None:
    with Journal(tmp_path / "j.sqlite", fullfsync=False):
        pass
    db = sqlite3.connect(tmp_path / "j.sqlite")
    assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"runs", "units"} <= tables


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_a_journal_is_for_its_owner_alone(tmp_path: Path) -> None:
    """A new one, and one an earlier version left open to others, with what SQLite keeps beside
    it."""
    path = tmp_path / "journal.sqlite"
    names = ["journal.sqlite", "journal.sqlite-shm", "journal.sqlite-wal"]
    with Journal(path) as journal:
        assert sorted(p.name for p in tmp_path.iterdir()) == names
        assert {_mode(p) for p in tmp_path.iterdir()} == {0o600}
        for file in tmp_path.iterdir():
            file.chmod(0o644)
        with Journal(path) as again:
            assert {_mode(p) for p in tmp_path.iterdir()} == {0o600}
            assert again.runs() == journal.runs() == []


def test_a_journal_from_a_newer_version_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "j.sqlite"
    db = sqlite3.connect(path)
    db.execute(f"PRAGMA user_version={SCHEMA_VERSION + 1}")
    db.close()
    with pytest.raises(JournalError, match="newer kedi-durable"):
        Journal(path)


def test_concurrent_writers_all_land(tmp_path: Path) -> None:
    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")

        def write(t: int) -> None:
            futures = [journal.put_unit("r", f"k{t}-{i}", unit(f"{t}-{i}")) for i in range(40)]
            for future in futures:
                future.result()

        threads = [threading.Thread(target=write, args=(t,)) for t in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        units = journal.units("r")
    assert len(units) == 12 * 40
    assert units["k3-7"].payload == "3-7"


def test_a_committed_unit_survives_the_process_dying_right_after(tmp_path: Path) -> None:
    path = tmp_path / "j.sqlite"
    script = textwrap.dedent(
        f"""
        import os
        from kedi_durable.store import Journal, RecordedUnit
        journal = Journal({str(path)!r})
        journal.claim_run("r", program="p", files="{{}}", identity="{{}}", policy="rerun")
        journal.put_unit("r", "k", RecordedUnit("tool", "started", "d", None, "tool t()")).result()
        os._exit(9)
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], env={**os.environ, "PYTHONPATH": str(SRC)}
    )
    assert proc.returncode == 9
    with Journal(path, fullfsync=False) as journal:
        assert journal.units("r")["k"].status == "started"


def test_a_second_live_process_on_the_same_run_fails_fast(tmp_path: Path) -> None:
    path = tmp_path / "j.sqlite"
    script = textwrap.dedent(
        f"""
        import sys, time
        from kedi_durable.store import Journal
        journal = Journal({str(path)!r})
        journal.claim_run("r", program="p", files="{{}}", identity="{{}}", policy="rerun")
        print("claimed", flush=True)
        time.sleep(30)
        """
    )
    owner = subprocess.Popen(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": str(SRC)},
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert owner.stdout is not None and owner.stdout.readline().strip() == "claimed"
        with Journal(path, fullfsync=False) as journal:
            started = time.monotonic()
            with pytest.raises(RunInUse, match=f"process {owner.pid}"):
                journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
            assert time.monotonic() - started < 5
    finally:
        owner.kill()
        owner.wait()
    # Once the owner is dead, the run can be claimed again.
    with Journal(path, fullfsync=False) as journal:
        before, _ = journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        assert before is not None and before.owner_pid == owner.pid


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def _claim(journal: Journal) -> None:
    journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")


@pytest.mark.parametrize(
    "owner", [(os.getppid(), None), (os.getpid(), "the-name-it-had"), (2, "the-name-it-had")]
)
def test_a_run_whose_process_died_goes_on_whatever_has_its_number_or_its_name_now(
    tmp_path: Path, owner: tuple[int, str | None]
) -> None:
    """The number of a process that died can be another one's, and a container that was made again
    has another name: what tells that a run goes on is the lock that its process holds."""
    path = tmp_path / "j.sqlite"
    pid, host = owner
    with Journal(path, fullfsync=False) as journal:
        _claim(journal)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE runs SET owner_pid = ?, owner_host = coalesce(?, owner_host)", owner)
    db.close()
    with Journal(path, fullfsync=False) as journal:
        (run,) = journal.runs()
        assert (run.owner_pid, run.status, journal.state(run)) == (pid, "running", "stopped")
        _claim(journal)
        assert journal.state(run) == "running"


def test_a_run_goes_on_in_one_journal_at_a_time(tmp_path: Path) -> None:
    path = tmp_path / "j.sqlite"
    with Journal(path, fullfsync=False) as first, Journal(path, fullfsync=False) as second:
        _claim(first)
        (run,) = second.runs()
        assert second.state(run) == "running"
        with pytest.raises(RunInUse, match=f"is running in process {os.getpid()}$"):
            _claim(second)
        second.claim_run("R", program="p", files="{}", identity="{}", policy="rerun")
        first.release_run("r", status="failed", error="no answer")
        _claim(second)
    assert [*(tmp_path / "j.sqlite-locks").iterdir()] == []


def test_a_forked_process_does_not_keep_the_run_of_one_that_died(tmp_path: Path) -> None:
    """A worker of ``multiprocessing`` can live on after a crash of the process that made it."""
    path = tmp_path / "j.sqlite"
    script = textwrap.dedent(
        f"""
        import os, time
        from kedi_durable.store import Journal
        journal = Journal({str(path)!r})
        journal.claim_run("r", program="p", files="{{}}", identity="{{}}", policy="rerun")
        if worker := os.fork():
            print(worker, flush=True)
            os._exit(17)
        os.close(1)
        time.sleep(30)
        """
    )
    environment = {**os.environ, "PYTHONPATH": str(SRC)}
    died = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script], env=environment, stdout=subprocess.PIPE
    )
    worker = int(died.stdout)
    try:
        assert died.returncode == 17
        os.kill(worker, 0)  # it lives
        with Journal(path, fullfsync=False) as journal:
            assert [journal.state(run) for run in journal.runs()] == ["stopped"]
            _claim(journal)
    finally:
        os.kill(worker, signal.SIGKILL)


def test_a_lock_whose_file_was_just_removed_is_no_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one before gives the run back between the opening of the file and its lock."""
    path = tmp_path / "r.lock"
    first = locks.take(path)
    assert first is not None and locks.take(path) is None
    flock, waiting = fcntl.flock, [first]

    def slowly(lock: int, how: int) -> None:
        if waiting:
            locks.give_back(path, waiting.pop())
        flock(lock, how)

    monkeypatch.setattr(fcntl, "flock", slowly)
    second = locks.take(path)
    assert second is not None and path.exists() and locks.take(path) is None
    locks.give_back(path, second)
    assert not path.exists()


def test_a_journal_is_not_usable_after_a_fork(tmp_path: Path) -> None:
    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        pid = os.fork()
        if pid == 0:  # child
            try:
                journal.put_unit("r", "k", unit())
            except JournalError:
                os._exit(0)
            os._exit(1)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0


def test_awaiting_commits_does_not_block_the_event_loop(tmp_path: Path) -> None:
    """Many concurrent commits awaited on one loop: a ticker on the same loop keeps running."""

    async def scenario(journal: Journal) -> float:
        worst = 0.0
        done = False

        async def ticker() -> None:
            nonlocal worst
            while not done:
                start = time.perf_counter()
                await asyncio.sleep(0.001)
                worst = max(worst, time.perf_counter() - start - 0.001)

        tick = asyncio.create_task(ticker())
        await asyncio.gather(
            *(asyncio.wrap_future(journal.put_unit("r", f"k{i}", unit())) for i in range(200))
        )
        done = True
        await tick
        return worst

    with Journal(tmp_path / "j.sqlite", fullfsync=True) as journal:
        journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        worst = asyncio.run(scenario(journal))
        assert len(journal.units("r")) == 200
    assert worst < 0.1, f"the loop stalled for {worst * 1000:.0f} ms"


def test_a_failing_operation_fails_only_its_own_caller(tmp_path: Path) -> None:
    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        gate = threading.Event()
        blocker = journal.submit(lambda db: gate.wait(5))
        good = journal.put_unit("r", "k", unit())

        def boom(db: sqlite3.Connection) -> None:
            raise ValueError("boom")

        bad = journal.submit(boom)
        gate.set()
        blocker.result()
        good.result()
        with pytest.raises(ValueError, match="boom"):
            bad.result()
        assert "k" in journal.units("r")


def test_an_inventory_row_is_written_with_its_unit_record(tmp_path: Path) -> None:
    """A unit's record and the artifact inventories it leaves commit in one transaction, and a
    run's rows come back in the order of the units that wrote them."""
    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        journal.put_unit(
            "r", "tool:x#1", RecordedUnit("tool", "done", "d", b"", "x", 2), [("session_1", "b")]
        ).result()
        journal.put_unit(
            "r",
            "tool:x#0",
            RecordedUnit("tool", "done", "d", b"", "x", 1),
            [("session_1", "a"), ("session_2", "c")],
        ).result()
        assert journal.inventories("r") == [
            ("session_1", "a"),
            ("session_2", "c"),
            ("session_1", "b"),
        ]
        assert journal.inventories("other") == []


def test_the_record_of_a_units_end_tells_where_it_began(tmp_path: Path) -> None:
    ended = RecordedUnit("python", "done", "d", b"", "x", 3, began=1)
    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        journal.put_unit("r", "python:a", ended).result()
        assert journal.units("r") == {"python:a": ended}


def test_a_runs_artifact_lifetime_is_recorded_and_replaced(tmp_path: Path) -> None:
    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        journal.claim_run(
            "r",
            program="p",
            files="{}",
            identity="{}",
            policy="rerun",
            artifact_lifetime="keep",
        )
        before, _ = journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        assert before is not None and before.artifact_lifetime == "keep"
        journal.update_artifact_lifetime("r", lifetime="3600.0").result()
        assert journal.runs()[0].artifact_lifetime == "3600.0"


def _opens(path: Path, together: Any, said: Any) -> None:
    for number in range(20):
        together.wait()
        try:
            with Journal(path / f"{number}.sqlite", fullfsync=False) as journal:
                journal.claim_run(
                    str(os.getpid()), program="p", files="{}", identity="{}", policy="rerun"
                )
            said.put("opened")
        except JournalError as error:
            said.put(str(error))


def test_two_runs_can_make_the_journal_at_the_same_moment(tmp_path: Path) -> None:
    spawn = multiprocessing.get_context("spawn")
    together, said = spawn.Barrier(2), spawn.Queue()
    both = [spawn.Process(target=_opens, args=(tmp_path, together, said)) for _ in range(2)]
    for process in both:
        process.start()
    found = [said.get(timeout=60) for _ in range(40)]
    for process in both:
        process.join()
    assert found == ["opened"] * 40


def test_a_journal_that_others_keep_is_busy_and_not_broken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store, "BUSY", 0.05)
    path = tmp_path / "j.sqlite"
    other = sqlite3.connect(path, isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    with pytest.raises(store.JournalBusy, match="in use by other processes"):
        Journal(path)
    other.execute("ROLLBACK")
    other.close()
    with Journal(path, fullfsync=False) as journal:
        assert journal.runs() == []
