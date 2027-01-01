"""The journal: one SQLite file that records every unit of every durable run.

All writes go through one writer thread. A caller hands it an operation and gets a
``concurrent.futures.Future`` that resolves once the operation is committed to disk. Async code
awaits it with ``asyncio.wrap_future``, so the event loop keeps running during the commit.
Synchronous code waits on ``.result()``. The future belongs to no event loop, so any of Kedi's
loops, or a thread with no loop, can wait on it.

Operations that arrive while a commit is in progress are committed together in the next
transaction. Many concurrent units then share one disk flush, and each caller still continues only
after its own operation is there.

A commit is in the hands of the operating system when it is done, so the death of the process takes
nothing. It is on the disk too, and a power cut takes nothing either, if one of its operations
asks for that (``flush``). Everything committed before is on the disk then as well.
"""

from __future__ import annotations

import hashlib
import os
import queue
import random
import re
import socket
import sqlite3
import threading
import time
import zlib
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import closing, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import locks

_PAUSES = random.Random()  # (the program draws from the module's own)
SCHEMA_VERSION = 21

_SCHEMA = """
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY,
    program TEXT NOT NULL,
    version INTEGER NOT NULL,
    identity TEXT NOT NULL,
    policy TEXT NOT NULL,
    status TEXT NOT NULL,
    result TEXT,
    error TEXT,
    owner_pid INTEGER,
    owner_host TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    artifact_lifetime TEXT
);
CREATE TABLE programs (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    version INTEGER NOT NULL,
    files BLOB NOT NULL,
    PRIMARY KEY (run_id, version)
);
CREATE TABLE made (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    module TEXT NOT NULL,
    version INTEGER NOT NULL,
    made BLOB NOT NULL,
    PRIMARY KEY (run_id, module)
);
CREATE TABLE units (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    key TEXT NOT NULL,
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    digest TEXT NOT NULL,
    payload BLOB,
    label TEXT NOT NULL,
    updated_at REAL NOT NULL,
    prelude BLOB,
    began INTEGER,
    version INTEGER NOT NULL,
    risk TEXT,
    chance BLOB,
    PRIMARY KEY (run_id, key)
);
CREATE TABLE inventories (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    seq INTEGER NOT NULL,
    session TEXT NOT NULL,
    state TEXT NOT NULL,
    PRIMARY KEY (run_id, seq, session)
);
"""
"""``programs`` holds the program as it was when a step was recorded: its files with their text. A
program that is edited while a run is open has another version after that.

Table ``made`` has what the prelude of each of its modules made at the first start, the version that
made it, and what tells the values that the records before were made with (:mod:`kedi_durable.first`).

``inventories`` holds what an artifact inventory became by a finished unit, written with that
unit's record (its ``seq``): its records, and the history events since its previous row."""


class JournalError(RuntimeError):
    """The journal cannot be used as asked."""


class JournalBusy(JournalError):
    """Other processes kept the journal to themselves for too long."""


class RunInUse(JournalError):
    """Another live process owns this run."""


@dataclass(frozen=True)
class RecordedUnit:
    kind: str  # "model", "tool", "python", "text", "approval", "hook", "turn" or "wait"
    status: str  # "started" (began, and has no outcome yet), "done", or "failed" (it raised)
    digest: str
    payload: str | bytes | None
    """A model response's JSON text, or pickled Python values. Of a turn that started: what its
    agent calls the work that goes on outside Kedi (an A2A task's id)."""
    label: str
    seq: int = 0  # the order of the records of a run: a unit is recorded after its inputs
    prelude: bytes | None = None  # what it did to the preludes' values (prelude.Preludes)
    began: int | None = None  # the ``seq`` of the record of its start, if it had one
    version: int = 1  # of the program that made it
    risk: str | None = None  # a tool's declared risk, when Kedi passes it
    chance: bytes | None = None  # what `random` draws after it (chance.Chance)


@dataclass(frozen=True)
class RunInfo:
    run_id: str
    program: str
    version: int  # of the program that it finished with, or started as
    identity: str  # JSON: the adapter, model, mode, arguments and package versions it started with
    policy: str
    status: str  # "running", "finished", "failed" or "interrupted"
    result: str | None
    error: str | None
    owner_pid: int | None
    owner_host: str | None
    created_at: float
    updated_at: float
    artifact_lifetime: str | None = None  # "keep", seconds, or None: the durable default


def owner_only(path: Path, mode: int) -> None:
    """Close ``path`` to other users: a run's files hold what its units recorded, in the clear. One
    that is another user's, or on a disk that keeps no modes, stays as it is."""
    with suppress(OSError):
        path.chmod(mode)


def _keep_out_of_git(journal: Path) -> None:
    """A commit of everything beside the program must not take the journal. Only Kedi's own folder
    is told so: a journal somewhere else stands where its user wants it."""
    if journal.parent.name != ".kedi":
        return
    ignored, line = journal.with_name(".gitignore"), f"/{journal.name}*"
    with suppress(OSError):
        rules = ignored.read_text(encoding="utf-8") if ignored.exists() else ""
        if line in rules.splitlines() or "*" in rules.splitlines():
            return
        with ignored.open("a", encoding="utf-8") as out:
            out.write(f"{chr(10) * (not rules.endswith(chr(10)) and bool(rules))}{line}\n")


def file_name(run_id: str) -> str:
    """A name for the run's own files. A run id is told by its hash as well as its text: a disk may
    take ``Job`` and ``job`` for one name, and an id need not be a file name at all."""
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", run_id).strip(".-")[:48]
    return f"{text or 'run'}-{hashlib.sha256(run_id.encode()).hexdigest()[:12]}"


_STOP = object()

BUSY = 10.0
"""For how many seconds a process waits for the others that use the journal."""


def _is_busy(error: sqlite3.Error) -> bool:
    code = getattr(error, "sqlite_errorcode", 0) & 0xFF  # the kind, without the details
    return code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


class Journal:
    """A durable-run journal in one SQLite file.

    ``fullfsync`` makes macOS flush the disk's own cache as well, for the commits that are flushed.
    It costs a few milliseconds per commit, which is small beside a model request.
    """

    def __init__(self, path: str | os.PathLike[str], *, fullfsync: bool = True) -> None:
        if locks.fcntl is None:
            raise JournalError(
                "durable runs need Linux or macOS: on Windows, nothing would keep two processes "
                "from going on with the same run"
            )
        self.path = Path(path).absolute()  # the program may change directory
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _keep_out_of_git(self.path)
        with suppress(FileExistsError):
            self.path.touch(mode=0o600, exist_ok=False)
        for suffix in ("", "-wal", "-shm"):  # SQLite gives the two it makes the journal's mode
            owner_only(self.path.with_name(self.path.name + suffix), 0o600)
        self._pid = os.getpid()
        self._held: dict[str, int] = {}  # the locks of the runs that go on in this process
        self._queue: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._closed = False
        ready: Future[None] = Future()
        self._thread = threading.Thread(
            target=self._writer, args=(fullfsync, ready), name="kedi-durable-writer", daemon=True
        )
        self._thread.start()
        ready.result()

    # The writer thread ---------------------------------------------------------------------

    def _connect(self, fullfsync: bool) -> sqlite3.Connection:
        """Two runs can make the journal at the same moment. SQLite then refuses one of them at
        once, however long it was told to wait, so that one tries again."""
        until = time.monotonic() + BUSY
        while True:
            db = sqlite3.connect(self.path, timeout=BUSY, isolation_level=None)
            try:
                return self._opened(db, fullfsync)
            except sqlite3.DatabaseError as error:
                db.close()
                if not _is_busy(error):
                    raise JournalError(f"{self.path} is not a journal: {error}") from error
                if time.monotonic() > until:
                    raise JournalBusy(
                        f"{self.path} is in use by other processes: {error}. Start the run again"
                    ) from error
                time.sleep(_PAUSES.uniform(0.005, 0.05))
            except BaseException:
                db.close()
                raise

    def _opened(self, db: sqlite3.Connection, fullfsync: bool) -> sqlite3.Connection:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.execute(f"PRAGMA fullfsync={'ON' if fullfsync else 'OFF'}")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("PRAGMA user_version").fetchone()[0] == 0:
                # executescript() would commit first, so the statements run one by one here.
                for statement in _SCHEMA.split(";"):
                    if statement.strip():
                        db.execute(statement.replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS"))
                db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            db.execute("COMMIT")
        elif version != SCHEMA_VERSION:
            newer = "a newer" if version > SCHEMA_VERSION else "an older"
            raise JournalError(
                f"{self.path} was written by {newer} kedi-durable (journal schema {version}; "
                f"this version reads {SCHEMA_VERSION}); use another journal file"
            )
        return db

    def _writer(self, fullfsync: bool, ready: Future[None]) -> None:
        try:
            db = self._connect(fullfsync)
        except BaseException as error:  # noqa: BLE001 - handed to the constructor
            ready.set_exception(error)
            return
        ready.set_result(None)
        stop = False
        while not stop:
            batch = [self._queue.get()]
            while True:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            if any(item is _STOP for item in batch):
                stop = True
                batch = [item for item in batch if item is not _STOP]
            if batch:
                self._commit(db, batch)
        db.close()

    def _commit(
        self, db: sqlite3.Connection, batch: list[tuple[Callable[..., Any], Future[Any], bool]]
    ) -> None:
        """Run a batch in one transaction. If the batch fails, run each operation on its own, so
        one bad operation fails only its own caller."""
        flush = any(flush for *_, flush in batch)
        live = [(op, fut) for op, fut, _ in batch if fut.set_running_or_notify_cancel()]
        if not live:
            return
        db.execute(f"PRAGMA synchronous={'FULL' if flush else 'NORMAL'}")
        try:
            db.execute("BEGIN IMMEDIATE")
            results = [op(db) for op, _ in live]
            db.execute("COMMIT")
        except BaseException:  # noqa: BLE001 - retried one by one below
            if db.in_transaction:
                db.execute("ROLLBACK")
            for op, fut in live:
                try:
                    db.execute("BEGIN IMMEDIATE")
                    result = op(db)
                    db.execute("COMMIT")
                except BaseException as error:  # noqa: BLE001 - handed to the caller
                    if db.in_transaction:
                        db.execute("ROLLBACK")
                    fut.set_exception(error)
                else:
                    fut.set_result(result)
            return
        for (_, fut), result in zip(live, results):
            fut.set_result(result)

    def submit(self, op: Callable[[sqlite3.Connection], Any], *, flush: bool = True) -> Future[Any]:
        """Queue ``op`` for the writer. The future resolves after the commit that includes it."""
        if os.getpid() != self._pid:
            raise JournalError(
                "this journal was opened before a fork; open it again in the child process"
            )
        if self._closed:
            raise JournalError("the journal is closed")
        future: Future[Any] = Future()
        self._queue.put((op, future, flush))
        return future

    def close(self) -> None:
        if self._closed or os.getpid() != self._pid:
            return
        self._closed = True
        self._queue.put(_STOP)
        self._thread.join()
        for run_id in [*self._held]:
            self.leave(run_id)

    def __enter__(self) -> Journal:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # Runs -----------------------------------------------------------------------------------

    def take(self, run_id: str) -> RunInfo | None:
        """Keep ``run_id`` for this process, until it is released or left. Returns the run as it
        stands in the journal (None: there is none). Raises :class:`RunInUse` when it goes on
        somewhere else."""
        for _ in range(10):
            if run_id not in self._held:
                lock = locks.take(self._lock_of(run_id))
                if lock is None:
                    time.sleep(0.02)  # one that asks for the run's state holds it for a moment
                    continue
                self._held[run_id] = lock
            return next((run for run in self.runs() if run.run_id == run_id), None)
        raise RunInUse(self._in_use(run_id))

    def leave(self, run_id: str) -> None:
        """Let others have the run, which stays as it is."""
        locks.give_back(self._lock_of(run_id), self._held.pop(run_id))

    def claim_run(
        self,
        run_id: str,
        *,
        program: str,
        files: str,
        identity: str,
        policy: str,
        artifact_lifetime: str | None = None,
    ) -> tuple[RunInfo | None, dict[str, RecordedUnit]]:
        """Note that ``run_id`` runs in this process, and load what it recorded. ``files``: those
        of the program that a new run starts as, each with its text (JSON).

        Returns the run as it was before this call (None for a new run) and its recorded units.
        Raises :class:`RunInUse` when the run goes on somewhere else.
        """
        self.take(run_id)
        pid, host, now = os.getpid(), socket.gethostname(), time.time()

        def op(db: sqlite3.Connection) -> tuple[RunInfo | None, dict[str, RecordedUnit]]:
            row = db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            before = RunInfo(*row) if row else None
            if before is None:
                db.execute(
                    "INSERT INTO runs VALUES (?, ?, 1, ?, ?, 'running', NULL, NULL, ?, ?, ?, ?, ?)",
                    (run_id, program, identity, policy, pid, host, now, now, artifact_lifetime),
                )
                _add_program(db, run_id, 1, files)
            else:
                db.execute(
                    "UPDATE runs SET status = 'running', owner_pid = ?, owner_host = ?, "
                    "updated_at = ? WHERE run_id = ?",
                    (pid, host, now, run_id),
                )
            return before, _units(db, run_id)

        return self.submit(op).result()

    def _lock_of(self, run_id: str) -> Path:
        folder = self.path.with_name(f"{self.path.name}-locks")
        folder.mkdir(mode=0o700, exist_ok=True)
        return folder / f"{file_name(run_id)}.lock"

    def _in_use(self, run_id: str) -> str:
        run = next((run for run in self.runs() if run.run_id == run_id), None)
        if run is None or run.owner_pid is None:
            return f"run {run_id!r} is running in another process"
        where = "" if run.owner_host == socket.gethostname() else f" on {run.owner_host}"
        return f"run {run_id!r} is running in process {run.owner_pid}{where}"

    def state(self, run: RunInfo) -> str:
        """``run.status``, or "stopped" for a run whose process died."""
        if run.status != "running" or run.run_id in self._held:
            return run.status
        lock = locks.take(self._lock_of(run.run_id))
        if lock is None:
            return "running"
        locks.give_back(self._lock_of(run.run_id), lock)
        return "stopped"

    def release_run(
        self,
        run_id: str,
        *,
        status: str,
        result: str | None = None,
        error: str | None = None,
        version: int = 1,
    ) -> None:
        """Record how the run ended and give up ownership. ``version``: of the program."""
        now = time.time()

        def op(db: sqlite3.Connection) -> None:
            db.execute(
                "UPDATE runs SET status = ?, result = ?, error = ?, owner_pid = NULL, "
                "owner_host = NULL, updated_at = ? WHERE run_id = ?",
                (status, result, error, now, run_id),
            )
            if status == "finished":
                db.execute("UPDATE runs SET version = ? WHERE run_id = ?", (version, run_id))

        self.submit(op).result()
        if run_id in self._held:
            self.leave(run_id)

    def forget(self, run_id: str) -> int:
        """Take a run that does not go on out of the journal. Returns how many steps it had. The
        file is written anew without them, if no other process is at work on it."""
        self.take(run_id)

        def op(db: sqlite3.Connection) -> int:
            steps = db.execute("DELETE FROM units WHERE run_id = ?", (run_id,)).rowcount
            db.execute("DELETE FROM inventories WHERE run_id = ?", (run_id,))
            db.execute("DELETE FROM made WHERE run_id = ?", (run_id,))
            db.execute("DELETE FROM programs WHERE run_id = ?", (run_id,))
            db.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            return steps

        try:
            steps = self.submit(op).result()
        finally:
            self.leave(run_id)
        with closing(sqlite3.connect(self.path)) as db, suppress(sqlite3.OperationalError):
            db.execute("VACUUM")
        return steps

    def programs(self, run_id: str) -> dict[int, str]:
        """The versions of the run's program: the files of each, with their text (JSON)."""

        def op(db: sqlite3.Connection) -> dict[int, str]:
            rows = db.execute(
                "SELECT version, files FROM programs WHERE run_id = ? ORDER BY version", (run_id,)
            )
            return {version: zlib.decompress(files).decode() for version, files in rows}

        return self.submit(op).result()

    def last_version(self, run_id: str) -> int | None:
        """Which version of the program made the run's last record (None: it has none)."""
        last = "SELECT version FROM units WHERE run_id = ? ORDER BY seq DESC LIMIT 1"
        row = self.submit(lambda db: db.execute(last, (run_id,)).fetchone()).result()
        return None if row is None else row[0]

    def add_program(self, run_id: str, version: int, files: str) -> Future[None]:
        """The run goes on with another version of its program. Those that made none of its records,
        and nothing that the preludes go on with, are of no use any more."""

        def op(db: sqlite3.Connection) -> None:
            db.execute(
                "DELETE FROM programs WHERE run_id = ? AND version NOT IN "
                "(SELECT version FROM units WHERE run_id = ? "
                "UNION SELECT version FROM made WHERE run_id = ?)",
                (run_id, run_id, run_id),
            )
            _add_program(db, run_id, version, files)

        return self.submit(op)

    def made(self, run_id: str) -> dict[str, bytes]:
        """What the preludes made first, by module."""
        made = "SELECT module, made FROM made WHERE run_id = ?"
        return self.submit(lambda db: dict(db.execute(made, (run_id,)).fetchall())).result()

    def put_made(self, run_id: str, version: int, made: Mapping[str, bytes]) -> Future[None]:
        rows = [(run_id, module, version, each) for module, each in made.items()]

        def op(db: sqlite3.Connection) -> None:
            db.executemany("INSERT OR REPLACE INTO made VALUES (?, ?, ?, ?)", rows)

        return self.submit(op)

    def update_policy(self, run_id: str, *, policy: str) -> Future[None]:
        def op(db: sqlite3.Connection) -> None:
            db.execute(
                "UPDATE runs SET policy = ?, updated_at = ? WHERE run_id = ?",
                (policy, time.time(), run_id),
            )

        return self.submit(op)

    def update_artifact_lifetime(self, run_id: str, *, lifetime: str | None) -> Future[None]:
        def op(db: sqlite3.Connection) -> None:
            db.execute(
                "UPDATE runs SET artifact_lifetime = ?, updated_at = ? WHERE run_id = ?",
                (lifetime, time.time(), run_id),
            )

        return self.submit(op)

    def runs(self) -> list[RunInfo]:
        def op(db: sqlite3.Connection) -> list[RunInfo]:
            return [RunInfo(*row) for row in db.execute("SELECT * FROM runs ORDER BY created_at")]

        return self.submit(op).result()

    def units(self, run_id: str) -> dict[str, RecordedUnit]:
        """A run's recorded units, in the order they were recorded."""
        return self.submit(lambda db: _units(db, run_id)).result()

    # Units ----------------------------------------------------------------------------------

    def put_unit(
        self,
        run_id: str,
        key: str,
        unit: RecordedUnit,
        inventories: Sequence[tuple[str, str]] = (),
        forget: Sequence[str] = (),
        *,
        flush: bool = True,
    ) -> Future[None]:
        """Record ``unit``, and in the same transaction the artifact inventories it leaves
        (``(session, state)``) and without the units it makes void (``forget``, by key): on disk
        all of it is there, or nothing."""
        now = time.time()

        def op(db: sqlite3.Connection) -> None:
            _delete(db, run_id, forget)
            db.execute(
                f"INSERT OR REPLACE INTO units VALUES ({', '.join('?' * 14)})",
                (
                    run_id,
                    key,
                    unit.seq,
                    unit.kind,
                    unit.status,
                    unit.digest,
                    unit.payload,
                    unit.label,
                    now,
                    unit.prelude,
                    unit.began,
                    unit.version,
                    unit.risk,
                    unit.chance,
                ),
            )
            db.executemany(
                "INSERT OR REPLACE INTO inventories VALUES (?, ?, ?, ?)",
                [(run_id, unit.seq, session, state) for session, state in inventories],
            )

        return self.submit(op, flush=flush)

    def inventories(self, run_id: str) -> list[tuple[str, str]]:
        """A run's artifact inventory rows, ``(session, state)``, in the order they were made."""

        def op(db: sqlite3.Connection) -> list[tuple[str, str]]:
            return list(
                db.execute(
                    "SELECT session, state FROM inventories WHERE run_id = ? ORDER BY seq, session",
                    (run_id,),
                )
            )

        return self.submit(op).result()

    def go_back(self, run_id: str, record: int, also: Sequence[str] = ()) -> Future[None]:
        """Drop what the run finished from ``record`` on, and the units ``also``. What was cut stays:
        nobody knows what it did, and the policy for such units decides about it."""

        def op(db: sqlite3.Connection) -> None:
            since = "WHERE run_id = ? AND seq >= ?"
            db.execute(f"DELETE FROM units {since} AND status != 'started'", (run_id, record))
            db.execute(f"DELETE FROM inventories {since}", (run_id, record))
            _delete(db, run_id, also)

        return self.submit(op)

    def delete_units(self, run_id: str, keys: Sequence[str]) -> Future[None]:
        return self.submit(lambda db: _delete(db, run_id, keys))


def _add_program(db: sqlite3.Connection, run_id: str, version: int, files: str) -> None:
    db.execute(
        "INSERT INTO programs VALUES (?, ?, ?)", (run_id, version, zlib.compress(files.encode()))
    )


def _delete(db: sqlite3.Connection, run_id: str, keys: Sequence[str]) -> None:
    db.executemany(
        "DELETE FROM units WHERE run_id = ? AND key = ?", [(run_id, key) for key in keys]
    )


def _units(db: sqlite3.Connection, run_id: str) -> dict[str, RecordedUnit]:
    return {
        key: RecordedUnit(*unit)
        for key, *unit in db.execute(
            "SELECT key, kind, status, digest, payload, label, seq, prelude, began, version, risk, "
            "chance FROM units WHERE run_id = ? ORDER BY seq",
            (run_id,),
        )
    }
