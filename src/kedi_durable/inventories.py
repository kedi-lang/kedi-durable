"""A durable run's artifact inventories.

Kedi keeps a tool result over the artifacts threshold out of the conversation, as an artifact the
model reads with ``read_artifact``. In a durable run every inventory Kedi opens without a session
of its own (the runtime's, a conversation's, an evaluation row's) is placed here, whatever its
policy's store:

- its files go under the run's directory, and its session is named by the order the run opened
  it (``session_1``, ``session_2``, ...);
- when a unit finishes, each inventory that changed since its last row is written with the unit's
  record, in the same commit: its records (id, status, digest, policy) and the history events
  since its last row;
- a resume opens each inventory from what the run recorded last: the same ids, creation times,
  provenance and history as the attempt that made them. Files no record names (an artifact of a
  unit that never finished) are deleted, so the unit that runs again makes it under the same id.

An inventory's state is the run's last, not the state at the point a replay has reached: nothing
that replays reads an artifact (a replayed unit returns its record), and what runs live after the
replay meets the inventory as the run left it.

How long an artifact lives is the run's setting (``keep_artifacts``, ``artifact_expiry``), and
by default only a ``ttl`` or ``idle_ttl`` the program set: Kedi's own one-hour default does not
apply, since the files stay on disk anyway and a resume after an outage would find the
artifacts gone. A lifetime is counted on the clock from when the artifact was made, the time
the run was down included.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .store import owner_only


@dataclass
class _Inventory:
    manager: Any
    session: str
    recorded: int  # the history events its rows hold: its last row's next sequence, minus one


class Inventories:
    """The artifact inventories of one durable run (``DurableRun.artifacts``)."""

    def __init__(
        self, root: Path, rows: list[tuple[str, str]], lifetime: str | float = "default"
    ) -> None:
        self.root = root
        self.lifetime = lifetime  # "default", "keep", or seconds after an artifact is made
        self._last = _fold(rows)
        self._opened: list[_Inventory] = []
        self._lock = threading.Lock()

    def place(self, manager: Any) -> Any:
        """Where ``manager``, an inventory Kedi opens, is kept (``_durability._ArtifactPlace``)."""
        from kedi import _durability

        with self._lock:
            session = f"session_{len(self._opened) + 1}"
            checkpoint = self._last.get(session)
            history = checkpoint["history"] if checkpoint else None
            recorded = history["first_sequence"] + len(history["events"]) - 1 if history else 0
            self._opened.append(_Inventory(manager, session, recorded))
        self.root.parent.mkdir(parents=True, exist_ok=True)
        owner_only(self.root.parent, 0o700)
        return _durability._ArtifactPlace(self.root, session, checkpoint, self.lifetime)

    def session_of(self, manager: Any) -> str | None:
        with self._lock:
            return next((i.session for i in self._opened if i.manager is manager), None)

    def manager(self, session: str) -> Any:
        with self._lock:
            return next((i.manager for i in self._opened if i.session == session), None)

    def changes(self) -> list[tuple[str, str]]:
        """A row ``(session, state)`` for each open inventory that changed since its last one.
        Every change to an inventory adds a history event (an artifact made, read, released or
        expired, a tool result admitted), so a changed inventory has events its rows lack."""
        with self._lock:
            opened = list(self._opened)
        rows = []
        for inventory in opened:
            history = inventory.manager.history
            if history.retained_events + history.dropped_events == inventory.recorded:
                continue
            try:
                state = inventory.manager.export_checkpoint(history_since=inventory.recorded + 1)
            except RuntimeError:
                continue  # closed: an evaluation row's, after the row
            events = state["history"]["events"]
            inventory.recorded = state["history"]["first_sequence"] + len(events) - 1
            rows.append((inventory.session, json.dumps(state, sort_keys=True)))
        return rows


def _fold(rows: list[tuple[str, str]]) -> dict[str, dict[str, Any]]:
    """Each session's state as of its last row: that row's records, and the history events of
    all its rows, as many as the history keeps."""
    folded: dict[str, dict[str, Any]] = {}
    for session, text in rows:
        state = json.loads(text)
        history = state["history"]
        before = folded.get(session)
        events = history["events"]
        if before is not None:
            first = history["first_sequence"]
            events = [e for e in before["history"]["events"] if e["sequence"] < first] + events
        # Only the unbroken run of events up to the newest: the history dropped any before a gap.
        kept: list[dict[str, Any]] = []
        for event in reversed(events):
            if kept and event["sequence"] != kept[-1]["sequence"] - 1:
                break
            kept.append(event)
        kept.reverse()
        if history["max_events"] is not None:
            kept = kept[-history["max_events"] :]
        next_sequence = history["first_sequence"] + len(history["events"])
        state["history"] = {
            "events": kept,
            "max_events": history["max_events"],
            "first_sequence": kept[0]["sequence"] if kept else next_sequence,
        }
        folded[session] = state
    return folded


def run_directory(journal: Path, run_id: str) -> Path:
    """Where a run keeps its artifacts: beside the journal, in a directory of the run's own. A
    run id is told by its hash as well as its text: a disk may take ``Job`` and ``job`` for one
    name, and an id need not be a file name at all. So is a journal, by its whole file name."""
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", run_id).strip(".-")[:48]
    name = f"{text or 'run'}-{hashlib.sha256(run_id.encode()).hexdigest()[:12]}"
    return journal.parent / f"{journal.name}-artifacts" / name
