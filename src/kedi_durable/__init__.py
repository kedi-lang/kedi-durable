"""Durable execution for Kedi programs.

A durable run records each model request and tool call as it finishes. If the process dies, the
same run ID resumes: recorded units are replayed without being sent again, and the program goes on
live from where it stopped.
"""

from .engine import (
    ConcurrentRepeat,
    Divergence,
    DuplicateUnit,
    DurableError,
    DurableRun,
    UnknownOutcome,
)
from .runner import DEFAULT_JOURNAL, Outcome, ProgramChanged, run
from .store import Journal, JournalError, RunInfo, RunInUse

__all__ = [
    "DEFAULT_JOURNAL",
    "ConcurrentRepeat",
    "Divergence",
    "DuplicateUnit",
    "DurableError",
    "DurableRun",
    "Journal",
    "JournalError",
    "Outcome",
    "ProgramChanged",
    "RunInUse",
    "RunInfo",
    "UnknownOutcome",
    "run",
]
