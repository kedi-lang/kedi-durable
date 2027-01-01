"""Durable execution for Kedi programs.

A durable run records each model request, tool call and Python execution as it finishes. If the
process dies, the same run ID resumes: recorded units are replayed without running again, and the
program goes on live from where it stopped.
"""

from ._version import __version__
from .engine import DurableRun
from .errors import (
    ConcurrentRepeat,
    Divergence,
    DuplicateUnit,
    DurableError,
    UnknownOutcome,
    Unrecordable,
)
from .runner import DEFAULT_JOURNAL, Outcome, ProgramChanged, RunChanged, run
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
    "RunChanged",
    "RunInUse",
    "RunInfo",
    "UnknownOutcome",
    "Unrecordable",
    "__version__",
    "run",
]
