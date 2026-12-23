"""Why a durable run stops."""

from __future__ import annotations


class DurableError(RuntimeError):
    """A durable run cannot continue."""


class Divergence(DurableError):
    """The program asked for a different unit than the one recorded at this point."""


class UnknownOutcome(DurableError):
    """A unit started in an earlier attempt and never finished, and the policy is ``ask``."""


class ConcurrentRepeat(DurableError):
    """Two units from the same Kedi site ran at once, so their keys would depend on timing."""


class DuplicateUnit(DurableError):
    """Two units in one attempt got the same key (for example, two tool calls with one id)."""


class Unrecordable(DurableError):
    """A value cannot be recorded, so the unit that produced it cannot be replayed."""
