"""Why a durable run stops."""

from __future__ import annotations


class DurableError(RuntimeError):
    """A durable run cannot continue."""


class Divergence(DurableError):
    """The program asked for a different unit than the one recorded at this point. ``misfit``: the
    first record that does not fit what ran again, and why. The run can drop that one and all after
    it, and start over, if what they told may happen twice."""

    def __init__(self, message: str, misfit: tuple[int, str] | None = None) -> None:
        super().__init__(message)
        self.misfit = misfit


class UnknownOutcome(DurableError):
    """A unit started in an earlier attempt and never finished, and the policy is ``ask``."""


class ConcurrentRepeat(DurableError):
    """Two units from the same Kedi site ran at once, so their keys would depend on timing."""


class DuplicateUnit(DurableError):
    """Two units in one attempt got the same key (for example, two tool calls with one id)."""


class RequestFailed(DurableError):
    """A request failed that a unit's code had made and left behind. The unit is not over without
    it, so the run ends here: with ``error``, the request's own, as a plain run does."""

    def __init__(self, message: str, error: Exception | None = None) -> None:
        super().__init__(message)
        self.error = self.__cause__ = error


class Unrecordable(DurableError):
    """A value cannot be recorded, so the unit that produced it cannot be replayed."""
