"""Whose an error is.

What a program runs can fail, and the program goes on: a model reads the error of its tool, Python
catches one. An error of this engine, in the middle of that, must not pass for the program's. The
run would go on without what the unit did, and end as if nothing was missing. So it stops the run.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from typing import Any

from kedi.errors import KediExecutionError

from .engine import ReplayedFailure
from .errors import DurableError


class Program:
    """What a hook is to run: the program's code, or Kedi's."""

    def __init__(self, code: Callable[..., Any]) -> None:
        self._code = code
        self._raised: list[BaseException] = []

    @contextmanager
    def runs(self) -> Iterator[None]:
        """An error that leaves here is the program's."""
        try:
            yield
        except Exception as error:
            self._raised.append(error)
            raise

    def __call__(self, *args: Any) -> Any:
        with self.runs():
            return self._code(*args)

    def raised(self, error: Exception) -> bool:
        return any(error is each for each in self._raised)


class AsyncProgram(Program):
    async def __call__(self, *args: Any) -> Any:
        with self.runs():
            return await self._code(*args)


def guarded(method: Callable[..., Any]) -> Callable[..., Any]:
    """A hook's method gets the run, and the code as a :class:`Program`. Without a run that code
    just runs."""

    @wraps(method)
    def hook(self: Any, what: Any, code: Any) -> Any:
        run = self._active()
        if run is None:
            return code()
        program = Program(code)
        try:
            return method(self, run, what, program)
        except Exception as error:
            _stop_at_its_own(run, program, error)
            raise

    return hook


def guarded_async(method: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(method)
    async def hook(self: Any, what: Any, code: Any) -> Any:
        run = self._active()
        if run is None:
            return await code()
        program = AsyncProgram(code)
        try:
            return await method(self, run, what, program)
        except Exception as error:
            _stop_at_its_own(run, program, error)
            raise

    return hook


def _stop_at_its_own(run: Any, program: Program, error: Exception) -> None:
    # (A replayed call is charged to the budgets of the run, which can end there.)
    if program.raised(error) or isinstance(error, (ReplayedFailure, KediExecutionError)):
        return
    if isinstance(error, DurableError):
        raise run.stop(error) from error.__cause__
    message = (
        f"kedi-durable itself failed here, and not the program: {error!r}. What had finished is "
        "recorded, so the run can be started again. Please report this at "
        "https://github.com/kedi-lang/kedi-durable/issues"
    )
    raise run.stop(DurableError(message)) from error
