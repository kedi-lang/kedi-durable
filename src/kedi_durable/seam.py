"""Where this package meets Kedi.

Kedi calls :class:`~kedi_durable.hooks.DurableHook` through its private durability seam
(``kedi._durability``, a Kedi branch for #119; not public API). Kedi hands the hook every model
request and tool call, in direct and agent mode, on Pydantic AI and LangChain, every turn of a
harness, every hook event and approval that has a handler, and every Python execution in the program
body, with the trace frames of the Kedi statement that made it (a loop iteration has a frame of its
own) and a tool's declared risk.

Kedi internals still used here, for the contract options:

1. ``kedi.app.run_program_cli``: how a program file runs with Kedi's CLI behaviour (optimized
   prompts, lazy adapters, telemetry, profiles).
2. A package adapter with a Python class (``PackageAdapter`` without a command) does not pass
   the seam, so its constructor is wrapped to refuse under an active durable run instead of
   running undurably. A JSON-RPC bridge, Codex, Claude, an ACP agent and an A2A agent pass it:
   each of their turns is a unit.
"""

from __future__ import annotations

import threading
from typing import Any

from .engine import DurableRun
from .errors import DurableError

_lock = threading.Lock()
_installed = False

INTERFACE = 1
"""The version of Kedi's hook that this package was written for (``kedi._durability.INTERFACE``)."""
_active: DurableRun | None = None


def active_run() -> DurableRun | None:
    return _active


def activate(run: DurableRun) -> None:
    global _active
    with _lock:
        if _active is not None:
            raise DurableError(
                f"durable run {_active.run_id!r} is already active in this process; "
                "one durable run at a time"
            )
        _active = run


def deactivate(run: DurableRun) -> None:
    global _active
    with _lock:
        if _active is run:
            _active = None


def install() -> None:
    """Check that this Kedi is the one this package was written for, and install the adapter
    refusals. Idempotent."""
    global _installed
    with _lock:
        if _installed:
            return
        _check_kedi()
        _install_refusals()
        _installed = True


def _check_kedi() -> None:
    """Another release of Kedi can hand the hook other things, or have none."""
    from kedi import __version__

    try:
        from kedi._durability import INTERFACE as handed
    except ImportError:
        handed = None
    if handed != INTERFACE:
        raise DurableError(
            f"kedi {__version__} and this kedi-durable do not belong together: install them in one "
            "go, with `pip install --upgrade 'kedi[durable]'`"
        )


def attach() -> None:
    """Hand Kedi the durability hook for one run. While it is attached, Kedi routes every
    request and tool call through it, so it is detached when the run ends."""
    from kedi import _durability

    from .hooks import DurableHook

    # The names of some parameters differ from the protocol's; Kedi gives them by their places.
    _durability._install(DurableHook(active_run))  # pyright: ignore[reportArgumentType]


def detach() -> None:
    from kedi import _durability

    _durability._uninstall()


def _install_refusals() -> None:
    """A package adapter with a Python class does not pass the seam: it refuses to start inside a
    durable run. A package's JSON-RPC bridge (a command) is durable."""
    try:
        from kedi.packages.adapters import PackageAdapter
    except ImportError:
        return
    original = PackageAdapter.__init__

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        run = active_run()
        if run is not None and self.command is None:
            raise run.stop(
                DurableError(
                    "a package adapter with a Python adapter class is not durable yet: durable run "
                    f"{run.run_id!r} supports a package's JSON-RPC bridge"
                )
            )

    __init__.__wrapped__ = original  # type: ignore[attr-defined]
    PackageAdapter.__init__ = __init__  # type: ignore[method-assign]
