"""Where this package meets Kedi.

Kedi calls :class:`~kedi_durable.hooks.DurableHook` through its private durability seam
(``kedi._durability``, a Kedi branch for #119; not public API). Kedi hands the hook every model
request and tool call, in direct and agent mode, on Pydantic AI and LangChain, and every Python
execution in the program body, with the trace frames of the Kedi statement that made it (a loop
iteration has a frame of its own) and a tool's declared risk.

Kedi internals still used here, for the contract options:

1. ``kedi.app.run_program_cli``: how a program file runs with Kedi's CLI behaviour (optimized
   prompts, lazy adapters, telemetry, profiles).
2. The harness adapters (``ClaudeAdapter``, ``ACPAdapter``, ``A2AAdapter``) and
   package adapters with a Python class (``PackageAdapter`` without a command) do not pass the
   seam, so their constructors are wrapped to refuse under an active durable run instead of
   running undurably. A JSON-RPC bridge and Codex pass it: each of their turns is a unit.
"""

from __future__ import annotations

import threading
from typing import Any

from .engine import DurableError, DurableRun

_lock = threading.Lock()
_installed = False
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
    """Check that Kedi has the durability seam, and install the adapter refusals. Idempotent."""
    global _installed
    with _lock:
        if _installed:
            return
        try:
            from kedi import _durability  # noqa: F401
        except ImportError as error:
            raise DurableError(
                "this kedi has no durability seam (kedi._durability); install the kedi build "
                "from the durable-execution branch"
            ) from error
        _install_refusals()
        _installed = True


def attach() -> None:
    """Hand Kedi the durability hook for one run. While it is attached, Kedi routes every
    request and tool call through it, so it is detached when the run ends."""
    from kedi import _durability

    from .hooks import DurableHook

    _durability._install(DurableHook(active_run))


def detach() -> None:
    from kedi import _durability

    _durability._uninstall()


_NOT_DURABLE = (
    ("kedi.agent_adapter.adapters.claude", "ClaudeAdapter", "the Claude harness"),
    ("kedi.agent_adapter.adapters.acp", "ACPAdapter", "an ACP agent"),
    ("kedi.agent_adapter.adapters.a2a", "A2AAdapter", "an A2A agent"),
    ("kedi.packages.adapters", "PackageAdapter", "a package adapter"),
)


def _install_refusals() -> None:
    import importlib

    for module_name, class_name, what in _NOT_DURABLE:
        try:
            cls = getattr(importlib.import_module(module_name), class_name)
        except (ImportError, AttributeError):
            continue
        original = cls.__init__

        def __init__(
            self: Any,
            *args: Any,
            _original: Any = original,
            _what: str = what,
            _package: bool = class_name == "PackageAdapter",
            **kwargs: Any,
        ) -> None:
            run = active_run()
            if run is not None and not _package:
                raise DurableError(
                    f"{_what} is not durable yet: durable run {run.run_id!r} supports Pydantic AI "
                    "and LangChain models, Codex, and JSON-RPC bridges"
                )
            _original(self, *args, **kwargs)
            # A package's JSON-RPC bridge (a command) is durable; its Python adapter class is not.
            if run is not None and self.command is None:
                raise DurableError(
                    f"{_what} with a Python adapter class is not durable yet: durable run "
                    f"{run.run_id!r} supports a package's JSON-RPC bridge"
                )

        __init__.__wrapped__ = original  # type: ignore[attr-defined]
        cls.__init__ = __init__  # type: ignore[method-assign]
