"""Where this package meets Kedi.

Kedi calls :class:`~kedi_durable.hooks.DurableHook` through its private durability seam
(``kedi._durability``, a Kedi branch for #119; not public API). Kedi hands the hook every model
request and tool call, in direct and agent mode, on Pydantic AI and LangChain, and every Python
execution in the program body, with the trace frames of the Kedi statement that made it (a loop
iteration has a frame of its own) and a tool's declared risk.

Kedi internals still used here, for the contract options:

1. ``kedi.app.run_program_cli``: how a program file runs with Kedi's CLI behaviour (optimized
   prompts, lazy adapters, telemetry, profiles).
2. The harness adapters (``ClaudeAdapter``, ``CodexAdapter``, ``ACPAdapter``, ``A2AAdapter``,
   ``JsonRpcAdapter``) and package adapters (``PackageAdapter``) do not pass the seam, so their
   constructors are wrapped to refuse under an active durable run instead of running undurably.
   P1 wants a whole harness call to be one unit, under the interrupted-tool policy.
3. ``kedi.app._cli_default_profile``: the approval a program gets when it sets none, a question
   on a terminal. In a durable run a call that would be asked about stops the run instead: the
   answer is not recorded yet, so a resume would ask again. Without a terminal it is denied, as
   Kedi denies it.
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
    ("kedi.agent_adapter.adapters.codex", "CodexAdapter", "the Codex harness"),
    ("kedi.agent_adapter.adapters.acp", "ACPAdapter", "an ACP agent"),
    ("kedi.agent_adapter.adapters.a2a", "A2AAdapter", "an A2A agent"),
    ("kedi.agent_adapter.adapters.jsonrpc", "JsonRpcAdapter", "a JSON-RPC bridge"),
    ("kedi.packages.adapters", "PackageAdapter", "a package adapter"),
)


def _install_refusals() -> None:
    import importlib

    _refuse_approval_questions()

    for module_name, class_name, what in _NOT_DURABLE:
        try:
            cls = getattr(importlib.import_module(module_name), class_name)
        except (ImportError, AttributeError):
            continue
        original = cls.__init__

        def __init__(
            self: Any, *args: Any, _original: Any = original, _what: str = what, **kwargs: Any
        ) -> None:
            run = active_run()
            if run is not None:
                raise DurableError(
                    f"{_what} is not durable yet: durable run {run.run_id!r} supports Pydantic AI "
                    "and LangChain models only"
                )
            _original(self, *args, **kwargs)

        __init__.__wrapped__ = original  # type: ignore[attr-defined]
        cls.__init__ = __init__  # type: ignore[method-assign]


def _refuse_approval_questions() -> None:
    from kedi import app
    from kedi.agent_adapter.approvals.cli import CliApprovalHandler
    from kedi.agent_adapter.approvals.policy import ApprovalPolicy
    from kedi.agent_profile import AgentProfile

    class NoQuestion(CliApprovalHandler):
        """Kedi's terminal approval, except that a question stops a durable run."""

        def _refuse(self, request: Any) -> Any:
            run = active_run()
            raise DurableError(
                f"a call of {request.tool_name} needs approval, and approval decisions are not "
                f"durable yet: durable run {run.run_id if run else ''!r} would ask again on "
                "resume. Set > approval: allow or > approval: deny for it."
            )

        def _ask(self, request: Any) -> Any:
            if active_run() is not None:
                self._refuse(request)
            return super()._ask(request)

        async def _ask_async(self, request: Any) -> Any:
            if active_run() is not None:
                self._refuse(request)
            return await super()._ask_async(request)

    original = app._cli_default_profile

    def _cli_default_profile() -> Any:
        if active_run() is None:
            return original()
        return AgentProfile(approval=ApprovalPolicy.dynamic(NoQuestion()))

    _cli_default_profile.__wrapped__ = original  # type: ignore[attr-defined]
    app._cli_default_profile = _cli_default_profile  # type: ignore[assignment]
