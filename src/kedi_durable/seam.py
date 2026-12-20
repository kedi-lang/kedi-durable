"""The provisional seam between Kedi and this package.

Kedi has no durability contract yet (#119 leaves its design open), so this module reaches into
Kedi's internals to put the hooks in place. Everything that does so lives here, and the list
below is the evidence for the contract: each entry is something a public seam would have to offer.

Kedi internals used:

1. ``kedi.agent_adapter.adapters.pydantic.PydanticAdapter.__init__``: wrapped to append
   :class:`~kedi_durable.hooks.DurableCapability` to ``capabilities``. A seam would let a package
   contribute a capability (or a request/tool wrapper) to every adapter Kedi builds.
2. ``kedi.agent_adapter.adapters.langchain.adapter.LangChainAdapter._middleware_for_run``:
   wrapped to append the durable middleware. Same need as 1, for LangChain.
3. ``KediRuntime.current_trace_frames()``: the call path a unit is named by. A seam would hand
   the hook a stable site identity, ideally with an iteration index, so repeats of one site in a
   loop are named by position, not by arrival.
4. ``kedi.app.run_program_cli`` and ``kedi.app.compile_program`` (wrapped to capture the runtime):
   how a program file is run with Kedi's CLI behaviour (optimized prompts, lazy adapters,
   telemetry, profiles). A seam would give a run hook (before/after the run, with the runtime).
5. Tool risk (``__kedi_tool_risk__``) does not reach the Pydantic AI tool definition, so every
   interrupted tool gets the same policy here. A seam would pass the tool's risk to the hook, so
   ``read_only`` tools rerun silently.
6. ``kedi.agent_adapter.adapters.pydantic.direct._request`` and
   ``kedi.agent_adapter.adapters.langchain.direct._request``: direct mode (Kedi's default for
   ``kedi run``) sends requests without an agent run, so neither the capability nor the
   middleware sees them. Both module functions are wrapped. A seam would give one request hook
   that covers direct and agent mode alike.
7. The harness adapters (``ClaudeAdapter``, ``CodexAdapter``, ``ACPAdapter``, ``A2AAdapter``,
   ``JsonRpcAdapter``) and package adapters (``PackageAdapter``) have no hook here, so their
   constructors are wrapped to refuse under an active durable run instead of running undurably.
   A seam would make a whole harness call one unit (P1: under the interrupted-tool policy).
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
    """Put the hooks into Kedi's adapters. Idempotent; adapters built earlier are not changed."""
    global _installed
    with _lock:
        if _installed:
            return
        _install_pydantic()
        _install_langchain()
        _install_direct()
        _install_refusals()
        _installed = True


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

    for module_name, class_name, what in _NOT_DURABLE:
        try:
            cls = getattr(importlib.import_module(module_name), class_name)
        except (ImportError, AttributeError):
            continue
        original = cls.__init__

        def __init__(self: Any, *args: Any, _original: Any = original, _what: str = what, **kwargs: Any) -> None:
            run = active_run()
            if run is not None:
                raise DurableError(
                    f"{_what} is not durable yet: durable run {run.run_id!r} supports Pydantic AI "
                    "and LangChain models only"
                )
            _original(self, *args, **kwargs)

        __init__.__wrapped__ = original  # type: ignore[attr-defined]
        cls.__init__ = __init__  # type: ignore[method-assign]


def _install_direct() -> None:
    from kedi.agent_adapter.adapters.pydantic import direct as pydantic_direct

    from .hooks import wrap_langchain_direct, wrap_pydantic_direct

    original = pydantic_direct._request
    wrapped = wrap_pydantic_direct(original, active_run)
    wrapped.__wrapped__ = original
    pydantic_direct._request = wrapped
    try:
        from kedi.agent_adapter.adapters.langchain import direct as langchain_direct
    except ImportError:  # LangChain is optional for Kedi
        return
    original_lc = langchain_direct._request
    wrapped_lc = wrap_langchain_direct(original_lc, active_run)
    wrapped_lc.__wrapped__ = original_lc
    langchain_direct._request = wrapped_lc


def _install_pydantic() -> None:
    from kedi.agent_adapter.adapters.pydantic import PydanticAdapter

    from .hooks import DurableCapability

    original = PydanticAdapter.__init__

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        capabilities = list(kwargs.get("capabilities") or ())
        capabilities.append(DurableCapability(active_run))
        kwargs["capabilities"] = capabilities
        original(self, *args, **kwargs)

    __init__.__wrapped__ = original  # type: ignore[attr-defined]
    PydanticAdapter.__init__ = __init__  # type: ignore[method-assign]


def _install_langchain() -> None:
    try:
        from kedi.agent_adapter.adapters.langchain.adapter import LangChainAdapter
    except ImportError:  # LangChain is optional for Kedi
        return

    from .hooks import langchain_middleware

    original = LangChainAdapter._middleware_for_run
    middleware: list[Any] = []

    def _middleware_for_run(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not middleware:
            middleware.append(langchain_middleware(active_run))
        return [*original(self, *args, **kwargs), middleware[0]]

    _middleware_for_run.__wrapped__ = original  # type: ignore[attr-defined]
    LangChainAdapter._middleware_for_run = _middleware_for_run  # type: ignore[method-assign]
