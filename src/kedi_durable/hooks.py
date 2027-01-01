"""The durability hook Kedi calls (``kedi._durability``), and the codecs it uses.

Kedi hands :class:`DurableHook` every model request and tool call, in direct and agent mode, on
Pydantic AI and LangChain, and every Python execution in the program body, each with the trace
frames of the Kedi statement that made it (and, for a tool, its declared risk). The hook turns
each one into a unit of the active durable run. With no active run, the call runs unchanged.

Model responses cross the journal as JSON text through exact codecs. Tool results and what
Python leaves behind are pickled (:mod:`kedi_durable.codec`), so they replay as the same objects.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
import sys
import threading
from collections.abc import Awaitable, Callable, Iterable, Iterator
from concurrent.futures import CancelledError, Future, wait
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from functools import partial
from math import inf
from typing import Any, cast

from pydantic import TypeAdapter
from pydantic_ai.exceptions import ApprovalRequired, CallDeferred, ToolRetryError
from pydantic_ai.messages import ModelResponse
from pydantic_core import to_jsonable_python

from . import bindings, codec
from .engine import DurableRun, ReplayedFailure, Unit, current_unit
from .errors import Divergence, DurableError
from .known import Answer
from .loops import items_of
from .naming import (
    INSIDE,
    around,
    call_path,
    canonical_langchain_messages,
    canonical_pydantic_messages,
    digest_of,
    within,
)
from .reach import GONE, Line
from .window import Window, open_windows

_RESPONSE = TypeAdapter(ModelResponse)
_WAITS = (ApprovalRequired, CallDeferred)
"""How a Pydantic AI call says that it needs an approval, before its body runs."""


@dataclass
class _Outcome:
    """How a tool call ended: a value, or an error the model reads as its result."""

    value: Any = None
    retry: ToolRetryError | None = None


def _durability() -> Any:
    from kedi import _durability

    return _durability


def _turn_artifacts(record: Any) -> list[str]:
    """The artifacts a harness turn's Kedi tools made, as its notes name them."""
    return [value for kind, value in record.events if kind == "artifact"]


@contextmanager
def _restorable(run: DurableRun, unit: Any) -> Iterator[list[str]]:
    """A unit's record must restore what the unit made. The run keeps the artifact inventories
    Kedi opens (:mod:`kedi_durable.inventories`); an artifact made in one it does not keep would
    be missing after a replay, so a unit that makes one stops the run. A harness turn's tools run
    in contexts of their own: the turn adds the artifacts its notes name, in any inventory, since
    a turn that dies loses what its tools made (P1, finding 6)."""
    from kedi.artifacts.errors import ArtifactSerializationError

    try:
        with _durability()._collecting_artifacts() as made:
            yield made
    except ArtifactSerializationError as error:
        raise run.stop(
            DurableError(
                f"{unit.label} returned a value a durable run cannot keep as an artifact on disk "
                f"({error}); return text or JSON data, or run the program without durability"
            )
        ) from error
    if made:
        raise run.stop(
            DurableError(
                f"{unit.label} made the artifact {made[0]}, which a resume could not restore "
                "yet; run the program without durability, or raise the `> artifacts:` threshold "
                "so the result stays in the conversation"
            )
        )


@contextmanager
def _stopping(run: DurableRun) -> Iterator[None]:
    """A durable error inside a harness's call stops the run: the harness may hand the error to
    its model as the tool's, and go on."""
    try:
        yield
    except DurableError as error:
        raise run.stop(error) from error.__cause__


async def _until_stopped(run: DurableRun, notes: Any, turn: Awaitable[Any]) -> Any:
    """A harness turn's value. The turn ends where the run stops, with the run's error."""
    going = asyncio.ensure_future(turn)
    loop = asyncio.get_running_loop()

    def end() -> None:
        notes.stopped.set()
        loop.call_soon_threadsafe(going.cancel)

    with run.turn(end):
        try:
            return await going
        except asyncio.CancelledError:
            if run.stopped is None or cast(Any, asyncio.current_task()).cancelling():
                raise
            raise run.stopped from None


def _until_stopped_sync(run: DurableRun, notes: Any, turn: Callable[[], Any]) -> Any:
    """The synchronous counterpart: the harness's own wait looks at ``notes.stopped``."""
    with run.turn(notes.stopped.set):
        try:
            return turn()
        except (asyncio.CancelledError, CancelledError):
            if run.stopped is not None:
                raise run.stopped from None
            raise asyncio.CancelledError from None  # cut, and not a failure


@dataclass
class _TurnState:
    """A turn while it runs: its unit, the calls an earlier attempt recorded in it (in their
    order), the keys of those this attempt has reached, and what it replays of them itself."""

    unit: Any
    turn: Any
    calls: list[tuple[str, Any]]
    reached: set[str] = field(default_factory=set)
    replays: dict[str, Future[Any]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


def _from_a_thread(call: Any) -> Any:
    """``call``, for the threads that replay a turn's calls. What it gives to be awaited is, on
    the loop that the turn runs on."""
    loop = asyncio.get_running_loop()

    def called(*args: Any) -> Any:
        value = call(*args)
        if not inspect.isawaitable(value):
            return value

        async def awaited() -> Any:
            return await value

        return asyncio.run_coroutine_threadsafe(awaited(), loop).result()

    return called


def _beside(code: Callable[[], None]) -> None:
    """Run the code beside this one, in its context."""
    threading.Thread(target=copy_context().run, args=(code,), daemon=True).start()


def _over(replays: Iterable[Future[Any]]) -> None:
    """Wait for the replays of a turn's calls. An error of one is raised here."""
    for replay in wait(replays).done:
        replay.result()


def _turn_name(run: DurableRun, unit: Any) -> str:
    """A name for a turn that is the same on every attempt of the run and no other turn's, in
    this run or another: a harness names what it keeps for the turn outside Kedi by it (a
    Claude session), and finds that again after a crash.

    It holds the moment this journal first took the run, which the journal records: a run
    started over in a new journal, with the same id at the same path, is another run, and must
    not find the first one's sessions (it would be asked to continue them). It holds the unit's
    digest too: a request edited in a lenient run is not a continuation of the old one."""
    started = [info.created_at for info in run.journal.runs() if info.run_id == run.run_id]
    whole = f"{run.run_id}\0{started}\0{unit.key}\0{unit.digest}"
    return hashlib.sha256(whole.encode()).hexdigest()


def _calls_of(run: DurableRun, turn: Any) -> list[tuple[str, Any]]:
    """The calls an earlier attempt recorded inside ``turn``, in the order they were recorded."""
    return sorted(
        (
            (key, record)
            for key, record in list(run.recorded.items())  # other threads record meanwhile
            if record.kind == "tool" and around(key)[-1:] == [turn.key]
        ),
        key=lambda item: item[1].seq,
    )


def _said_to_model(value: Any) -> str | None:
    """What a harness's model reads of a call's result, as the call returns it (the result can
    change later). None for one with no text (an image)."""
    from kedi.agent_adapter.tools.execution import tool_result_text

    try:
        return tool_result_text(value)
    except Exception:  # noqa: BLE001 - the harness answers its model with this error then
        return None


def _failed_call(record: dict[str, Any], error: Exception, attempts: int) -> dict[str, Any]:
    said = f"{type(error).__name__}: {error}"
    return {**record, "value": None, "said": said, "attempts": attempts}


def streamed_refusal() -> DurableError:
    return DurableError(
        "a streamed model request (Stream[...], a shown stream) is not durable yet; "
        "run the program without durability, or read the answer whole"
    )


def _tool_label(name: str, args: Any) -> str:
    text = json.dumps(to_jsonable_python(args), sort_keys=True, ensure_ascii=False)
    if len(text) > 160:
        text = text[:159] + "…"
    return f"tool {name}({text})"


# Model request codecs: (what the request asks, encode a response, decode a response) -------
# A request's digest is taken over what it asks and the model it was written for.


def _said(value: Any) -> Any:
    """``value`` without the entries that say nothing: None, and empty lists and mappings.
    Requests spell "none" in more than one way (``None``, ``[]``, ``{}``), and a fallback
    model's request spells it differently from the first model's."""
    if isinstance(value, dict):
        kept = {key: _said(item) for key, item in value.items()}
        return {
            key: item for key, item in kept.items() if item is not None and item not in ([], {})
        }
    if isinstance(value, list):
        return [_said(item) for item in value]
    return value


def _pydantic_request(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "messages": canonical_pydantic_messages(to_jsonable_python(payload["messages"])),
        **_said(
            {
                "parameters": to_jsonable_python(payload["parameters"]),
                "settings": to_jsonable_python(payload["settings"]),
            }
        ),
    }


def _pydantic_encode(response: Any) -> str:
    return _RESPONSE.dump_json(response).decode()


def _pydantic_decode(text: str, payload: dict[str, Any]) -> Any:
    return _RESPONSE.validate_json(text)


def _langchain_tool(tool: Any) -> Any:
    """A tool as the model is shown it: name, description and argument schema."""
    from langchain_core.utils.function_calling import convert_to_openai_tool

    try:
        return convert_to_openai_tool(tool)
    except Exception:  # noqa: BLE001 - a tool LangChain cannot describe is named only
        return getattr(tool, "name", str(tool))


def _schema(value: Any) -> Any:
    """A response format's JSON schema, whatever form LangChain holds it in."""
    schema = getattr(value, "schema", value)
    if isinstance(schema, type) and hasattr(schema, "model_json_schema"):
        return schema.model_json_schema()
    return to_jsonable_python(schema, fallback=str)


def _langchain_asked(payload: dict[str, Any]) -> dict[str, Any]:
    """The settings and effort Kedi gives the model. LangChain sets them on the model object, so
    neither its request nor its messages show them."""
    return _said(
        {
            "settings": to_jsonable_python(
                payload["settings"], fallback=lambda value: type(value).__name__
            ),
            "effort": payload["effort"],
        }
    )


def _langchain_agent_request(payload: dict[str, Any]) -> dict[str, Any]:
    from langchain_core.messages import messages_to_dict

    request = payload["request"]
    tools = [_langchain_tool(t) for t in (request.tools or [])]
    response_format = getattr(request, "response_format", None)
    return {
        "messages": canonical_langchain_messages(messages_to_dict(request.messages)),
        "system": str(getattr(request, "system_prompt", "") or ""),
        "tools": sorted(tools, key=lambda tool: json.dumps(tool, sort_keys=True, default=str)),
        "response_format": None if response_format is None else _schema(response_format),
        **_langchain_asked(payload),
    }


def _langchain_agent_encode(response: Any) -> str:
    from langchain_core.messages import messages_to_dict

    return json.dumps(
        {
            "result": messages_to_dict(response.result),
            "structured": to_jsonable_python(response.structured_response),
        },
        ensure_ascii=False,
    )


def _langchain_agent_decode(text: str, payload: dict[str, Any]) -> Any:
    from langchain.agents.middleware.types import ModelResponse as LCResponse
    from langchain_core.messages import messages_from_dict

    record = json.loads(text)
    structured = record["structured"]
    schema = getattr(getattr(payload["request"], "response_format", None), "schema", None)
    if structured is not None and isinstance(schema, type) and hasattr(schema, "model_validate"):
        structured = schema.model_validate(structured)
    return LCResponse(result=messages_from_dict(record["result"]), structured_response=structured)


def _langchain_direct_request(payload: dict[str, Any]) -> dict[str, Any]:
    from langchain_core.messages import convert_to_messages, messages_to_dict

    return {
        "messages": canonical_langchain_messages(
            messages_to_dict(convert_to_messages(payload["messages"]))
        ),
        "structured": payload["structured"],
        "schema": payload["schema"],
        **_langchain_asked(payload),
    }


def _langchain_direct_encode(response: Any) -> str:
    from langchain_core.messages import messages_to_dict

    raw, parsed = response
    return json.dumps(
        {"raw": messages_to_dict([raw])[0], "parsed": to_jsonable_python(parsed)},
        ensure_ascii=False,
    )


def _langchain_direct_decode(text: str, payload: dict[str, Any]) -> Any:
    from langchain_core.messages import messages_from_dict

    record = json.loads(text)
    return messages_from_dict([record["raw"]])[0], record["parsed"]


def _hook_subject(subject: dict[str, Any]) -> Any:
    """What a hook event's handlers read. LangChain hands them a tool's result as a message, and
    gives each message an id: the call of a Kedi procedure, made again on a resume, returns a new
    one."""
    messages = sys.modules.get("langchain_core.messages")
    result = subject.get("result")
    if messages is not None and isinstance(result, messages.BaseMessage):
        [message] = canonical_langchain_messages(messages.messages_to_dict([result]))
        subject = {**subject, "result": message}
    return to_jsonable_python(subject, fallback=lambda value: type(value).__name__)


_MODEL_CODECS: dict[
    tuple[str, str],
    tuple[Callable[[dict[str, Any]], dict[str, Any]], Callable[[Any], str], Callable[..., Any]],
] = {
    ("pydantic", "agent"): (
        _pydantic_request,
        _pydantic_encode,
        _pydantic_decode,
    ),
    ("pydantic", "direct"): (
        _pydantic_request,
        _pydantic_encode,
        _pydantic_decode,
    ),
    ("langchain", "agent"): (
        _langchain_agent_request,
        _langchain_agent_encode,
        _langchain_agent_decode,
    ),
    ("langchain", "direct"): (
        _langchain_direct_request,
        _langchain_direct_encode,
        _langchain_direct_decode,
    ),
}


def _request_digest(request: Any) -> str:
    """What tells one model request from another: what it asks, and the model the program wrote
    it for. That is not a fallback model that serves it, so an answer a fallback gave replays for
    the first model's request, and no answer replays for a request written for another model."""
    asks = _MODEL_CODECS[(request.adapter, request.mode)][0]
    return digest_of({"model": request.model, **asks(request.payload)})


def _site(run: DurableRun, frames: Any) -> str:
    site = call_path(frames, run.versions.name)
    if not site:
        raise run.stop(
            DurableError(
                "a request arrived with no Kedi call path, so it cannot be named for resume; "
                "durable runs cover requests made while a program runs"
            )
        )
    return site


def _call_around(site: str) -> str | None:
    """The key of the call a step at ``site`` (a hook event, an approval) runs inside and is about,
    when a harness made it inside its turn. That key names the step too: the call's id is another
    one in every attempt (the harness makes a new one, or Kedi does)."""
    outer = current_unit()
    return outer.key if outer is not None and outer.site == site else None


def _python_label(run: Any) -> str:
    span = run.frames[-1].span if run.frames else None
    where = f" at line {span.start_line}" if span is not None else ""
    code = " ".join(run.code.split())
    if len(code) > 60:
        code = code[:59] + "…"
    return f"Python{where} ({code})"


class DurableHook:
    """What Kedi calls for each request, tool call and Python execution
    (``kedi._durability._Hook``)."""

    def __init__(self, active: Callable[[], DurableRun | None]) -> None:
        self._active = active
        self._programs: list[Any] = []  # the running ones; the innermost is the last
        self._runtime: Any = None  # that one, or the last that ran
        self._turns: dict[int, _TurnState] = {}  # the running turns, by their notes' id
        # The turn calls named in this process: a turn that failed and is tried again here has
        # them behind it, so the calls of the new try are new.
        self._named_calls: set[str] = set()

    def run_started(self, runtime: Any) -> None:
        """A program starts, its prelude has run. (A module the program imports is one too: its own
        code runs when it is imported.)"""
        self._programs.append(runtime)
        self._runtime = runtime
        run = self._active()
        if run is not None:
            run.started(runtime, nested=current_unit() is not None)

    def run_finished(self, runtime: Any, error: BaseException | None) -> None:
        self._programs.remove(runtime)
        if self._programs:
            self._runtime = self._programs[-1]

    def artifact_inventory(self, artifacts: Any) -> Any:
        """Keep an inventory Kedi opens on disk, recorded with the units that change it. Those
        a program has are opened before it starts (its runtime's, its modules'), in one order on
        every attempt; one opened while it runs (an evaluation row's, a conversation Python
        makes) could get another's name on resume, so it stops the run."""
        run = self._active()
        if run is None or run.artifacts is None:
            return None
        if self._programs:
            raise run.stop(
                DurableError(
                    "the program opened an artifact inventory while it ran (an evaluation row's, "
                    "or a conversation made in Python), which a durable run cannot name the same "
                    "way on resume yet; run the program without durability"
                )
            )
        return run.artifacts.place(artifacts)

    def _model_unit(self, run: DurableRun, request: Any) -> tuple[Any, Any]:
        if request.streamed:
            raise run.stop(streamed_refusal())
        if request.mode == "decision":
            raise run.stop(
                DurableError(
                    "a decision model's request (decide) is not durable yet; "
                    "run the program without durability"
                )
            )
        _, encode, decode = _MODEL_CODECS[(request.adapter, request.mode)]
        unit = run.name(
            "model", _request_digest(request), "a model request", site=_site(run, request.frames)
        )
        return unit, (encode, decode)

    async def model_request(self, request: Any, send: Any) -> Any:
        run = self._active()
        if run is None:
            return await send()
        unit, (encode, decode) = self._model_unit(run, request)

        async def call() -> str:
            with _restorable(run, unit):
                return encode(await send())

        return decode(await run.arun(unit, call), request.payload)

    def model_request_sync(self, request: Any, send: Any) -> Any:
        run = self._active()
        if run is None:
            return send()
        unit, (encode, decode) = self._model_unit(run, request)

        def call() -> str:
            with _restorable(run, unit):
                return encode(send())

        return decode(run.run(unit, call), request.payload)

    @contextmanager
    def _unrecorded(
        self,
        run: DurableRun,
        unit: Any,
        label: str,
        *,
        records: bool = False,
        handler: Any = None,
        kept: tuple[Any, ...] | None = None,
    ) -> Iterator[None]:
        """Python the run replays from a record that does not hold what it did to the program's
        bindings: a tool, a hook's handlers, an approval handler. A resume would lose such a change
        without an error, so the run stops when one is made, also by Python that then fails (a
        failed call in a harness turn is recorded too). ``unit``: whose record answers for it.
        ``records``: a Kedi procedure, whose own units record it. ``kept``: the code of a step that
        is not made again when its harness goes on with the turn: then what it does to the
        preludes' values has no record either."""
        if records:
            yield
            return
        told = handler if callable(getattr(handler, "restore", None)) else None
        values = run.preludes.marks() if kept is not None else {}
        window = Window(run.writes, _durability()._scopes(), run.preludes.own, told)
        unit.windows.append(window)

        def check() -> None:
            changed = [f"the program's {name!r}" for name in window.changed()]
            if kept is not None:
                changed += run.preludes.changed_since(values, kept)
            if changed:
                raise run.stop(
                    DurableError(
                        f"{' and '.join(changed)} changed while {label} ran, and a durable run "
                        "does not record that yet: a resume would lose the change. Make the "
                        "change in a Python line of the program, or in a tool that is a Kedi "
                        "procedure (both are recorded), or run the program without durability"
                    )
                )

        try:
            with window.running():
                yield
            check()
        except Exception:
            if run.stopped is None:
                check()
            raise
        finally:
            window.close()

    def binding(self, frames: Any) -> Any:
        """Around a statement that evaluates a value and gives it to a binding."""
        return bindings.Statement(frames).running()

    def writes_back(self) -> None:
        """The code of a line is over, and what it assigned goes into the bindings. That and the
        line's record are one step for the units beside it (:mod:`~kedi_durable.steps`), so the
        requests that the line did not wait for end first."""
        run, unit = self._active(), current_unit()
        if run is not None and unit is not None and unit.kind == "python":
            run.end_requests(unit)
            run.steps.begins(unit.key)

    def assigned(self, owner: Any, name: str, previous: Any) -> None:
        """Kedi assigned a binding of ``owner`` another value than ``previous``."""
        bindings.assigned(owner, name, previous)
        for window in open_windows():
            window.assigned(owner, name)

    def requested(self, future: Any) -> None:
        """The program made a request. The unit that did ends after it."""
        unit = current_unit()
        if unit is not None:
            unit.requests.append(future)

    def turn_step(self, step: Any, run_step: Any) -> Any:
        """What Kedi runs inside a harness turn for a tool of the harness's own: the program's
        hooks, or its approval handler. It is part of the turn, which replays whole."""
        run = self._active()
        if run is None:
            return run_step()
        kept, unit = self._step(run, step), self._turns[id(step.notes)].unit
        with self._unrecorded(run, unit, step.label, kept=kept):
            return run_step()

    async def turn_step_async(self, step: Any, run_step: Any) -> Any:
        run = self._active()
        if run is None:
            return await run_step()
        kept, unit = self._step(run, step), self._turns[id(step.notes)].unit
        with self._unrecorded(run, unit, step.label, kept=kept):
            return await run_step()

    def _step(self, run: DurableRun, step: Any) -> tuple[Any, ...] | None:
        """The turn's record holds what its steps do to the preludes' values. That of a turn the
        harness can go on with after a crash cannot: it makes the steps before that no more
        (their code is returned then)."""
        state = self._turns[id(step.notes)]
        if state.turn.keeps:
            return step.code
        run.preludes.step(state.unit.key, step.code)
        return None

    def _dumps(self, run: DurableRun, unit: Any, value: Any) -> Answer:
        """``value`` for the record of ``unit``, which ends."""
        with codec.unrecordable(unit.label):
            codec.settle([value])
        return Answer(value, self._runtime, unit.label)

    def _loads(self, run: DurableRun, payload: Any) -> Any:
        return codec.loads(cast(bytes, payload), self._runtime, run.preludes.find)

    def _notes_of(self, run: DurableRun, record: Any) -> dict[str, Any]:
        """What a call's record says beside its value, which nothing reads yet."""
        return codec.loads(cast(bytes, record.payload), self._runtime, run.preludes.known)

    def _tool_unit(self, run: DurableRun, call: Any) -> Any:
        if call.mode == "direct":
            raise run.stop(
                DurableError(
                    f"the direct-mode @ call to {call.name} is not durable yet: its result would "
                    "replay without its type; run the program without durability"
                )
            )
        if call.name == "execute_code" and call.risk is None:
            # Kedi's code mode tool (a scoped tool of that name has a risk). A cell's variables
            # live in the sandbox: a replayed cell would leave them unset for the next one.
            raise run.stop(
                DurableError(
                    "code mode is not durable yet: a cell's variables live in its sandbox, which "
                    "a resume cannot restore; run the program without durability"
                )
            )
        args = to_jsonable_python(call.args)
        return run.name(
            "tool",
            digest_of({"tool": call.name, "args": args}),
            _tool_label(call.name, args),
            call_id=call.call_id,
            site=_site(run, call.frames),
            risk=call.risk,
            reentrant=call.procedure,
            code=() if call.procedure else call.fn,
        )

    async def tool_call(self, call: Any, send: Any) -> Any:
        run = self._active()
        if run is None:
            return await send()
        unit = self._tool_unit(run, call)
        waits = () if call.settled else _WAITS
        live: list[_Outcome] = []

        async def execute() -> Answer:
            with (
                _restorable(run, unit),
                self._unrecorded(run, unit, unit.label, records=unit.reentrant),
                _durability()._counting_tool_attempts() as attempts,
            ):
                try:
                    outcome = _Outcome(value=await run.awhole(unit, send))
                except ToolRetryError as error:
                    outcome = _Outcome(retry=error)
                except waits:
                    raise
                except Exception:
                    recorded = self._recorded_retry(run, unit)
                    if recorded is None:
                        raise
                    outcome = recorded
            live.append(outcome)
            return self._dumps(run, unit, _tool_record(outcome, attempts[0]))

        payload = await run.arun(unit, execute, waits=waits)
        return self._tool_outcome(run, live, payload)

    def tool_call_sync(self, call: Any, send: Any) -> Any:
        run = self._active()
        if run is None:
            return send()
        unit = self._tool_unit(run, call)
        live: list[_Outcome] = []

        def execute() -> Answer:
            with (
                _restorable(run, unit),
                self._unrecorded(run, unit, unit.label, records=unit.reentrant),
                _durability()._counting_tool_attempts() as attempts,
            ):
                try:
                    outcome = _Outcome(value=run.whole(unit, send))
                except ToolRetryError as error:
                    outcome = _Outcome(retry=error)
                except Exception:
                    recorded = self._recorded_retry(run, unit)
                    if recorded is None:
                        raise
                    outcome = recorded
            live.append(outcome)
            return self._dumps(run, unit, _tool_record(outcome, attempts[0]))

        payload = run.run(unit, execute)
        return self._tool_outcome(run, live, payload)

    def _recorded_retry(self, run: DurableRun, unit: Any) -> _Outcome | None:
        """The error a finished call gave its model, when that call is replaying: its replay ends
        where it failed, whatever that raises now."""
        record = run.recorded.get(unit.key)
        if run.stopped is not None or record is None or record.status != "done":
            return None
        data = self._notes_of(run, record)
        return _Outcome(retry=ToolRetryError(data["retry"])) if "retry" in data else None

    def _tool_outcome(self, run: DurableRun, live: list[_Outcome], payload: bytes) -> Any:
        if live:
            outcome = live[0]
        else:
            # Replayed: the attempts it made count against the run's budget again.
            record = self._loads(run, payload)
            _durability()._admit_tool_attempts(record["attempts"])
            outcome = (
                _Outcome(retry=ToolRetryError(record["retry"]))
                if "retry" in record
                else _Outcome(value=record["value"])
            )
        if outcome.retry is not None:
            raise outcome.retry
        return outcome.value

    def _approval_unit(self, run: DurableRun, call: Any) -> Any:
        """An approval is named by the tool call it is about, and counted there: several
        policies, or a second approval after an edit that raised the risk, ask in turn."""
        site = _site(run, call.frames)
        about = _call_around(site)
        if about is None and call.call_id is not None:
            outer = current_unit()
            around_it = f"{outer.key}{INSIDE}" if outer is not None else ""
            about = f"tool:{around_it}{site}:{call.call_id}"
            site = f"{site}:{call.call_id}"
        subject = {
            "tool": call.tool,
            "arguments": to_jsonable_python(call.arguments, fallback=str),
            "risk": call.risk,
        }
        if callable(getattr(call.handler, "restore", None)):
            run.preludes.restores_itself(call.handler)
        return run.name(
            "approval",
            digest_of(subject),
            f"approval of {call.tool}",
            site=site,
            risk=call.risk,
            about=about,
            code=call.handler,
        )

    def _answer(self, run: DurableRun, unit: Any, call: Any, decision: Any) -> Answer:
        """An approval's record. One asked again about a call that was cut may answer otherwise
        than the first time (a denial, other arguments): then the call is another one."""
        first = run.first_answer(unit)
        if first is not None:
            before = self._loads(run, first)
            if _runs_with(before, call) != _runs_with(_decision_record(decision), call):
                run.another_call(unit)
        return self._dumps(run, unit, _decision_record(decision))

    def approval(self, call: Any, decide: Any) -> Any:
        """A decision of a dynamic approval handler: asked once for each run of the call it is
        about, and replayed with a call that finished."""
        run = self._active()
        if run is None:
            return decide()
        unit = self._approval_unit(run, call)
        live: list[Any] = []

        def ask() -> Answer:
            with self._unrecorded(run, unit, unit.label, handler=call.handler):
                live.append(run.whole(unit, decide))
            return self._answer(run, unit, call, live[0])

        payload = run.run(unit, ask)
        return live[0] if live else _decision(self._loads(run, payload))

    async def approval_async(self, call: Any, decide: Any) -> Any:
        run = self._active()
        if run is None:
            return await decide()
        unit = self._approval_unit(run, call)
        live: list[Any] = []

        async def ask() -> Answer:
            with self._unrecorded(run, unit, unit.label, handler=call.handler):
                live.append(await run.awhole(unit, decide))
            return self._answer(run, unit, call, live[0])

        payload = await run.arun(unit, ask)
        return live[0] if live else _decision(self._loads(run, payload))

    def _hook_unit(self, run: DurableRun, event: Any) -> Any:
        """A hook event is named by its event and, for a tool's event, the tool call; its digest
        is what the handlers read that does not change between attempts."""
        site = _site(run, event.frames)
        call = event.call_id if _call_around(site) is None else None
        site = f"{site}:{event.event}" if call is None else f"{site}:{event.event}:{call}"
        return run.name(
            "hook",
            digest_of({"event": event.event, **_hook_subject(event.subject)}),
            f"{event.event} hooks",
            site=site,
            code=event.handlers,
        )

    def hook_event(self, event: Any, run_chain: Any) -> Any:
        """What a hook event's handlers decided: run once, replayed after."""
        run = self._active()
        if run is None:
            return run_chain()
        unit = self._hook_unit(run, event)
        live: list[Any] = []

        def execute() -> Answer:
            with self._unrecorded(run, unit, unit.label):
                live.append(run.whole(unit, run_chain))
            return self._dumps(run, unit, live[0])

        payload = run.run(unit, execute)
        return live[0] if live else self._loads(run, payload)

    async def hook_event_async(self, event: Any, run_chain: Any) -> Any:
        run = self._active()
        if run is None:
            return await run_chain()
        unit = self._hook_unit(run, event)
        live: list[Any] = []

        async def execute() -> Answer:
            with self._unrecorded(run, unit, unit.label):
                live.append(await run.awhole(unit, run_chain))
            return self._dumps(run, unit, live[0])

        payload = await run.arun(unit, execute)
        return live[0] if live else self._loads(run, payload)

    def _turn_unit(self, run: DurableRun, turn: Any) -> Any:
        """A harness turn, as a whole: its answer and what it did in Kedi are recorded, and on
        resume replayed without the harness. A turn the run did not finish runs again, under the
        interrupted-tool policy: its steps happened outside Kedi's records."""
        if turn.unrecorded is not None:
            raise run.stop(
                DurableError(
                    f"a {turn.adapter} turn with {turn.unrecorded} is not durable yet: what the "
                    "turn keeps outside its answer would be lost on resume"
                )
            )
        subject = to_jsonable_python(turn.subject, fallback=lambda value: type(value).__name__)
        return run.name(
            "turn",
            digest_of(subject),
            f"{turn.adapter} turn",
            site=_site(run, turn.frames),
            effectful=True,
            reentrant=True,
            code=(),
        )

    async def harness_turn(self, turn: Any, run_turn: Any) -> Any:
        from kedi.agent_adapter.execution import run_in_worker

        run = self._active()
        if run is None:
            return await run_turn()
        unit = self._turn_unit(run, turn)
        turn = replace(turn, call=_from_a_thread(turn.call))
        live: list[Any] = []
        interrupted = self._attempted(run, unit)
        name = _turn_name(run, unit)

        async def execute() -> Any:
            if run.finished_before(unit):
                await run_in_worker(self._replay_turn, run, unit, turn)
                return run.recorded[unit.key].payload
            state = self._open_turn(run, unit, turn)
            with _restorable(run, unit) as made:
                try:
                    try:
                        sent = run_turn(interrupted, name, run.work(unit))
                        ended = partial(_until_stopped, run, turn.notes, sent)
                        live.append(await run.awhole(unit, ended))
                    except _durability()._LostWork:
                        await run.works(unit, None)
                        run.interrupted(unit)
                        sent = run_turn(interrupted, name, None)
                        ended = partial(_until_stopped, run, turn.notes, sent)
                        live.append(await run.awhole(unit, ended))
                    made.extend(_turn_artifacts(live[0]))
                    if turn.notes.kept:
                        await run_in_worker(_over, self._replay_kept(run, state))
                finally:
                    del self._turns[id(turn.notes)]
                self._unreached(run, state)
            return self._dumps(run, unit, live[0])

        payload = await run.arun(unit, execute, goes_on=lambda: turn.notes.work is not None)
        return live[0] if live else self._loads(run, payload)

    async def turn_work(self, notes: Any) -> None:
        """The turn's agent named what it does for it: recorded before the turn goes on, so a run
        that dies from here on, or loses sight of the work, follows it when it is resumed."""
        run = self._active()
        if run is not None:
            await run.works(self._turns[id(notes)].unit, notes.work)

    def harness_turn_sync(self, turn: Any, run_turn: Any) -> Any:
        run = self._active()
        if run is None:
            return run_turn()
        unit = self._turn_unit(run, turn)
        live: list[Any] = []
        interrupted = self._attempted(run, unit)

        def execute() -> Any:
            if run.finished_before(unit):
                self._replay_turn(run, unit, turn)
                return run.recorded[unit.key].payload
            state = self._open_turn(run, unit, turn)
            with _restorable(run, unit) as made:
                try:
                    sent = partial(run_turn, interrupted, _turn_name(run, unit))
                    ended = partial(_until_stopped_sync, run, turn.notes, sent)
                    live.append(run.whole(unit, ended))
                    made.extend(_turn_artifacts(live[0]))
                    if turn.notes.kept:
                        _over(self._replay_kept(run, state))
                finally:
                    del self._turns[id(turn.notes)]
                self._unreached(run, state)
            return self._dumps(run, unit, live[0])

        payload = run.run(unit, execute)
        return live[0] if live else self._loads(run, payload)

    def _attempted(self, run: DurableRun, unit: Any) -> bool:
        """Whether an earlier attempt began this turn, so the harness may hold part of it: the
        turn never finished, or it failed (its start is forgotten then) after it made calls."""
        return run.started_before(unit) or any(
            key not in self._named_calls for key, _ in _calls_of(run, unit)
        )

    def _open_turn(self, run: DurableRun, unit: Any, turn: Any) -> _TurnState:
        calls = _calls_of(run, unit)
        earlier = [(key, record) for key, record in calls if key not in self._named_calls]
        state = _TurnState(unit, turn, earlier, {key for key, _ in calls} & self._named_calls)
        self._turns[id(turn.notes)] = state
        turn.notes.earlier = tuple(self._earlier_call(run, record) for _, record in earlier)
        return state

    def _earlier_call(self, run: DurableRun, record: Any) -> Any:
        """A call an earlier attempt of a turn made, for the harness that goes on with the turn."""
        call = record.label.partition("turn's tool ")[2]
        if record.status == "started":
            return _durability()._EarlierCall(call, "cut")
        data = self._notes_of(run, record)
        if record.status == "failed":
            return _durability()._EarlierCall(call, "failed", data["said"])
        return _durability()._EarlierCall(call, "returned", data["said"])

    def _replay_turn(self, run: DurableRun, unit: Any, turn: Any) -> None:
        """A turn an earlier attempt finished: what its calls wrote is written again."""
        ended = [key for key, record in _calls_of(run, unit) if record.status != "started"]
        replays: dict[str, Future[Any]] = {key: Future() for key in ended}
        self._replay_calls(run, turn, replays)
        _over(replays.values())

    def _replay_kept(
        self, run: DurableRun, state: _TurnState, key: str | None = None
    ) -> list[Future[Any]]:
        """The harness goes on with an earlier attempt of the turn, and need not make the calls
        again that ended there (finished, or failed with an error the model read): they replay by
        themselves, from the first call on that it makes. Returns the replays that the call
        ``key`` has to wait for: its own, if it has one, and of those that had ended before it
        began. The others ran beside it, and do again. Without a key the turn is over, and waits
        for all."""
        with state.lock:
            new: dict[str, Future[Any]] = {
                k: Future()
                for k, record in state.calls
                if record.status != "started" and k not in state.reached | state.replays.keys()
            }
            state.replays.update(new)
            began = inf if key is None else run.order.began(key)
            before = [
                k
                for k, record in state.calls
                if k in state.replays and (k == key or record.seq < began)
            ]
            state.reached.update(before)
        if new:
            _beside(partial(self._replay_calls, run, state.turn, new))
        return [state.replays[k] for k in before]

    def _replay_calls(self, run: DurableRun, turn: Any, replays: dict[str, Future[Any]]) -> None:
        """Replay calls that earlier attempts of a turn ended, each once those that had ended
        before it began have: so beside those that ran beside it. What they did finds its order
        by itself (:mod:`~kedi_durable.order`)."""
        calls = sorted(replays, key=run.order.began)
        for call, following in zip(calls, [*calls[1:], None], strict=False):
            began = run.order.began(call)
            wait([replays[k] for k in calls if run.recorded[k].seq < began])
            replay = partial(self._replay_call, run, turn, call, replays[call])
            if following is not None and run.order.began(following) < run.recorded[call].seq:
                _beside(replay)
            else:
                replay()

    def _unreached(self, run: DurableRun, state: _TurnState) -> None:
        """A call an earlier attempt of the turn recorded and this one did not reach: a finished
        one the harness did not make again (a resent turn the model answered otherwise) stops a
        strict run; one that never finished meets the interrupted-tool policy. A Python tool that
        only reads, and a call that failed, left nothing to miss, unless they changed a value of
        the prelude."""
        for key, record in state.calls:
            if key in state.reached:
                continue
            if record.status != "started":
                data = self._notes_of(run, record)
                reads = data["risk"] == "read_only" and not data["procedure"]
                if (record.status == "failed" or reads) and not run.preludes.left_something(key):
                    continue
                message = (
                    f"{record.label} ran in an earlier attempt of the {state.turn.adapter} turn, "
                    "and the harness did not call it again: what it did is not in this run"
                )
                if run.divergence == "strict":
                    raise run.stop(Divergence(message))
                print(f"kedi-durable: warning: {message}", file=sys.stderr, flush=True)
            else:
                run.unfinished(record.label)

    def _replay_unit(
        self, run: DurableRun, key: str, record: Any, turn: Any
    ) -> tuple[Any, dict[str, Any]]:
        data = self._notes_of(run, record)
        self._named_calls.add(key)
        unit = run.unit_at(
            key,
            record.digest,
            record.label,
            reentrant=data["procedure"],
            failed=record.status == "failed",
            site=_site(run, turn.frames),
            code=() if data["procedure"] else None,
        )
        return unit, data

    def _replay_call(self, run: DurableRun, turn: Any, key: str, over: Future[Any]) -> None:
        """A call that ended in an earlier attempt, replayed: a Kedi procedure runs again with its
        units replaying, so its writes to the program are made again, up to where it failed if
        it did; a Python tool's record stands. It runs outside the turn's notes: it is not a call
        the harness makes."""
        try:
            over.set_result(self._replayed_value(run, turn, key))
        except BaseException as error:  # noqa: BLE001 - it is for what waits for the replay
            over.set_exception(error)

    def _replayed_value(self, run: DurableRun, turn: Any, key: str) -> Any:
        unit, data = self._replay_unit(run, key, run.recorded[key], turn)
        call = partial(turn.call, data["tool"], data["arguments"], data["call_id"])
        ran: list[Any] = []

        def again() -> None:
            token = _durability()._turn_notes.set(None)
            try:
                ran.append(run.whole(unit, call))
            except Exception:
                if not unit.failed or run.stopped is not None:
                    raise
                ran.append(None)  # it fails again, as recorded: its model read that
            finally:
                _durability()._turn_notes.reset(token)

        run.run(unit, again)
        if ran:
            return ran[0]
        _durability()._admit_tool_attempts(data["attempts"])
        return data["value"]

    def _turn_call(self, run: DurableRun, call: Any) -> tuple[_TurnState, str, str, str]:
        """A call the harness makes inside a turn: the turn, the call's key, digest and label. It is
        named by its tool and arguments, and the first occurrence of them this attempt has not
        reached, so a call made again finds its record and calls made at once get keys of their
        own."""
        state = self._turns.get(id(call.notes))
        if state is None:
            raise run.stop(
                DurableError(
                    f"the {call.adapter} harness called the Kedi tool {call.tool!r} outside a turn "
                    "the run knows"
                )
            )
        arguments = to_jsonable_python(call.arguments)
        digest = digest_of({"tool": call.tool, "args": arguments})
        prefix = f"tool:{state.unit.key}{INSIDE}{digest[:16]}#"
        label = f"{call.adapter} turn's {_tool_label(call.tool, arguments)}"
        with state.lock:
            unreached = [
                (k, r) for k, r in state.calls if k.startswith(prefix) and k not in state.reached
            ]
            started = [k for k, r in unreached if r.status == "started"]
            done = [k for k, r in unreached if r.status == "done"]
            # After a call that failed, the harness that kept it makes a new one. So does one that
            # asks a tool again that only reads: what that says can be something else by now.
            over = ("failed", "done") if call.risk == "read_only" else ("failed",)
            taken = state.reached | (
                {k for k, r in unreached if r.status in over} if call.notes.kept else set()
            )
            if call.notes.kept and started:
                # Codex and Claude make the call they were cut in again (seen live): this is it.
                key = started[0]
            else:
                if call.notes.kept and {*done} - taken:
                    self._ambiguous(run, label)
                n = 0
                while f"{prefix}{n}" in taken:
                    n += 1
                key = f"{prefix}{n}"
            state.reached.add(key)
            self._named_calls.add(key)
        return state, key, digest, label

    def _turn_call_unit(
        self, run: DurableRun, call: Any, state: _TurnState, key: str, digest: str, label: str
    ) -> tuple[Any, dict[str, Any]]:
        unit = run.unit_at(
            key,
            digest,
            label,
            risk=call.risk,
            reentrant=call.procedure,
            site=_site(run, state.turn.frames),
            code=() if call.procedure else call.fn,
        )
        record = {
            "tool": call.tool,
            "arguments": call.arguments,
            "call_id": call.call_id,
            "procedure": call.procedure,
            "risk": call.risk,
        }
        return unit, record

    @staticmethod
    def _ambiguous(run: DurableRun, label: str) -> None:
        """The harness (Codex, Claude) goes on with an attempt that finished this same call, and
        makes it again: it may be repeating that call (its answer never reached the harness) or
        making a new one (the same procedure again). The run cannot tell which, and either guess
        can lose or double a write: a strict run stops; a lenient one takes it as the same call
        and warns."""
        message = (
            f"the harness made {label} again in a turn it continued, after an earlier attempt "
            "finished the same call: it may repeat that call, or make a new one, and the run "
            "cannot tell which. (A tool that only reads simply runs again, if it is declared "
            "`risk: read_only`)"
        )
        if run.divergence == "strict":
            raise run.stop(Divergence(message))
        print(f"kedi-durable: warning: {message}; taking it as the same call", file=sys.stderr)

    async def harness_tool(self, call: Any, run_call: Any) -> Any:
        """A Kedi tool a harness calls inside its turn: a unit inside the turn's. It is recorded
        when it ends, with its arguments, so the turn's replay can make its writes again: also
        when it fails, since the harness hands most errors to its model and goes on."""
        from kedi.agent_adapter.execution import run_in_worker

        run = self._active()
        if run is None:
            return await run_call()
        live: list[Any] = []
        counted: list[Any] = []
        with _stopping(run):
            state, key, *said = self._turn_call(run, call)
            if call.notes.kept:
                await run_in_worker(_over, self._replay_kept(run, state, key))
            if key in state.replays:  # a lenient run takes it as the same call
                return state.replays[key].result()
            unit, record = self._turn_call_unit(run, call, state, key, *said)

            async def execute() -> Answer:
                with (
                    _stopping(run),
                    _restorable(run, unit),
                    self._unrecorded(run, unit, unit.label, records=call.procedure),
                    _durability()._counting_tool_attempts() as attempts,
                ):
                    counted.append(attempts)
                    live.append(await run.awhole(unit, run_call))
                    data = {
                        **record,
                        "value": live[0],
                        "said": _said_to_model(live[0]),
                        "attempts": attempts[0],
                    }
                    return self._dumps(run, unit, data)

            def failure(error: Exception) -> Answer:
                return self._dumps(run, unit, _failed_call(record, error, counted[0][0]))

            payload = await run.arun(unit, execute, failure=failure)
            return live[0] if live else self._replayed_call(run, payload)

    def harness_tool_sync(self, call: Any, run_call: Any) -> Any:
        run = self._active()
        if run is None:
            return run_call()
        live: list[Any] = []
        counted: list[Any] = []
        with _stopping(run):
            state, key, *said = self._turn_call(run, call)
            if call.notes.kept:
                _over(self._replay_kept(run, state, key))
            if key in state.replays:
                return state.replays[key].result()
            unit, record = self._turn_call_unit(run, call, state, key, *said)

            def execute() -> Answer:
                with (
                    _stopping(run),
                    _restorable(run, unit),
                    self._unrecorded(run, unit, unit.label, records=call.procedure),
                    _durability()._counting_tool_attempts() as attempts,
                ):
                    counted.append(attempts)
                    live.append(run.whole(unit, run_call))
                    data = {
                        **record,
                        "value": live[0],
                        "said": _said_to_model(live[0]),
                        "attempts": attempts[0],
                    }
                    return self._dumps(run, unit, data)

            def failure(error: Exception) -> Answer:
                return self._dumps(run, unit, _failed_call(record, error, counted[0][0]))

            payload = run.run(unit, execute, failure=failure)
            return live[0] if live else self._replayed_call(run, payload)

    def _replayed_call(self, run: DurableRun, payload: bytes) -> Any:
        data = self._loads(run, payload)
        _durability()._admit_tool_attempts(data["attempts"])
        return data["value"]

    def python(self, python: Any, execute: Any) -> Any:
        """One Python execution as a unit: run it and record what it returned and what it left in
        the program's bindings, or replay that record without running it."""
        run = self._active()
        if run is None:
            return execute()
        unit = run.name(
            "python",
            digest_of({"kind": python.kind, "code": python.code}),
            _python_label(python),
            site=_site(run, python.frames),
            effectful=True,
            light=True,
        )
        unit.caught = python.caught
        statement = bindings.statement_of(python)
        if statement is not None:
            unit.ended = statement.ended
        runtime = python.runtime
        inputs = bindings.settled_inputs(python)
        did: list[dict[str, Any]] = []
        began: list[bindings.Replay] = []

        def replays(record: Any, *began: bindings.Replay, late: bool = False) -> bindings.Replay:
            own, there, cut = run.preludes.own(), run.preludes.there, run.preludes.cut
            return bindings.Replay(python, record, own, *began, late=late, find=there, cut=cut)

        def atoms() -> dict[str, str]:
            return bindings.read_by(python, run.first.is_secret if run.first else lambda _: False)

        def begins() -> None:
            """The units that ended beside it know what it put into the preludes' values by the names
            that its record has for that."""
            bindings.settled_inputs(python)
            began.append(replays(run.recorded[unit.key]))
            told = [(name, item) for name, item in began[0].given if item is not GONE]
            run.preludes.has(unit.key, told)

        def comes(waited: bool) -> None:
            """Its turn has come: the bindings, and the preludes' values, are as those before it
            left them."""
            names = bindings.settled_inputs(python) if waited else inputs
            unit.code = Line(runtime, python.names(), names, python.code)
            record = run.recorded.get(unit.key)
            if record is not None and record.payload is not None:
                late = run.order.is_late(unit.key)
                replay = replays(record, *began, late=late)

                def again() -> None:
                    with run.writes.line(open_windows(), replay):
                        if unit.astray is not None:
                            raise run.stop(Divergence(unit.astray))
                        did.append(replay.apply(run, unit.label))

                unit.given, unit.again = replay.given, again
                unit.astray = replay.astray(run, unit.label)
                unit.other = _reads_otherwise(run, unit, record, replay.atoms, atoms())

        def runs() -> None:
            unit.code = Line(runtime, python.names(), python.bindings(), python.code)

        unit.begins, unit.comes, unit.runs = begins, comes, runs
        live: list[Any] = []
        watched: list[bindings.Watch] = []

        def call() -> Answer:
            watch = partial(bindings.Watch, python, atoms=atoms())
            program = run.preludes.watched(unit.key, watch)
            watched.append(program)
            with (
                run.writes.line(open_windows(), program),
                program.running(),
                _restorable(run, unit),
                run.steps.code(unit.key),
            ):
                live.append(items_of(python.frames, run.whole(unit, execute)))
            with _stopping(run):
                return watched[0].record(unit.label, live[0])

        def failure(error: Exception) -> Answer:
            # What the code had changed by then, and the error itself, so a replay of the call
            # around this raises it again. One pickle cannot carry is told by its absence.
            said: Exception | None = error
            try:
                data = codec.dumps(error, runtime, what="an error", own=run.preludes.own())
                codec.loads(data, runtime, run.preludes.find)
            except Exception:  # noqa: BLE001 - an error class can take arguments it does not keep
                said = None
            with _stopping(run):
                return watched[0].record(unit.label, None, error=said)

        failed: ReplayedFailure | None = None
        try:
            # Only inside another unit can a failure be read by a model, and the program go on.
            run.run(unit, call, failure=failure if current_unit() is not None else None)
        except ReplayedFailure as ended:
            if ended.payload is None:
                raise
            failed = ended
        if live:
            return live[0]
        if failed is not None:
            raise did[0]["error"] or failed from None
        return did[0]["result"]

    def bodies(self, frames: Any) -> Any:
        """What runs the bodies of a ``> map:``, in the order that a resume needs."""
        run = self._active()
        return None if run is None else run.bodies(_site(run, frames))

    def text(self, text: Any, make: Any) -> Any:
        """What a prompt or an output shows of a list, a dict or a model. It is recorded: when a
        resume comes to it, the lines beside it can have done more to the value, or less."""
        run = self._active()
        if run is None:
            return make()
        unit = run.name(
            "text",
            digest_of({"subject": text.subject}),
            f"the text of <{text.subject}>",
            site=_site(run, text.frames),
            light=True,
            code=(),
        )
        unit.reads = _shows(text.subject)
        live: list[Any] = []

        def execute() -> Answer:
            live.append(make())
            return self._dumps(run, unit, live[0])

        payload = run.run(unit, execute)
        return live[0] if live else self._loads(run, payload)


def _shows(subject: str) -> Line | None:
    """What a template reads that shows this, like the code of a line."""
    scopes = _durability()._scopes()
    names = frozenset(re.findall(r"\w+", subject))
    held = {n: scope[n] for _, scope in reversed(scopes) for n in names & scope.keys()}
    return Line(scopes[0][0], names, held) if scopes else None


def _reads_otherwise(
    run: DurableRun, unit: Unit, record: Any, was: dict[str, str], now: dict[str, str]
) -> str | None:
    """A text or a number that a line reads by a binding, and that was another one when it ran. (Not
    where something beside the line can have assigned it: that can come before the line or after.)"""
    others = [name for name in was if now.get(name) != was[name]]
    for key, beside in list(run.recorded.items()) if others else ():
        if (
            beside.kind in ("model", "text", "wait")
            or beside.seq < record.began
            or (beside.began or beside.seq) > record.seq
            or within(key, unit.key)
            or within(unit.key, key)
        ):
            continue
        if beside.kind != "python" or beside.status != "done":
            return None
        others = [name for name in others if name not in bindings.assigns(beside)]
    return repr(others[0]) if others else None


def _tool_record(outcome: _Outcome, attempts: int) -> dict[str, Any]:
    """A tool call's record: its value, or the error the model reads instead (a failed attempt
    Pydantic AI hands back to the model), and how many attempts it made."""
    if outcome.retry is not None:
        return {"retry": outcome.retry.tool_retry, "attempts": attempts}
    return {"value": outcome.value, "attempts": attempts}


def _decision_record(decision: Any) -> dict[str, Any]:
    edit = decision.edit_arguments
    return {
        "decision": decision.decision,
        "edit_arguments": None if edit is None else dict(edit),
        "reason": decision.reason,
    }


def _runs_with(record: dict[str, Any], call: Any) -> str | None:
    """What an approval's answer lets the call run with: its arguments, or nothing (a denial)."""
    if record["decision"] == "deny":
        return None
    edited = record["edit_arguments"]
    return digest_of(to_jsonable_python(call.arguments if edited is None else edited, fallback=str))


def _decision(record: dict[str, Any]) -> Any:
    from kedi.agent_adapter.approvals.policy import ApprovalDecision

    return ApprovalDecision(**record)
