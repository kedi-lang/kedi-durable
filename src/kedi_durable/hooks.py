"""The durability hook Kedi calls (``kedi._durability``), and the codecs it uses.

Kedi hands :class:`DurableHook` every model request and tool call, in direct and agent mode, on
Pydantic AI and LangChain, and every Python execution in the program body, each with the trace
frames of the Kedi statement that made it (and, for a tool, its declared risk). The hook turns
each one into a unit of the active durable run. With no active run, the call runs unchanged.

Model responses cross the journal as JSON text through exact codecs. Tool results and what
Python leaves behind are pickled (:mod:`kedi_durable.codec`), so they replay as the same objects.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, cast

from pydantic import TypeAdapter
from pydantic_ai.exceptions import ApprovalRequired, CallDeferred, ToolRetryError
from pydantic_ai.messages import ModelResponse
from pydantic_core import to_jsonable_python

from . import codec, prelude
from .engine import Divergence, DurableError, DurableRun, ReplayedFailure, current_unit
from .naming import call_path, canonical_langchain_messages, canonical_pydantic_messages, digest_of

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


@dataclass
class _TurnState:
    """A turn while it runs: its unit, the calls an earlier attempt recorded in it (in their
    order), and the keys of those this attempt has reached."""

    unit: Any
    turn: Any
    calls: list[tuple[str, Any]]
    reached: set[str] = field(default_factory=set)
    lock: threading.Lock = field(default_factory=threading.Lock)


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
    prefix = f"tool:{turn.key}>"
    return sorted(
        (
            (key, record)
            for key, record in list(run.recorded.items())  # other threads record meanwhile
            if key.startswith(prefix) and ">" not in key[len(prefix) :]
        ),
        key=lambda item: item[1].seq,
    )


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


def _site(frames: Any) -> str:
    site = call_path(frames)
    if not site:
        raise DurableError(
            "a request arrived with no Kedi call path, so it cannot be named for resume; "
            "durable runs cover requests made while a program runs"
        )
    return site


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
        self._runtime: Any = None
        self._turns: dict[int, _TurnState] = {}  # the running turns, by their notes' id
        # The turn calls named in this process: a turn that failed and is tried again here has
        # them behind it, so the calls of the new try are new.
        self._named_calls: set[str] = set()

    def run_started(self, runtime: Any) -> None:
        self._runtime = runtime

    def run_finished(self, runtime: Any, error: BaseException | None) -> None:
        pass

    def artifact_inventory(self, artifacts: Any) -> Any:
        """Keep an inventory Kedi opens on disk, recorded with the units that change it. Those
        a program has are opened before it starts (its runtime's, its modules'), in one order on
        every attempt; one opened while it runs (an evaluation row's, a conversation Python
        makes) could get another's name on resume, so it stops the run."""
        run = self._active()
        if run is None or run.artifacts is None:
            return None
        if self._runtime is not None:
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
            raise streamed_refusal()
        if request.mode == "decision":
            raise DurableError(
                "a decision model's request (decide) is not durable yet; "
                "run the program without durability"
            )
        _, encode, decode = _MODEL_CODECS[(request.adapter, request.mode)]
        unit = run.name(
            "model", _request_digest(request), "a model request", site=_site(request.frames)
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
    def _unrecorded(self, run: DurableRun, label: str, *, records: bool = False) -> Iterator[None]:
        """Python the run replays from a record that does not hold what it did to the prelude: a
        tool, a hook's handlers, an approval handler. A resume would lose such a change without
        an error, so the run stops when one is made, also by Python that then fails (a failed
        call in a harness turn is recorded too). ``records``: a Kedi procedure, whose own units
        record it."""
        if records:
            yield
            return
        guard = prelude.Guard(self._runtime)

        def check() -> None:
            changed = guard.changed()
            if changed:
                names = ", ".join(repr(name) for name in changed)
                raise run.stop(
                    DurableError(
                        f"the prelude's {names} changed while {label} ran, and a durable run "
                        "does not record that yet: a resume would lose the change. Make the "
                        "change in a Python line of the program or in a Kedi procedure (both are "
                        "recorded), or run the program without durability"
                    )
                )

        try:
            yield
        except Exception:
            if run.stopped is None:
                check()
            raise
        check()

    def _tool_unit(self, run: DurableRun, call: Any) -> Any:
        if call.mode == "direct":
            raise DurableError(
                f"the direct-mode @ call to {call.name} is not durable yet: its result would "
                "replay without its type; run the program without durability"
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
            site=_site(call.frames),
            risk=call.risk,
            reentrant=getattr(call, "procedure", False),
        )

    async def tool_call(self, call: Any, send: Any) -> Any:
        run = self._active()
        if run is None:
            return await send()
        unit = self._tool_unit(run, call)
        live: list[_Outcome] = []

        async def execute() -> bytes:
            with (
                _restorable(run, unit),
                self._unrecorded(run, unit.label, records=unit.reentrant),
                _durability()._counting_tool_attempts() as attempts,
            ):
                try:
                    outcome = _Outcome(value=await send())
                except ToolRetryError as error:
                    outcome = _Outcome(retry=error)
                except Exception:
                    recorded = self._recorded_retry(run, unit)
                    if recorded is None:
                        raise
                    outcome = recorded
            live.append(outcome)
            return self._tool_record(outcome, attempts[0], unit.label)

        payload = await run.arun(unit, execute, waits=() if call.settled else _WAITS)
        return self._tool_outcome(live, payload)

    def tool_call_sync(self, call: Any, send: Any) -> Any:
        run = self._active()
        if run is None:
            return send()
        unit = self._tool_unit(run, call)
        live: list[_Outcome] = []

        def execute() -> bytes:
            with (
                _restorable(run, unit),
                self._unrecorded(run, unit.label, records=unit.reentrant),
                _durability()._counting_tool_attempts() as attempts,
            ):
                try:
                    outcome = _Outcome(value=send())
                except ToolRetryError as error:
                    outcome = _Outcome(retry=error)
                except Exception:
                    recorded = self._recorded_retry(run, unit)
                    if recorded is None:
                        raise
                    outcome = recorded
            live.append(outcome)
            return self._tool_record(outcome, attempts[0], unit.label)

        payload = run.run(unit, execute)
        return self._tool_outcome(live, payload)

    def _recorded_retry(self, run: DurableRun, unit: Any) -> _Outcome | None:
        """The error a finished call gave its model, when that call is replaying: its replay ends
        where it failed, whatever that raises now."""
        record = run.recorded.get(unit.key)
        if run.stopped is not None or record is None or record.status != "done":
            return None
        data = codec.loads(cast(bytes, record.payload), self._runtime)
        return _Outcome(retry=ToolRetryError(data["retry"])) if "retry" in data else None

    def _tool_record(self, outcome: _Outcome, attempts: int, label: str) -> bytes:
        """A tool call's record: its value, or the error the model reads instead (a failed
        attempt Pydantic AI hands back to the model), and how many attempts it made."""
        if outcome.retry is not None:
            record = {"retry": outcome.retry.tool_retry, "attempts": attempts}
        else:
            record = {"value": outcome.value, "attempts": attempts}
        return codec.dumps(record, self._runtime, what=label)

    def _tool_outcome(self, live: list[_Outcome], payload: bytes) -> Any:
        if live:
            outcome = live[0]
        else:
            # Replayed: the attempts it made count against the run's budget again.
            record = codec.loads(payload, self._runtime)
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
        site = _site(call.frames)
        outer = current_unit()
        about = None
        if outer is not None and outer.site == site:
            about = outer.key  # a call of a harness turn, which its approval is asked inside
        elif call.call_id is not None:
            about = f"tool:{f'{outer.key}>' if outer is not None else ''}{site}:{call.call_id}"
        if call.call_id is not None:
            site = f"{site}:{call.call_id}"
        subject = {
            "tool": call.tool,
            "arguments": to_jsonable_python(call.arguments, fallback=str),
            "risk": call.risk,
        }
        return run.name(
            "approval",
            digest_of(subject),
            f"approval of {call.tool}",
            site=site,
            risk=call.risk,
            about=about,
        )

    def _answer(self, run: DurableRun, unit: Any, call: Any, decision: Any) -> bytes:
        """An approval's record. One asked again about a call that was cut may answer otherwise
        than the first time (a denial, other arguments): then the call is another one."""
        first = run.first_answer(unit)
        if first is not None:
            before = codec.loads(cast(bytes, first), self._runtime)
            if _runs_with(before, call) != _runs_with(_decision_record(decision), call):
                run.another_call(unit)
        return codec.dumps(_decision_record(decision), self._runtime, what=unit.label)

    def approval(self, call: Any, decide: Any) -> Any:
        """A decision of a dynamic approval handler: asked once for each run of the call it is
        about, and replayed with a call that finished."""
        run = self._active()
        if run is None:
            return decide()
        unit = self._approval_unit(run, call)
        live: list[Any] = []

        def ask() -> bytes:
            with self._unrecorded(run, unit.label):
                live.append(decide())
            return self._answer(run, unit, call, live[0])

        payload = run.run(unit, ask)
        return live[0] if live else _decision(codec.loads(payload, self._runtime))

    async def approval_async(self, call: Any, decide: Any) -> Any:
        run = self._active()
        if run is None:
            return await decide()
        unit = self._approval_unit(run, call)
        live: list[Any] = []

        async def ask() -> bytes:
            with self._unrecorded(run, unit.label):
                live.append(await decide())
            return self._answer(run, unit, call, live[0])

        payload = await run.arun(unit, ask)
        return live[0] if live else _decision(codec.loads(payload, self._runtime))

    def _hook_unit(self, run: DurableRun, event: Any) -> Any:
        """A hook event is named by its event and, for a tool's event, the tool call; its digest
        is what the handlers read that does not change between attempts."""
        site = f"{_site(event.frames)}:{event.event}"
        if event.call_id is not None:
            site = f"{site}:{event.call_id}"
        subject = to_jsonable_python(event.subject, fallback=lambda value: type(value).__name__)
        return run.name(
            "hook",
            digest_of({"event": event.event, **subject}),
            f"{event.event} hooks",
            site=site,
        )

    def hook_event(self, event: Any, run_chain: Any) -> Any:
        """What a hook event's handlers decided: run once, replayed after."""
        run = self._active()
        if run is None:
            return run_chain()
        unit = self._hook_unit(run, event)
        live: list[Any] = []

        def execute() -> bytes:
            with self._unrecorded(run, unit.label):
                live.append(run_chain())
            return codec.dumps(live[0], self._runtime, what=unit.label)

        payload = run.run(unit, execute)
        return live[0] if live else codec.loads(payload, self._runtime)

    async def hook_event_async(self, event: Any, run_chain: Any) -> Any:
        run = self._active()
        if run is None:
            return await run_chain()
        unit = self._hook_unit(run, event)
        live: list[Any] = []

        async def execute() -> bytes:
            with self._unrecorded(run, unit.label):
                live.append(await run_chain())
            return codec.dumps(live[0], self._runtime, what=unit.label)

        payload = await run.arun(unit, execute)
        return live[0] if live else codec.loads(payload, self._runtime)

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
            site=_site(turn.frames),
            effectful=True,
        )

    async def harness_turn(self, turn: Any, run_turn: Any) -> Any:
        run = self._active()
        if run is None:
            return await run_turn()
        unit = self._turn_unit(run, turn)
        live: list[Any] = []
        interrupted = self._attempted(run, unit)

        async def execute() -> bytes:
            state = self._open_turn(run, unit, turn)
            with _restorable(run, unit) as made:
                try:
                    live.append(await run_turn(interrupted, _turn_name(run, unit)))
                    made.extend(_turn_artifacts(live[0]))
                    if turn.notes.kept:
                        for key, record in self._kept_calls(state, None):
                            await self._replay_call(run, key, record, turn)
                finally:
                    del self._turns[id(turn.notes)]
                self._unreached(run, state)
            return codec.dumps(live[0], self._runtime, what=unit.label)

        payload = await run.arun(unit, execute)
        if live:
            return live[0]
        for key, record in _calls_of(run, unit):  # a finished turn: its calls' writes, in order
            if record.status != "started":
                await self._replay_call(run, key, record, turn)
        return codec.loads(payload, self._runtime)

    def harness_turn_sync(self, turn: Any, run_turn: Any) -> Any:
        run = self._active()
        if run is None:
            return run_turn()
        unit = self._turn_unit(run, turn)
        live: list[Any] = []
        interrupted = self._attempted(run, unit)

        def execute() -> bytes:
            state = self._open_turn(run, unit, turn)
            with _restorable(run, unit) as made:
                try:
                    live.append(run_turn(interrupted, _turn_name(run, unit)))
                    made.extend(_turn_artifacts(live[0]))
                    if turn.notes.kept:
                        for key, record in self._kept_calls(state, None):
                            self._replay_call_sync(run, key, record, turn)
                finally:
                    del self._turns[id(turn.notes)]
                self._unreached(run, state)
            return codec.dumps(live[0], self._runtime, what=unit.label)

        payload = run.run(unit, execute)
        if live:
            return live[0]
        for key, record in _calls_of(run, unit):
            if record.status != "started":
                self._replay_call_sync(run, key, record, turn)
        return codec.loads(payload, self._runtime)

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
        return state

    def _kept_calls(self, state: _TurnState, key: str | None) -> list[tuple[str, Any]]:
        """The calls of an earlier attempt that ended (finished, or failed with an error the
        model read) and that the harness kept (it goes on with that attempt), recorded before
        ``key`` (all of them for None) and not reached by this one: their writes are made before
        the call that comes after them."""
        with state.lock:
            keys = [k for k, _ in state.calls]
            until = keys.index(key) if key in keys else len(keys)
            due = [
                (k, record)
                for k, record in state.calls[:until]
                if record.status != "started" and k not in state.reached
            ]
            state.reached.update(k for k, _ in due)
        return due

    def _unreached(self, run: DurableRun, state: _TurnState) -> None:
        """A call an earlier attempt of the turn recorded and this one did not reach: a finished
        one the harness did not make again (a resent turn the model answered otherwise) stops a
        strict run; one that never finished meets the interrupted-tool policy. A Python tool that
        only reads, and a call that failed, left nothing to miss."""
        for key, record in state.calls:
            if key in state.reached or record.status == "failed":
                continue
            if record.status == "done":
                data = codec.loads(cast(bytes, record.payload), self._runtime)
                if data["risk"] == "read_only" and not data["procedure"]:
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

    def _replay_unit(self, run: DurableRun, key: str, record: Any) -> tuple[Any, dict[str, Any]]:
        data = codec.loads(cast(bytes, record.payload), self._runtime)
        self._named_calls.add(key)
        unit = run.unit_at(
            key,
            record.digest,
            record.label,
            reentrant=data["procedure"],
            failed=record.status == "failed",
        )
        return unit, data

    async def _replay_call(self, run: DurableRun, key: str, record: Any, turn: Any) -> None:
        """A call the turn finished in an earlier attempt, replayed: a Kedi procedure runs again
        with its units replaying, so its writes to the program are made again, up to where it
        failed if it did; a Python tool's record stands. It runs outside the turn's notes: it is
        not a call the harness makes."""
        call_unit, data = self._replay_unit(run, key, record)
        ran: list[bool] = []

        async def again() -> bytes:
            ran.append(True)
            token = _durability()._turn_notes.set(None)
            try:
                value = turn.call(data["tool"], data["arguments"], data["call_id"])
                if inspect.isawaitable(value):
                    value = await value
            except Exception:
                if not call_unit.failed or run.stopped is not None:
                    raise
                value = None  # it fails again, as recorded: its model read that
            finally:
                _durability()._turn_notes.reset(token)
            return codec.dumps({**data, "value": value}, self._runtime, what=call_unit.label)

        await run.arun(call_unit, again)
        if not ran:
            _durability()._admit_tool_attempts(data["attempts"])

    def _replay_call_sync(self, run: DurableRun, key: str, record: Any, turn: Any) -> None:
        call_unit, data = self._replay_unit(run, key, record)
        ran: list[bool] = []

        def again() -> bytes:
            ran.append(True)
            token = _durability()._turn_notes.set(None)
            try:
                value = turn.call(data["tool"], data["arguments"], data["call_id"])
            except Exception:
                if not call_unit.failed or run.stopped is not None:
                    raise
                value = None  # it fails again, as recorded: its model read that
            finally:
                _durability()._turn_notes.reset(token)
            return codec.dumps({**data, "value": value}, self._runtime, what=call_unit.label)

        run.run(call_unit, again)
        if not ran:
            _durability()._admit_tool_attempts(data["attempts"])

    def _turn_call_unit(self, run: DurableRun, call: Any) -> tuple[Any, dict[str, Any], Any]:
        """A call the harness makes inside a turn: named by its tool and arguments, and the first
        occurrence of them this attempt has not reached, so a call made again finds its record
        and calls made at once get keys of their own."""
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
        prefix = f"tool:{state.unit.key}>{digest[:16]}#"
        label = f"{call.adapter} turn's {_tool_label(call.tool, arguments)}"
        with state.lock:
            unreached = [
                (k, r) for k, r in state.calls if k.startswith(prefix) and k not in state.reached
            ]
            started = [k for k, r in unreached if r.status == "started"]
            done = [k for k, r in unreached if r.status == "done"]
            # After a call that failed, the harness that kept it makes a new one.
            taken = state.reached | (
                {k for k, r in unreached if r.status == "failed"} if call.notes.kept else set()
            )
            if call.notes.kept and started:
                # Codex and Claude make the call they were cut in again (seen live): this is it.
                key = started[0]
            else:
                if call.notes.kept and done:
                    self._ambiguous(run, label)
                n = 0
                while f"{prefix}{n}" in taken:
                    n += 1
                key = f"{prefix}{n}"
            state.reached.add(key)
            self._named_calls.add(key)
        unit = run.unit_at(
            key,
            digest,
            label,
            risk=call.risk,
            reentrant=call.procedure,
            site=_site(state.turn.frames),
        )
        record = {
            "tool": call.tool,
            "arguments": call.arguments,
            "call_id": call.call_id,
            "procedure": call.procedure,
            "risk": call.risk,
        }
        return unit, record, state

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
            "cannot tell which"
        )
        if run.divergence == "strict":
            raise run.stop(Divergence(message))
        print(f"kedi-durable: warning: {message}; taking it as the same call", file=sys.stderr)

    async def harness_tool(self, call: Any, run_call: Any) -> Any:
        """A Kedi tool a harness calls inside its turn: a unit inside the turn's. It is recorded
        when it ends, with its arguments, so the turn's replay can make its writes again: also
        when it fails, since the harness hands most errors to its model and goes on."""
        run = self._active()
        if run is None:
            return await run_call()
        live: list[Any] = []
        counted: list[Any] = []
        with _stopping(run):
            unit, record, state = self._turn_call_unit(run, call)
            if call.notes.kept:
                for key, earlier in self._kept_calls(state, unit.key):
                    await self._replay_call(run, key, earlier, state.turn)

            async def execute() -> bytes:
                with (
                    _stopping(run),
                    _restorable(run, unit),
                    self._unrecorded(run, unit.label, records=call.procedure),
                    _durability()._counting_tool_attempts() as attempts,
                ):
                    counted.append(attempts)
                    live.append(await run_call())
                    data = {**record, "value": live[0], "attempts": attempts[0]}
                    return codec.dumps(data, self._runtime, what=unit.label)

            def failure(_: Exception) -> bytes:
                data = {**record, "value": None, "attempts": counted[0][0]}
                return codec.dumps(data, self._runtime, what=unit.label)

            payload = await run.arun(unit, execute, failure=failure)
            return live[0] if live else self._replayed_call(payload)

    def harness_tool_sync(self, call: Any, run_call: Any) -> Any:
        run = self._active()
        if run is None:
            return run_call()
        live: list[Any] = []
        counted: list[Any] = []
        with _stopping(run):
            unit, record, state = self._turn_call_unit(run, call)
            if call.notes.kept:
                for key, earlier in self._kept_calls(state, unit.key):
                    self._replay_call_sync(run, key, earlier, state.turn)

            def execute() -> bytes:
                with (
                    _stopping(run),
                    _restorable(run, unit),
                    self._unrecorded(run, unit.label, records=call.procedure),
                    _durability()._counting_tool_attempts() as attempts,
                ):
                    counted.append(attempts)
                    live.append(run_call())
                    data = {**record, "value": live[0], "attempts": attempts[0]}
                    return codec.dumps(data, self._runtime, what=unit.label)

            def failure(_: Exception) -> bytes:
                data = {**record, "value": None, "attempts": counted[0][0]}
                return codec.dumps(data, self._runtime, what=unit.label)

            payload = run.run(unit, execute, failure=failure)
            return live[0] if live else self._replayed_call(payload)

    def _replayed_call(self, payload: bytes) -> Any:
        data = codec.loads(payload, self._runtime)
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
            site=_site(python.frames),
            effectful=True,
            batched=True,
        )
        runtime = python.runtime
        _settle_inputs(python)
        live: list[Any] = []

        def call() -> bytes:
            before = python.bindings()
            names = python.names() & before.keys()
            snapshots = {name: codec.snapshot(before[name], runtime) for name in names}
            inner: dict[int, tuple[Any, str]] = {}
            watch = prelude.Watch(runtime, python.names())
            token = _inner_changes.set(inner)
            try:
                with _restorable(run, unit), watch.running():
                    result = execute()
            finally:
                _inner_changes.reset(token)
            live.append(result)
            record = _python_record(before, snapshots, result, python.bindings(), runtime, inner)
            record["prelude"] = watch.record()
            _report_changes(record["changed"], record["changed_from"])
            return codec.dumps(record, runtime, what=unit.label)

        def failure(error: Exception) -> bytes:
            # The error itself, so a replay of the call around this raises it again. An error
            # pickle cannot carry is told by its absence.
            try:
                data = codec.dumps({"error": error}, runtime, what=unit.label)
                codec.loads(data, runtime)
            except Exception:  # noqa: BLE001 - an error class can take arguments it does not keep
                data = codec.dumps({"error": None}, runtime, what=unit.label)
            return data

        try:
            # Only inside another unit can a failure be read by a model, and the program go on.
            payload = run.run(unit, call, failure=failure if current_unit() is not None else None)
        except ReplayedFailure as ended:
            error = codec.loads(cast(bytes, ended.payload), runtime) if ended.payload else {}
            raise error.get("error") or ended from None
        if live:
            return live[0]
        record = codec.loads(payload, runtime)
        namespace = runtime._prelude_env
        prelude.wrote(namespace, record["prelude"])
        for name, (value, start) in record["prelude"].items():
            now = dict.get(namespace, name)
            if codec.state(now, runtime) != start:
                raise run.stop(
                    Divergence(
                        f"{unit.label} changed {name!r}, a value of the prelude, and on resume it "
                        "is not in the state it was changed from: a tool changed it, which no "
                        "record holds, or the prelude makes it differently now. The run stops "
                        "rather than go on with another value."
                    )
                )
            if not _change_in_place(now, value):
                dict.__setitem__(namespace, name, value)
        prelude.report(namespace, {name: start for name, (_, start) in record["prelude"].items()})
        current = python.bindings()
        for did, found in (("changed", "changed_from"), ("assigned", "rebound_from")):
            for name, expected in record[found].items():
                if name not in current or codec.state(current[name], runtime) != expected:
                    raise run.stop(
                        Divergence(
                            f"{unit.label} {did} {name!r}, and on resume {name!r} is not in the "
                            f"state it {did} it from: units that write one value replayed in "
                            "another order than they ran, or the value comes from something "
                            "that is not recorded (the prelude) and differs now. The run stops "
                            "rather than lose a write."
                        )
                    )
        # What the code changed in place is changed in place again, so whatever else holds the
        # object (an outer list holding a loop's value) sees it, as it did the first time.
        replaced = {
            name: value
            for name, value in record["changed"].items()
            if not _change_in_place(current.get(name), value)
        }
        _report_changes(
            {name: current[name] for name in record["changed"] if name not in replaced},
            record["changed_from"],
        )
        python.rebind(record["rebound"], replaced)
        if record["shared"] or record["result_alias"] is not None:
            current = python.bindings()
            python.rebind({name: current[held] for name, held in record["shared"].items()}, {})
            if record["result_alias"] is not None:
                return current[record["result_alias"]]
        return record["result"]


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


_inner_changes: ContextVar[dict[int, tuple[Any, str]] | None] = ContextVar(
    "kedi_durable_inner_changes", default=None
)
"""Objects that units inside a running Python unit changed in place, with the fingerprint of the
state they changed them from. The outer unit records the bindings that hold them: when it
replays, its inner units do not run."""


def _report_changes(changed: dict[str, Any], changed_from: dict[str, str]) -> None:
    outer = _inner_changes.get()
    if outer is None:
        return
    for name, value in changed.items():
        outer.setdefault(id(value), (value, changed_from[name]))


def _change_in_place(target: Any, value: Any) -> bool:
    """Give ``target`` the contents of ``value``, keeping its identity. False if it cannot."""
    if target is None or type(target) is not type(value):
        return False
    if isinstance(target, (list, bytearray)):
        target[:] = value
        return True
    if isinstance(target, (dict, set)):
        target.clear()
        target.update(value)
        return True
    try:
        state = vars(target)
    except TypeError:
        return False
    state.clear()
    state.update(vars(value))
    for name in ("__pydantic_fields_set__", "__pydantic_extra__", "__pydantic_private__"):
        if hasattr(value, name):
            object.__setattr__(target, name, getattr(value, name))
    return True


def _settle_inputs(python: Any) -> None:
    """Wait for the pending answers the code names before it starts. A crash while Python only
    waits then leaves no started marker, and a resume does not warn about, or ask before, running
    it. A failed answer is left for the code: it raises only if the code reads it. A run that
    stopped (a divergence) stops here too."""
    from kedi.promise import KediPromise, force

    bindings = python.bindings()
    for name in python.names() & bindings.keys():
        if isinstance(bindings[name], KediPromise):
            try:
                force(bindings[name])
            except Exception:  # noqa: BLE001, S110 - the code meets it again if it reads it
                pass


def _python_record(
    before: dict[str, Any],
    snapshots: dict[str, Any],
    result: Any,
    after: dict[str, Any],
    runtime: Any,
    inner: dict[int, tuple[Any, str]] | None = None,
) -> dict[str, Any]:
    """What one Python execution did to the program's bindings, and what it returned.

    - ``rebound``: bindings it assigned a new object, and ``rebound_from`` the fingerprint of
      what each held before, where that can be told.
    - ``shared``: bindings it assigned an object another binding already held (``b = a``),
      by that binding's name, so they stay one object on replay.
    - ``changed``: bindings it changed in place, with their new contents, and ``changed_from``
      the fingerprint of the state each was changed from. ``inner`` adds what units inside it
      (Python in a procedure it called) changed in place.
    - ``result`` or ``result_alias``: the value, or the binding that holds it.
    """
    rebound = {
        name: value
        for name, value in after.items()
        if name not in before or before[name] is not value
    }
    rebound_from: dict[str, str] = {}
    for name in rebound.keys() & before.keys():
        # A value the code changed in place before assigning over it is told by its snapshot; a
        # value it never named can only be told when it cannot change (it holds what it held).
        snap = snapshots.get(name)
        if isinstance(snap, bytes):
            rebound_from[name] = codec.fingerprint(snap)
        elif isinstance(before[name], codec.IMMUTABLE):
            rebound_from[name] = cast("str", codec.state(before[name], runtime))
    changed: dict[str, Any] = {}
    changed_from: dict[str, str] = {}
    for name, snap in snapshots.items():
        if name not in after or name in rebound or snap is codec.SKIP or snap is codec.OPAQUE:
            continue
        if codec.snapshot(after[name], runtime) != snap:
            changed[name] = after[name]
            changed_from[name] = codec.fingerprint(snap)
    for name, value in after.items():
        held = (inner or {}).get(id(value))
        if held is not None and held[0] is value and name not in rebound and name not in changed:
            changed[name] = value
            changed_from[name] = held[1]

    def holder(value: Any) -> str | None:
        if isinstance(value, codec.IMMUTABLE):
            return None
        return next(
            (name for name, held in after.items() if held is value and name not in rebound),
            None,
        )

    shared = {name: held for name, value in rebound.items() if (held := holder(value))}
    result_alias = holder(result)
    return {
        "rebound": {name: value for name, value in rebound.items() if name not in shared},
        "rebound_from": rebound_from,
        "shared": shared,
        "changed": changed,
        "changed_from": changed_from,
        "result": None if result_alias is not None else result,
        "result_alias": result_alias,
    }
