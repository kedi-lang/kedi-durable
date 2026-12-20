"""The durability hook Kedi calls (``kedi._durability``), and the codecs it uses.

Kedi hands every model request and tool call to :class:`DurableHook`, in direct and agent mode,
on Pydantic AI and LangChain, with the trace frames of the Kedi statement that made it and, for
a tool, its declared risk. The hook turns each one into a unit of the active durable run. With no
active run, it sends the call unchanged. Values cross the journal as JSON text through these
codecs, never pickle.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from pydantic import TypeAdapter
from pydantic_ai.messages import ModelResponse
from pydantic_core import to_jsonable_python

from .engine import DurableError, DurableRun
from .naming import call_path, canonical_langchain_messages, canonical_pydantic_messages, digest_of

_RESPONSE = TypeAdapter(ModelResponse)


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


# Model request codecs: (digest of the request, encode a response, decode a response) -------


def _pydantic_digest(payload: dict[str, Any], *, with_settings: bool) -> str:
    request = {
        "messages": canonical_pydantic_messages(to_jsonable_python(payload["messages"])),
        "parameters": to_jsonable_python(payload["parameters"]),
    }
    if with_settings:
        request["settings"] = to_jsonable_python(payload["settings"])
    return digest_of(request)


def _pydantic_encode(response: Any) -> str:
    return _RESPONSE.dump_json(response).decode()


def _pydantic_decode(text: str, payload: dict[str, Any]) -> Any:
    return _RESPONSE.validate_json(text)


def _langchain_agent_digest(payload: dict[str, Any]) -> str:
    from langchain_core.messages import messages_to_dict

    request = payload["request"]
    return digest_of(
        {
            "messages": canonical_langchain_messages(messages_to_dict(request.messages)),
            "system": str(getattr(request, "system_prompt", "") or ""),
            "tools": sorted(getattr(t, "name", str(t)) for t in (request.tools or [])),
        }
    )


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


def _langchain_direct_digest(payload: dict[str, Any]) -> str:
    from langchain_core.messages import convert_to_messages, messages_to_dict

    return digest_of(
        {
            "messages": canonical_langchain_messages(
                messages_to_dict(convert_to_messages(payload["messages"]))
            ),
            "structured": payload["structured"],
        }
    )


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


_MODEL_CODECS: dict[tuple[str, str], tuple[Callable[..., str], Callable[[Any], str], Callable[..., Any]]] = {
    ("pydantic", "agent"): (
        lambda p: _pydantic_digest(p, with_settings=False),
        _pydantic_encode,
        _pydantic_decode,
    ),
    ("pydantic", "direct"): (
        lambda p: _pydantic_digest(p, with_settings=True),
        _pydantic_encode,
        _pydantic_decode,
    ),
    ("langchain", "agent"): (_langchain_agent_digest, _langchain_agent_encode, _langchain_agent_decode),
    ("langchain", "direct"): (
        _langchain_direct_digest,
        _langchain_direct_encode,
        _langchain_direct_decode,
    ),
}


# Tool result codecs ----------------------------------------------------------------------


def _tool_encode(call: Any, result: Any) -> str:
    # An agent's LangChain tool returns a ToolMessage; a Pydantic AI tool, its JSON-able value.
    if call.adapter == "langchain":
        from langchain_core.messages import messages_to_dict

        return json.dumps(messages_to_dict([result]), ensure_ascii=False)
    return json.dumps(to_jsonable_python(result), ensure_ascii=False)


def _tool_decode(call: Any, text: str) -> Any:
    if call.adapter == "langchain":
        from langchain_core.messages import messages_from_dict

        return messages_from_dict(json.loads(text))[0]
    return json.loads(text)


def _site(frames: Any) -> str:
    site = call_path(frames)
    if not site:
        raise DurableError(
            "a request arrived with no Kedi call path, so it cannot be named for resume; "
            "durable runs cover requests made while a program runs"
        )
    return site


class DurableHook:
    """What Kedi calls for each request and tool call (``kedi._durability._Hook``)."""

    def __init__(self, active: Callable[[], DurableRun | None]) -> None:
        self._active = active

    def run_started(self, runtime: Any) -> None:
        pass

    def run_finished(self, runtime: Any, error: BaseException | None) -> None:
        pass

    def _model_unit(self, run: DurableRun, request: Any) -> tuple[Any, Any]:
        if request.streamed:
            raise streamed_refusal()
        if request.mode == "decision":
            raise DurableError(
                "a decision model's request (decide) is not durable yet; "
                "run the program without durability"
            )
        digest, encode, decode = _MODEL_CODECS[(request.adapter, request.mode)]
        unit = run.name(
            "model", digest(request.payload), "a model request", site=_site(request.frames)
        )
        return unit, (encode, decode)

    async def model_request(self, request: Any, send: Any) -> Any:
        run = self._active()
        if run is None:
            return await send()
        unit, (encode, decode) = self._model_unit(run, request)

        async def call() -> str:
            return encode(await send())

        return decode(await run.arun(unit, call), request.payload)

    def model_request_sync(self, request: Any, send: Any) -> Any:
        run = self._active()
        if run is None:
            return send()
        unit, (encode, decode) = self._model_unit(run, request)
        return decode(run.run(unit, lambda: encode(send())), request.payload)

    def _tool_unit(self, run: DurableRun, call: Any) -> Any:
        if call.mode == "direct":
            raise DurableError(
                f"the direct-mode @ call to {call.name} is not durable yet: its result would "
                "replay without its type; run the program without durability"
            )
        args = to_jsonable_python(call.args)
        return run.name(
            "tool",
            digest_of({"tool": call.name, "args": args}),
            _tool_label(call.name, args),
            call_id=call.call_id,
            site=_site(call.frames),
            risk=call.risk,
        )

    async def tool_call(self, call: Any, send: Any) -> Any:
        run = self._active()
        if run is None:
            return await send()
        unit = self._tool_unit(run, call)

        async def execute() -> str:
            return _tool_encode(call, await send())

        return _tool_decode(call, await run.arun(unit, execute))

    def tool_call_sync(self, call: Any, send: Any) -> Any:
        run = self._active()
        if run is None:
            return send()
        unit = self._tool_unit(run, call)
        return _tool_decode(call, run.run(unit, lambda: _tool_encode(call, send())))
