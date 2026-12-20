"""The adapter hooks: a Pydantic AI capability and a LangChain middleware.

Each hook turns a model request or a tool call into a unit of the active durable run. With no
active run, a hook passes the call through unchanged. Values cross the journal as JSON text,
through Kedi-owned codecs, never pickle.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import TypeAdapter
from pydantic_ai.capabilities.abstract import AbstractCapability
from pydantic_ai.messages import ModelResponse
from pydantic_core import to_jsonable_python

from .engine import DurableError, DurableRun
from .naming import canonical_langchain_messages, canonical_pydantic_messages, digest_of

_RESPONSE = TypeAdapter(ModelResponse)


def _tool_label(name: str, args: Any) -> str:
    text = json.dumps(to_jsonable_python(args), sort_keys=True, ensure_ascii=False)
    if len(text) > 160:
        text = text[:159] + "…"
    return f"tool {name}({text})"


@dataclass
class DurableCapability(AbstractCapability[Any]):
    """Pydantic AI hook. ``active`` returns the durable run in force, or None."""

    active: Callable[[], DurableRun | None]

    async def wrap_model_request(self, ctx: Any, *, request_context: Any, handler: Any) -> Any:
        run = self.active()
        if run is None:
            return await handler(request_context)
        request = {
            "messages": canonical_pydantic_messages(to_jsonable_python(request_context.messages)),
            "parameters": to_jsonable_python(request_context.model_request_parameters),
        }
        unit = run.name("model", digest_of(request), "a model request")

        async def call() -> str:
            return _RESPONSE.dump_json(await handler(request_context)).decode()

        return _RESPONSE.validate_json(await run.arun(unit, call))

    async def wrap_tool_execute(
        self, ctx: Any, *, call: Any, tool_def: Any, args: Any, handler: Any
    ) -> Any:
        run = self.active()
        if run is None:
            return await handler(args)
        jargs = to_jsonable_python(args)
        unit = run.name(
            "tool",
            digest_of({"tool": tool_def.name, "args": jargs}),
            _tool_label(tool_def.name, jargs),
            call_id=getattr(call, "tool_call_id", None),
        )

        async def execute() -> str:
            return json.dumps(to_jsonable_python(await handler(args)), ensure_ascii=False)

        return json.loads(await run.arun(unit, execute))


def streamed_refusal() -> DurableError:
    return DurableError(
        "a streamed model request (Stream[...], a shown stream) is not durable yet; "
        "run the program without durability, or read the answer whole"
    )


def wrap_pydantic_direct(original: Any, active: Callable[[], DurableRun | None]) -> Any:
    """Direct mode (no agent run): Kedi's ``direct._request`` for Pydantic AI models."""

    async def _request(model: Any, messages: Any, settings: Any, parameters: Any, stream: Any, instrument: Any) -> Any:
        run = active()
        if run is None:
            return await original(model, messages, settings, parameters, stream, instrument)
        if stream is not None:
            raise streamed_refusal()
        request = {
            "messages": canonical_pydantic_messages(to_jsonable_python(messages)),
            "settings": to_jsonable_python(settings),
            "parameters": to_jsonable_python(parameters),
        }
        unit = run.name("model", digest_of(request), "a model request")

        async def call() -> str:
            response = await original(model, messages, settings, parameters, stream, instrument)
            return _RESPONSE.dump_json(response).decode()

        return _RESPONSE.validate_json(await run.arun(unit, call))

    return _request


def wrap_langchain_direct(original: Any, active: Callable[[], DurableRun | None]) -> Any:
    """Direct mode (no agent run): Kedi's ``direct._request`` for LangChain chat models."""
    from langchain_core.messages import convert_to_messages, messages_from_dict, messages_to_dict

    async def _request(chat: Any, runnable: Any, messages: Any, *, structured: bool, stream: Any) -> Any:
        run = active()
        if run is None:
            return await original(chat, runnable, messages, structured=structured, stream=stream)
        if stream is not None:
            raise streamed_refusal()
        request = {
            "messages": canonical_langchain_messages(messages_to_dict(convert_to_messages(messages))),
            "structured": structured,
        }
        unit = run.name("model", digest_of(request), "a model request")

        async def call() -> str:
            raw, parsed = await original(chat, runnable, messages, structured=structured, stream=stream)
            return json.dumps(
                {"raw": messages_to_dict([raw])[0], "parsed": to_jsonable_python(parsed)},
                ensure_ascii=False,
            )

        record = json.loads(await run.arun(unit, call))
        return messages_from_dict([record["raw"]])[0], record["parsed"]

    return _request


def langchain_middleware(active: Callable[[], DurableRun | None]) -> Any:
    """LangChain hook, built lazily so the package imports without LangChain installed."""
    from langchain.agents.middleware import AgentMiddleware
    from langchain.agents.middleware.types import ModelResponse as LCResponse
    from langchain_core.messages import messages_from_dict, messages_to_dict

    def request_digest(request: Any) -> str:
        return digest_of(
            {
                "messages": canonical_langchain_messages(messages_to_dict(request.messages)),
                "system": str(getattr(request, "system_prompt", "") or ""),
                "tools": sorted(getattr(t, "name", str(t)) for t in (request.tools or [])),
            }
        )

    def encode(response: Any) -> str:
        return json.dumps(
            {
                "result": messages_to_dict(response.result),
                "structured": to_jsonable_python(response.structured_response),
            },
            ensure_ascii=False,
        )

    def decode(text: str, request: Any) -> Any:
        record = json.loads(text)
        structured = record["structured"]
        schema = getattr(getattr(request, "response_format", None), "schema", None)
        if structured is not None and isinstance(schema, type) and hasattr(schema, "model_validate"):
            structured = schema.model_validate(structured)
        return LCResponse(result=messages_from_dict(record["result"]), structured_response=structured)

    def tool_unit(run: DurableRun, request: Any) -> Any:
        tool_call = request.tool_call
        args = tool_call.get("args", {})
        return run.name(
            "tool",
            digest_of({"tool": tool_call["name"], "args": to_jsonable_python(args)}),
            _tool_label(tool_call["name"], args),
            call_id=tool_call.get("id"),
        )

    def encode_tool(message: Any) -> str:
        return json.dumps(messages_to_dict([message]), ensure_ascii=False)

    def decode_tool(text: str) -> Any:
        return messages_from_dict(json.loads(text))[0]

    class DurableMiddleware(AgentMiddleware):
        def wrap_model_call(self, request: Any, handler: Any) -> Any:
            run = active()
            if run is None:
                return handler(request)
            unit = run.name("model", request_digest(request), "a model request")
            return decode(run.run(unit, lambda: encode(handler(request))), request)

        async def awrap_model_call(self, request: Any, handler: Any) -> Any:
            run = active()
            if run is None:
                return await handler(request)
            unit = run.name("model", request_digest(request), "a model request")

            async def call() -> str:
                return encode(await handler(request))

            return decode(await run.arun(unit, call), request)

        def wrap_tool_call(self, request: Any, handler: Any) -> Any:
            run = active()
            if run is None:
                return handler(request)
            unit = tool_unit(run, request)
            return decode_tool(run.run(unit, lambda: encode_tool(handler(request))))

        async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
            run = active()
            if run is None:
                return await handler(request)
            unit = tool_unit(run, request)

            async def call() -> str:
                return encode_tool(await handler(request))

            return decode_tool(await run.arun(unit, call))

    return DurableMiddleware()
