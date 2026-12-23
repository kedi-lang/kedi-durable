"""How a durable run names its units, and the canonical form its digests are taken over.

A unit's key comes from Kedi's call path: the trace frames of the Kedi statement that made the
request, with their source offsets. Two sites that send byte-identical requests still get
different keys, and a resumed run finds each recorded unit however the units are ordered.

The digest of a unit is a hash of its request in canonical form. A resumed unit whose digest
differs from the recorded one is a different request, and in strict mode that stops the run.
Volatile fields (timestamps, run ids, usage) are dropped by their position in each adapter's
message schema, never by name at any depth: a tool argument named ``id`` or ``usage`` is part of
the request.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from typing import Any

# Pydantic AI 2.81 message schema: fields that change between two sends of the same request.
_PYDANTIC_REQUEST_MESSAGE_DROP = frozenset(
    {"timestamp", "run_id", "conversation_id", "metadata", "state"}
)
_PYDANTIC_RESPONSE_MESSAGE_KEEP = frozenset({"parts", "kind"})
_PYDANTIC_REQUEST_PART_DROP = frozenset({"timestamp"})

# LangChain message dicts (messages_to_dict): {"type": ..., "data": {...}}.
_LANGCHAIN_DATA_DROP = frozenset({"id", "response_metadata", "usage_metadata"})


def digest_of(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:24]


def canonical_pydantic_messages(messages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pydantic AI messages (as JSON-able dicts) without the fields that differ between sends."""
    out: list[dict[str, Any]] = []
    for message in messages:
        if message.get("kind") == "response":
            out.append({k: v for k, v in message.items() if k in _PYDANTIC_RESPONSE_MESSAGE_KEEP})
            continue
        kept = {k: v for k, v in message.items() if k not in _PYDANTIC_REQUEST_MESSAGE_DROP}
        kept["parts"] = [
            {k: v for k, v in part.items() if k not in _PYDANTIC_REQUEST_PART_DROP}
            for part in message.get("parts", ())
        ]
        out.append(kept)
    return out


def canonical_langchain_messages(messages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """LangChain message dicts without the fields that differ between sends."""
    out: list[dict[str, Any]] = []
    for message in messages:
        data = message.get("data", {})
        out.append(
            {
                "type": message.get("type"),
                "data": {k: v for k, v in data.items() if k not in _LANGCHAIN_DATA_DROP},
            }
        )
    return out


def call_path(frames: Iterable[Any]) -> str:
    """Kedi's call path from its trace frames: kind, procedure, label and source offset."""
    parts = []
    for frame in frames:
        span = getattr(frame, "span", None)
        offset = span.start_byte if span is not None else ""
        procedure = getattr(frame, "procedure_name", None) or ""
        parts.append(f"{frame.kind}:{procedure}:{frame.label}@{offset}")
    return ">".join(parts)


def within(key: str, outer: str) -> bool:
    """Whether the unit ``key`` ran inside the unit ``outer``, at any depth: a unit inside another
    is keyed "<kind>:<outer key>><its own call path>"."""
    return f":{outer}>" in key


_KINDS = frozenset({"approval", "hook", "model", "python", "tool", "turn"})
"""The kinds of units."""


def around(key: str) -> list[str]:
    """The keys of the units that ``key`` can have run inside of, the outermost first: those that
    :func:`within` finds, if they are units. (A call path is written with the same ``>``.) A key
    begins with the kinds of all of them."""
    found: list[list[str]] = []
    kind, _, site = key.partition(":")
    while kind in _KINDS:
        found.append([site[:index] for index, char in enumerate(site) if char == ">"])
        kind, _, site = site.partition(":")
    return [outer for level in reversed(found) for outer in level]
