"""How a durable run names its units, and the canonical form its digests are taken over.

A unit's key comes from Kedi's call path: the trace frames of the Kedi statement that made the
request, with the names of the statements (:mod:`kedi_durable.sites`). Two sites that send
byte-identical requests still get different keys, and a resumed run finds each recorded unit however
the units are ordered.

The digest of a unit is a hash of its request in canonical form. A resumed unit whose digest
differs from the recorded one is a different request, and in strict mode that stops the run.
Volatile fields (timestamps, run ids, usage) are dropped by their position in each adapter's
message schema, never by name at any depth: a tool argument named ``id`` or ``usage`` is part of
the request.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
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


def call_path(frames: Iterable[Any], name: Callable[[Any], str]) -> str:
    """Kedi's call path from its trace frames: kind, procedure, label, and what ``name`` calls the
    place of the statement (its span, or None)."""
    parts = []
    for frame in frames:
        procedure = getattr(frame, "procedure_name", None) or ""
        place = name(getattr(frame, "span", None))
        parts.append(f"{frame.kind}:{procedure}:{frame.label}@{place}")
    return ">".join(parts)


INSIDE = ">>"
"""A unit inside another is keyed "<kind>:<the other's key>>><its own call path>". (A call path is
written with a single ``>``.)"""


def within(key: str, outer: str) -> bool:
    """Whether the unit ``key`` runs inside the unit ``outer``, at any depth."""
    return f":{outer}{INSIDE}" in key


def around(key: str) -> list[str]:
    """The keys of the units that ``key`` runs inside of, the outermost first."""
    first, *rest = key.split(INSIDE)
    *kinds, first = first.split(":", len(rest) + 1)  # its own, and theirs from the innermost on
    sites = [first, *rest]
    return [
        f"{':'.join(kinds[-count:])}:{INSIDE.join(sites[:count])}" for count in range(1, len(sites))
    ]
