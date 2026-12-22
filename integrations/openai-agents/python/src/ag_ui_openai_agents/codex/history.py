"""Compares the client's conversation with the one the SDK session holds.

AG-UI clients send the whole conversation with every request, and it is the
one that counts. The runtime keeps its own, richer copy. While the client's
only grows, its new messages go to the stored session. Once the client edits,
removes or reorders messages, the stored session no longer matches, and a new
one is started from the client's version.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from ag_ui.core import Message, UserMessage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HistoryEntry:
    """A user or assistant message, without its text."""

    id: str
    digest: str


def entries(messages: Iterable[Message]) -> list[HistoryEntry]:
    """The user messages and the assistant's texts among ``messages``."""
    found = []
    for message in messages:
        if message.role == "user" or (
            message.role == "assistant"
            and message.content
            and getattr(message, "subagent_run_id", None) is None
        ):
            content = message.model_dump(mode="json", exclude_none=True)["content"]
            text = json.dumps([message.role, content], sort_keys=True)
            found.append(HistoryEntry(message.id, hashlib.sha256(text.encode()).hexdigest()))
    return found


def new_messages(
    known: Sequence[HistoryEntry], messages: Sequence[Message]
) -> list[UserMessage] | None:
    """The user messages that come after ``known``, or None if ``known`` was changed.

    An assistant message that is not known is not a change: it can be the
    partial answer of a run that failed. A request that shows no user or
    assistant message at all, such as a bare ``resume``, changes nothing.
    """
    shown = entries(messages)
    if not shown:
        return []
    known_ids = {entry.id for entry in known}
    if [entry for entry in shown if entry.id in known_ids] != list(known):
        return None
    last = max((i for i, entry in enumerate(shown) if entry.id in known_ids), default=-1)
    users = {message.id: message for message in messages if message.role == "user"}
    if any(entry.id in users and entry.id not in known_ids for entry in shown[: max(last, 0)]):
        return None
    return [users[entry.id] for entry in shown[last + 1 :] if entry.id in users]


def as_text(messages: Iterable[Message]) -> list[str]:
    """A conversation as lines for the model, including its tool calls."""
    lines: list[str] = []
    names: dict[str, str] = {}
    for message in messages:
        if message.role in ("user", "assistant") and message.content:
            lines.append(f"{message.role.capitalize()}: {message_text(message.content)}")
        for call in getattr(message, "tool_calls", None) or []:
            names[call.id] = call.function.name
            lines.append(f"Tool call: {call.function.name}({call.function.arguments})")
        if message.role == "tool":
            name = names.get(message.tool_call_id, "tool")
            lines.append(f"Result of {name}: {message_text(message.content)}")
    return lines


def message_text(content: Any) -> str:
    """Message content as text. The model is told about parts that are left out."""
    if isinstance(content, str):
        return content
    parts = []
    for part in content or []:
        if part.type == "text":
            parts.append(part.text)
        else:
            logger.warning("Leaving out %s input: this agent takes text only", part.type)
            parts.append(f"[The user attached {part.type} content, which you cannot see.]")
    return "\n".join(parts)
