"""Codex runtime events to AG-UI events."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass, field
from typing import Any

from openai_agents.codex import (
    CommandExecutionItem,
    CommandOutputDelta,
    ContextCompactionItem,
    FileChangeItem,
    GuardianAssessment,
    ItemCompleted,
    ItemStarted,
    MessageItem,
    PlanItem,
    ReasoningItem,
    ReasoningSummaryDelta,
    ResponseCompleted,
    RunResult,
    RunRetrying,
    RunWarning,
    TextDelta,
    ToolArgumentsDelta,
    ToolCallItem,
    ToolCallOutputItem,
    ToolInvocation,
    UnknownItem,
    WebSearchItem,
)
from openai_agents.codex import TokenUsage as SDKTokenUsage

from ag_ui.core import (
    ActivityDeltaEvent,
    ActivitySnapshotEvent,
    BaseEvent,
    CustomEvent,
    Message,
    ReasoningEndEvent,
    ReasoningMessageContentEvent,
    ReasoningMessageEndEvent,
    ReasoningMessageStartEvent,
    ReasoningStartEvent,
    SubagentErrorEvent,
    SubagentFinishedEvent,
    SubagentFinishedSuccessOutcome,
    SubagentFinishedSuspendedOutcome,
    SubagentStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    TokenUsage,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
)

from ..engine.helpers import new_message_id, new_reasoning_id, new_tool_call_id, to_string
from ._sdk import SUBAGENT_WORK_TOOL, subagent_activity
from .transcript import Transcript

logger = logging.getLogger(__name__)

HIDDEN = "[Output not shown]"
"""Result of a runtime tool, such as a command, while ``activities`` is off."""

CallKey = tuple[str | None, str]
"""Identifies a tool call: the subagent's SDK thread id (None for the main
agent) and the call id, which is only unique within a thread."""


@dataclass(frozen=True)
class ToolStarted:
    """A Python tool is about to run."""

    key: CallKey
    call: ToolInvocation


@dataclass(frozen=True)
class ToolEnded:
    """A Python tool returned."""

    key: CallKey
    output: str


@dataclass
class _Text:
    message_id: str | None = None  # None until there is text to show.
    text: str = ""
    open: bool = False


@dataclass
class _Reasoning:
    span_id: str
    open: bool = False
    parts: dict[int, str] = field(default_factory=dict)
    message_ids: dict[int, str] = field(default_factory=dict)
    open_part: int | None = None


@dataclass
class _Subagent:
    name: str
    parent_call_id: str | None  # The AG-UI id of the call that gave it work.
    invocation: int = 0
    running: bool = False


@dataclass
class _StreamedCall:
    """A call whose arguments are still arriving."""

    request_id: str
    call_id: str
    agui_id: str
    name: str
    arguments: str = ""
    open: bool = False


class CodexEventTranslator:
    """Translates one runtime turn, which can span several AG-UI runs.

    Every method returns the AG-UI events to send, in order. ``begin_run``
    starts an AG-UI run and ``close`` ends it, closing whatever is open.
    """

    def __init__(
        self,
        *,
        model: str | None,
        subagent_events: bool = False,
        activities: bool = True,
        hidden_tools: Set[str] = frozenset(),
    ) -> None:
        self._model = model
        self._subagent_events = subagent_events
        self._activities = activities
        self._hidden_tools = hidden_tools
        self._out: list[BaseEvent] = []
        self._transcript = Transcript()
        self._texts: dict[str, _Text] = {}
        self._reasoning: dict[str, _Reasoning] = {}
        self._streamed_calls: dict[str, _StreamedCall] = {}
        self._calls: dict[CallKey, str] = {}
        self._call_names: dict[CallKey, str] = {}
        self._used_call_ids: set[str] = set()
        self._answered: set[CallKey] = set()
        self._commands: set[str] = set()
        self._subagents: dict[str, _Subagent] = {}
        self._showed_text = False
        self._responses: list[SDKTokenUsage] = []
        self._subagent_usage: list[SDKTokenUsage] = []

    # ── Run boundaries ───────────────────────────────────────────────────

    def begin_run(self, messages: Iterable[Message]) -> list[BaseEvent]:
        """Start an AG-UI run. Subagents still working are announced again."""
        messages = list(messages)
        self._transcript = Transcript(messages)
        for message in messages:
            # A provider can repeat a call id later in the conversation. The
            # new call needs an id of its own, or an old result would answer it.
            self._used_call_ids.update(
                call.id for call in getattr(message, "tool_calls", None) or []
            )
        self._responses = []
        self._subagent_usage = []
        for thread_id, subagent in self._subagents.items():
            if subagent.running:
                self._announce(thread_id, subagent)
        return self._take()

    def begin_turn(self) -> None:
        """Start another runtime turn within the same AG-UI run.

        Subagents stay known: they can be given more work, and their AG-UI
        ids must not repeat within a run.
        """
        self._calls.clear()
        self._call_names.clear()
        self._answered.clear()
        self._commands.clear()
        self._showed_text = False

    def close(
        self,
        *,
        interrupt_ids: Mapping[str | None, list[str]] | None = None,
        failed: bool = False,
    ) -> list[BaseEvent]:
        """End an AG-UI run: close everything that is open.

        Args:
            interrupt_ids: Set when the turn goes on in a later run: the open
                interrupts by subagent thread id. Working subagents are then
                suspended rather than finished.
            failed: The turn failed, and its subagents with it.
        """
        for text in self._texts.values():
            self._close_text(text)
        for reasoning in self._reasoning.values():
            self._close_reasoning(reasoning)
        for streamed in self._streamed_calls.values():
            self._close_streamed(streamed)
        if interrupt_ids is None:
            self._texts.clear()
            self._reasoning.clear()
            self._streamed_calls.clear()
        # Otherwise the items go on in the next run, under the same ids.
        for thread_id, subagent in reversed(self._subagents.items()):
            if not subagent.running:
                continue
            run_id = self._subagent_run_id(thread_id)
            if interrupt_ids is not None:
                waiting = interrupt_ids.get(thread_id)
                self._emit(
                    SubagentFinishedEvent(
                        subagent_run_id=run_id,
                        outcome=SubagentFinishedSuspendedOutcome(interrupt_ids=waiting),
                    )
                )
                continue
            subagent.running = False
            if failed:
                self._emit(SubagentErrorEvent(subagent_run_id=run_id, message="The run failed"))
            else:
                # The runtime does not report how this subagent ended.
                self._emit(SubagentFinishedEvent(subagent_run_id=run_id))
        self._out += self._transcript.snapshot()
        return self._take()

    def usage(self) -> list[TokenUsage] | None:
        """Tokens used by this AG-UI run, or None if the provider reported none."""
        entries = [_usage(tokens, self._model) for tokens in self._responses]
        # Subagents can use other models, and the runtime does not say which.
        entries += [_usage(tokens, None) for tokens in self._subagent_usage]
        if not entries:
            return None
        merged: dict[str | None, TokenUsage] = {}
        for entry in entries:
            total = merged.setdefault(entry.model, entry)
            if total is not entry:
                for name in _COUNTS:
                    setattr(total, name, getattr(total, name) + getattr(entry, name))
        return list(merged.values())

    # ── Runtime events ───────────────────────────────────────────────────

    def feed(self, event: Any) -> list[BaseEvent]:
        """Translate one event from the stream or from the run hooks."""
        if isinstance(event, TextDelta):
            self._text_delta(event.item_id, event.delta)
        elif isinstance(event, ReasoningSummaryDelta):
            self._reasoning_delta(event.item_id, event.summary_index, event.delta)
        elif isinstance(event, ToolArgumentsDelta):
            self._arguments_delta(event)
        elif isinstance(event, ItemStarted):
            self._item_started(event.item)
        elif isinstance(event, ItemCompleted):
            self._item_completed(event.item)
        elif isinstance(event, CommandOutputDelta):
            self._command_output(event)
        elif isinstance(event, ResponseCompleted):
            if event.response.tokens is not None:
                self._responses.append(event.response.tokens)
        elif isinstance(event, ToolStarted):
            if event.key[0] is not None and self._subagent_events:
                self.show_call(event.key, event.call.name, event.call.arguments)
        elif isinstance(event, ToolEnded):
            # The main agent's results arrive as items.
            if event.key[0] is not None and event.key in self._calls:
                self.show_result(event.key, event.output)
        elif isinstance(event, RunRetrying):
            self._retrying(event)
        elif isinstance(event, GuardianAssessment):
            self._guardian(event)
        elif isinstance(event, RunWarning):
            logger.warning("Codex runtime: %s", event.message)
        elif isinstance(event, RunResult):
            self._result(event)
        return self._take()

    def show_call(self, key: CallKey, name: str, arguments: Any) -> str:
        """Emit a complete tool call unless it is already shown. Returns its AG-UI id.

        The events go out with the next ``feed``, ``close`` or ``take``.
        """
        if key in self._calls:
            return self._calls[key]
        agui_id = self._new_call_id(key, name)
        owner = self._owner(key[0])
        self._emit(
            ToolCallStartEvent(tool_call_id=agui_id, tool_call_name=name, subagent_run_id=owner)
        )
        self._emit(
            ToolCallArgsEvent(
                tool_call_id=agui_id, delta=arguments_json(arguments), subagent_run_id=owner
            )
        )
        self._emit(ToolCallEndEvent(tool_call_id=agui_id, subagent_run_id=owner))
        return agui_id

    def show_result(self, key: CallKey, output: Any) -> None:
        """Emit a tool result once per call."""
        if key in self._answered:
            return
        self._answered.add(key)
        self._emit(
            ToolCallResultEvent(
                message_id=new_message_id(),
                tool_call_id=self._calls.get(key, key[1]),
                content=output_text(output),
                role="tool",
                subagent_run_id=self._owner(key[0]),
            )
        )

    def mark_answered(self, key: CallKey) -> None:
        """The client already has this call's result: do not send it back."""
        self._answered.add(key)

    def call_order(self, key: CallKey) -> int:
        """Where a shown call stands among the turn's calls."""
        return list(self._calls).index(key)

    def adopt_call(self, call_id: str, messages: Iterable[Message]) -> None:
        """Find a main-agent call from an earlier run in the client's history.

        If it is there, it is not sent again.
        """
        for message in messages:
            for call in getattr(message, "tool_calls", None) or []:
                base, _, attempt = call.id.rpartition(":")
                if call.id == call_id or (base == call_id and attempt.isdigit()):
                    self._calls[None, call_id] = call.id  # The latest one wins.

    def subagent_run_id(self, thread_id: str | None) -> str | None:
        """The AG-UI id of a running subagent, or None if it is not shown."""
        if thread_id not in self._subagents:
            return None
        return self._subagent_run_id(thread_id)

    @property
    def messages(self) -> list[Message]:
        """The conversation as the client has it after the events so far."""
        return self._transcript.messages

    def take(self) -> list[BaseEvent]:
        """Events queued by ``show_call`` and ``show_result``."""
        return self._take()

    # ── Items ────────────────────────────────────────────────────────────

    def _item_started(self, item: Any) -> None:
        if isinstance(item, MessageItem) and item.role == "assistant" and item.id:
            if item.id in self._texts:
                self._discard_text(item.id)  # A silent reconnect restarted it.
            self._texts[item.id] = _Text()
            self._text_delta(item.id, item.text)
        elif isinstance(item, UnknownItem):
            self._subagent_activity(item.raw)
        else:
            self._activity(item, completed=False)

    def _item_completed(self, item: Any) -> None:
        if isinstance(item, (MessageItem, PlanItem)):
            if getattr(item, "role", "assistant") == "assistant":
                self._complete_text(item.id or new_message_id(), item.text)
        elif isinstance(item, ReasoningItem):
            self._complete_reasoning(item)
        elif isinstance(item, ToolCallItem):
            self._complete_call(item)
        elif isinstance(item, ToolCallOutputItem):
            if item.call_id is not None:
                key = (None, item.call_id)
                hidden = self._call_names.get(key) in self._hidden_tools
                self.show_result(key, HIDDEN if hidden else item.output)
        elif isinstance(item, UnknownItem):
            self._subagent_activity(item.raw)
        else:
            self._activity(item, completed=True)

    # Text

    def _text_delta(self, item_id: str, delta: str) -> None:
        if not delta:
            return
        text = self._texts.setdefault(item_id, _Text())
        if text.message_id is None:
            text.message_id = new_message_id()
        if not text.open:
            text.open = True
            self._emit(TextMessageStartEvent(message_id=text.message_id, role="assistant"))
        text.text += delta
        self._showed_text = True
        self._emit(TextMessageContentEvent(message_id=text.message_id, delta=delta))

    def _complete_text(self, item_id: str, full: str) -> None:
        shown = self._texts.get(item_id, _Text()).text
        if not full.startswith(shown):
            self._discard_text(item_id)
            shown = ""
        self._text_delta(item_id, full[len(shown) :])
        self._end_text(item_id)

    def _end_text(self, item_id: str) -> str | None:
        text = self._texts.pop(item_id, None)
        if text is None:
            return None
        self._close_text(text)
        return text.message_id

    def _discard_text(self, item_id: str) -> None:
        if (message_id := self._end_text(item_id)) is not None:
            self._transcript.discard(message_id)

    def _close_text(self, text: _Text) -> None:
        if text.open and text.message_id is not None:
            text.open = False
            self._emit(TextMessageEndEvent(message_id=text.message_id))

    # Reasoning summaries

    def _reasoning_delta(self, item_id: str, index: int, delta: str) -> None:
        if not delta:
            return
        reasoning = self._reasoning.get(item_id)
        if reasoning is None:
            reasoning = self._reasoning[item_id] = _Reasoning(new_reasoning_id())
        if not reasoning.open:
            reasoning.open = True
            self._emit(ReasoningStartEvent(message_id=reasoning.span_id))
        message_id = reasoning.message_ids.setdefault(index, new_reasoning_id())
        if reasoning.open_part != index:
            self._end_reasoning_part(reasoning)
            reasoning.open_part = index
            self._emit(ReasoningMessageStartEvent(message_id=message_id, role="reasoning"))
        reasoning.parts[index] = reasoning.parts.get(index, "") + delta
        self._emit(ReasoningMessageContentEvent(message_id=message_id, delta=delta))

    def _complete_reasoning(self, item: ReasoningItem) -> None:
        item_id = item.id or new_reasoning_id()
        reasoning = self._reasoning.get(item_id)
        shown = reasoning.parts if reasoning is not None else {}
        for index, full in enumerate(item.summary):
            part = shown.get(index, "")
            if full.startswith(part):
                self._reasoning_delta(item_id, index, full[len(part) :])
        self._end_reasoning(item_id)

    def _end_reasoning_part(self, reasoning: _Reasoning) -> None:
        if reasoning.open_part is not None:
            message_id = reasoning.message_ids[reasoning.open_part]
            self._emit(ReasoningMessageEndEvent(message_id=message_id))
            reasoning.open_part = None

    def _close_reasoning(self, reasoning: _Reasoning) -> None:
        if reasoning.open:
            self._end_reasoning_part(reasoning)
            reasoning.open = False
            self._emit(ReasoningEndEvent(message_id=reasoning.span_id))

    def _end_reasoning(self, item_id: str) -> list[str]:
        reasoning = self._reasoning.pop(item_id, None)
        if reasoning is None:
            return []
        self._close_reasoning(reasoning)
        return list(reasoning.message_ids.values())

    # Tool calls

    def _arguments_delta(self, event: ToolArgumentsDelta) -> None:
        if event.name in self._hidden_tools:
            return
        key = (None, event.call_id)
        streamed = self._streamed_calls.get(event.call_id)
        if streamed is not None and streamed.request_id != event.request_id:
            self._discard_call(streamed)
            streamed = None
        if streamed is None:
            if key in self._calls:
                return  # The completed call overtook its fragments.
            streamed = _StreamedCall(
                event.request_id, event.call_id, self._new_call_id(key, event.name), event.name
            )
            self._streamed_calls[event.call_id] = streamed
        streamed.arguments += event.delta
        delta = event.delta
        if not streamed.open:
            streamed.open = True
            self._emit(ToolCallStartEvent(tool_call_id=streamed.agui_id, tool_call_name=event.name))
            # Clients replace the arguments of a call that starts again.
            delta = streamed.arguments
        self._emit(ToolCallArgsEvent(tool_call_id=streamed.agui_id, delta=delta))

    def _complete_call(self, item: ToolCallItem) -> None:
        call_id = item.call_id or item.id or new_tool_call_id()
        streamed = self._streamed_calls.pop(call_id, None)
        if streamed is not None:
            self._close_streamed(streamed)
            return
        arguments = {} if item.name in self._hidden_tools else item.arguments
        self.show_call((None, call_id), item.name, arguments)

    def _discard_call(self, streamed: _StreamedCall) -> None:
        self._streamed_calls.pop(streamed.call_id, None)
        self._calls.pop((None, streamed.call_id), None)
        self._close_streamed(streamed)
        self._transcript.discard(streamed.agui_id)

    def _close_streamed(self, streamed: _StreamedCall) -> None:
        if streamed.open:
            streamed.open = False
            self._emit(ToolCallEndEvent(tool_call_id=streamed.agui_id))

    def _new_call_id(self, key: CallKey, name: str) -> str:
        thread_id, call_id = key
        base = call_id if thread_id is None else f"{thread_id}:{call_id}"
        agui_id, attempt = base, 1
        while agui_id in self._used_call_ids:
            attempt += 1
            agui_id = f"{base}:{attempt}"
        self._used_call_ids.add(agui_id)
        self._calls[key] = agui_id
        self._call_names[key] = name
        return agui_id

    # Commands, file changes and web searches

    def _activity(self, item: Any, *, completed: bool) -> None:
        if not self._activities or item.id is None:
            return
        if isinstance(item, CommandExecutionItem):
            self._commands.add(item.id)
            activity, content = "command", {
                "command": item.command,
                "cwd": item.cwd,
                "status": item.status,
                "output": [item.output] if item.output else [],
                "exitCode": item.exit_code,
            }
        elif isinstance(item, FileChangeItem):
            activity, content = "file_change", {
                "status": item.status,
                "changes": [
                    {
                        "path": change.path,
                        "kind": change.kind,
                        "diff": change.diff,
                        "movePath": change.move_path,
                    }
                    for change in item.changes
                ],
            }
        elif isinstance(item, WebSearchItem):
            activity, content = "web_search", {"query": item.query}
        elif isinstance(item, ContextCompactionItem):
            activity, content = "compaction", {}
        else:
            return
        content.setdefault("status", "completed" if completed else "in_progress")
        self._emit(
            ActivitySnapshotEvent(
                message_id=f"codex-{item.id}",
                activity_type=f"codex.{activity}",
                content=content,
                replace=True,
            )
        )

    def _command_output(self, event: CommandOutputDelta) -> None:
        if event.item_id in self._commands:
            self._emit(
                ActivityDeltaEvent(
                    message_id=f"codex-{event.item_id}",
                    activity_type="codex.command",
                    patch=[{"op": "add", "path": "/output/-", "value": event.delta}],
                )
            )

    # Subagents

    def _subagent_activity(self, raw: Mapping[str, Any]) -> None:
        activity = subagent_activity(raw) if self._subagent_events else None
        if activity is None:
            return
        thread_id = activity.thread_id
        subagent = self._subagents.get(thread_id)
        if activity.kind in ("started", "interacted"):
            key = (None, activity.call_id)
            if subagent is None:
                subagent = self._subagents[thread_id] = _Subagent(activity.name, None)
            gives_work = activity.kind == "started" or (
                self._call_names.get(key) == SUBAGENT_WORK_TOOL
            )
            if gives_work and not subagent.running:
                subagent.parent_call_id = self._calls.get(key)
                self._begin_subagent(thread_id, subagent)
        elif activity.kind == "completed":
            if subagent is not None and subagent.running:
                subagent.running = False
                self._emit(
                    SubagentFinishedEvent(
                        subagent_run_id=self._subagent_run_id(thread_id),
                        outcome=SubagentFinishedSuccessOutcome(),
                    )
                )

    def _begin_subagent(self, thread_id: str, subagent: _Subagent) -> None:
        subagent.invocation += 1
        subagent.running = True
        self._announce(thread_id, subagent)

    def _announce(self, thread_id: str, subagent: _Subagent) -> None:
        self._emit(
            SubagentStartedEvent(
                subagent_run_id=self._subagent_run_id(thread_id),
                name=subagent.name,
                parent_tool_call_id=subagent.parent_call_id,
            )
        )

    def _subagent_run_id(self, thread_id: str) -> str:
        invocation = self._subagents[thread_id].invocation
        return thread_id if invocation <= 1 else f"{thread_id}:{invocation}"

    def _owner(self, thread_id: str | None) -> str | None:
        """The subagent run an event belongs to, started if it is not running."""
        if thread_id is None or not self._subagent_events:
            return None
        subagent = self._subagents.get(thread_id)
        if subagent is None:
            # A subagent's own subagent: the runtime does not announce those.
            subagent = self._subagents[thread_id] = _Subagent("subagent", None)
        if not subagent.running:
            self._begin_subagent(thread_id, subagent)
        return self._subagent_run_id(thread_id)

    # Everything else

    def _retrying(self, event: RunRetrying) -> None:
        for item_id in list(self._texts):
            self._discard_text(item_id)
        for item_id in list(self._reasoning):
            for message_id in self._end_reasoning(item_id):
                self._transcript.discard(message_id)
        for streamed in list(self._streamed_calls.values()):
            self._discard_call(streamed)
        self._out += self._transcript.snapshot()
        # additional_details can name the provider's endpoint, so it stays out.
        self._emit(
            CustomEvent(name="codex.retrying", value={"message": event.message, "code": event.code})
        )

    def _guardian(self, event: GuardianAssessment) -> None:
        assessment = event.assessment
        self._emit(
            CustomEvent(
                name="codex.guardian_assessment",
                value={
                    "id": assessment.get("id"),
                    "callId": assessment.get("target_item_id"),
                    "status": assessment.get("status"),
                    "riskLevel": assessment.get("risk_level"),
                },
            )
        )

    def _result(self, result: RunResult) -> None:
        if not self._showed_text and result.output_text:
            # Guarded and structured answers are not streamed, only accepted.
            self._complete_text(new_message_id(), result.output_text)
        turn, total = result.usage.turn, result.usage.turn_with_subagents
        if turn is not None and total is not None and total.total_tokens > turn.total_tokens:
            self._subagent_usage.append(
                SDKTokenUsage(
                    **{
                        name: getattr(total, name) - getattr(turn, name)
                        for name in SDKTokenUsage.__dataclass_fields__
                    }
                )
            )

    def _emit(self, event: BaseEvent) -> None:
        self._transcript.record(event)
        self._out.append(event)

    def _take(self) -> list[BaseEvent]:
        out, self._out = self._out, []
        return out


_COUNTS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "reasoning_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
)


def _usage(tokens: SDKTokenUsage, model: str | None) -> TokenUsage:
    return TokenUsage(
        model=model,
        input_tokens=tokens.input_tokens,
        output_tokens=tokens.output_tokens,
        total_tokens=tokens.input_tokens + tokens.output_tokens,
        reasoning_tokens=tokens.reasoning_output_tokens,
        cached_input_tokens=tokens.cached_input_tokens,
        cache_write_input_tokens=tokens.cache_write_input_tokens,
    )


def arguments_json(arguments: Any) -> str:
    """Tool arguments as a JSON object. A free-form tool's text goes under ``input``."""
    if isinstance(arguments, str):
        try:
            if isinstance(json.loads(arguments), dict):
                return arguments
        except ValueError:
            pass
        arguments = {"input": arguments}
    return json.dumps(arguments, default=str)


def output_text(output: Any) -> str:
    """A tool output as text: the text of its parts, or JSON if it has others."""
    if (
        isinstance(output, list)
        and output
        and all(isinstance(part, dict) and isinstance(part.get("text"), str) for part in output)
    ):
        return "\n".join(part["text"] for part in output)
    return to_string(output)
