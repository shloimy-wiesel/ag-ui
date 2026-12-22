"""The messages a client holds after the events it was sent."""

from __future__ import annotations

from collections.abc import Iterable

from ag_ui.core import (
    AssistantMessage,
    BaseEvent,
    FunctionCall,
    Message,
    MessagesSnapshotEvent,
    ReasoningMessage,
    ReasoningMessageContentEvent,
    ReasoningMessageStartEvent,
    TextMessageContentEvent,
    TextMessageStartEvent,
    ToolCall,
    ToolCallArgsEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
    ToolMessage,
)

_STARTS = (TextMessageStartEvent, ReasoningMessageStartEvent, ToolCallStartEvent)


class Transcript:
    """Rebuilds the message list, so output the runtime took back can be removed.

    When a model connection drops, the runtime asks again and the partial
    answer already streamed is void. AG-UI has no event that deletes a message;
    a MESSAGES_SNAPSHOT without it does. Activity messages are left out: clients
    keep theirs when a snapshot has none, and never send them back, so listing
    only this run's would delete the earlier ones. Clients keep reasoning the
    same way, so the last reasoning message is emptied rather than left out.
    """

    def __init__(self, messages: Iterable[Message] = ()) -> None:
        self._messages: dict[str, Message] = {message.id: message for message in messages}
        self._discarded = False

    @property
    def messages(self) -> list[Message]:
        """The conversation as the client has it."""
        return list(self._messages.values())

    def discard(self, message_id: str) -> None:
        """Take back a message or tool call that was already streamed."""
        message = self._messages.pop(message_id, None)
        if message is None:
            return
        self._discarded = True
        if message.role == "reasoning" and not any(
            other.role == "reasoning" for other in self._messages.values()
        ):
            self._messages[message_id] = ReasoningMessage(id=message_id, content="")

    def snapshot(self) -> list[BaseEvent]:
        """A MESSAGES_SNAPSHOT if anything was taken back, otherwise nothing."""
        if not self._discarded:
            return []
        self._discarded = False
        return [MessagesSnapshotEvent(messages=list(self._messages.values()))]

    def record(self, event: BaseEvent) -> None:
        """Apply one emitted event."""
        messages = self._messages
        if isinstance(event, _STARTS):
            # A message cut off by a pause goes on under its own id.
            started = event.tool_call_id if hasattr(event, "tool_call_id") else event.message_id
            if started in messages:
                messages[started] = messages[started].model_copy(deep=True)
                if isinstance(event, ToolCallStartEvent):
                    # Unlike text, arguments are sent again in full.
                    for call in getattr(messages[started], "tool_calls", None) or []:
                        call.function.arguments = ""
                return
        if isinstance(event, TextMessageStartEvent):
            messages[event.message_id] = AssistantMessage(
                id=event.message_id, content="", subagent_run_id=event.subagent_run_id
            )
        elif isinstance(event, ReasoningMessageStartEvent):
            messages[event.message_id] = ReasoningMessage(id=event.message_id, content="")
        elif isinstance(event, (TextMessageContentEvent, ReasoningMessageContentEvent)):
            messages[event.message_id].content += event.delta
        elif isinstance(event, ToolCallStartEvent):
            messages[event.tool_call_id] = AssistantMessage(
                id=event.tool_call_id,
                tool_calls=[
                    ToolCall(
                        id=event.tool_call_id,
                        function=FunctionCall(name=event.tool_call_name, arguments=""),
                    )
                ],
                subagent_run_id=event.subagent_run_id,
            )
        elif isinstance(event, ToolCallArgsEvent):
            calls = getattr(messages[event.tool_call_id], "tool_calls", None) or []
            for call in calls:
                if call.id == event.tool_call_id:
                    call.function.arguments += event.delta
        elif isinstance(event, ToolCallResultEvent):
            messages[event.message_id] = ToolMessage(
                id=event.message_id,
                tool_call_id=event.tool_call_id,
                content=event.content,
                subagent_run_id=event.subagent_run_id,
            )
