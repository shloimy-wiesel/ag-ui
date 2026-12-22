"""One runtime turn, running in its own task so it can outlive a request."""

from __future__ import annotations

import asyncio
import functools
import inspect
from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Literal
from uuid import uuid4

from openai_agents.codex import (
    Agent,
    ApprovalRequest,
    CommandExecutionItem,
    ContextCompactionItem,
    FileChangeItem,
    FunctionTool,
    ItemCompleted,
    ItemStarted,
    MessageItem,
    ReasoningItem,
    ResponseCompleted,
    RunHooks,
    Session,
    ToolArgumentsDelta,
    ToolCallItem,
    ToolCallOutputItem,
    ToolInvocation,
)

from ..state import SharedState, use_shared_state
from ._sdk import CODE_MODE_TOOLS, COMMAND_TOOL, PATCH_TOOL
from .events import CallKey, ToolEnded, ToolStarted
from .history import HistoryEntry

# A turn pauses once every call of the model's response either waits for the
# user or has finished. The events and hooks say so, except in the cases below,
# where the runtime is silent. There, a turn that waits for the user counts as
# paused after some seconds without an event. In memory a pause that comes too
# early only costs a round trip, since the turn goes on in the background.

UNSETTLED_DELAY = 0.5
"""When a call is unaccounted for. The runtime reports a call it rejects itself
(unknown tool, bad arguments) only after the waiting ones are answered."""

STREAMING_DELAY = 5.0
"""When the model has not finished its response, which could add more calls. A
dropped connection looks the same until the waiting calls are answered."""

CHECKPOINT_STREAMING_DELAY = 60.0
"""The same with checkpoints, where a pause ends the turn, and a call the model
had not finished writing would be lost."""

_current_call: ContextVar[ToolInvocation] = ContextVar("ag_ui_codex_call")


@dataclass
class Waiting:
    """A tool call that needs the user: an approval, or a client tool's result."""

    kind: Literal["approval", "client"]
    key: CallKey
    interrupt_id: str
    name: str
    arguments: Any
    answer: asyncio.Future[Any]
    native: bool = False
    """The runtime runs it itself (a command or patch), not a Python function."""


@dataclass(frozen=True)
class Ended:
    """The turn's task is done, and its session is closed and saved."""

    error: BaseException | None


class _Wake:
    """Queued when a call starts waiting, so the reader checks for a pause."""


class Turn:
    """Runs one prompt and hands its events to whichever request is reading.

    The runtime delivers events only as fast as they are read, and cancelling
    a read cancels the turn. A task of its own reads them into a queue, so a
    request can end while a call waits for the user and the next can go on.
    """

    def __init__(
        self,
        *,
        open_session: Callable[[Agent, RunHooks], Session],
        prompt: str,
        messages: list[HistoryEntry],
        client_tools: list[str],
        checkpoints: bool,
        max_turns: int | None,
        state: SharedState,
        stream_tool_arguments: bool,
        on_open: Callable[[Session], Awaitable[None]],
    ) -> None:
        self.messages = messages
        """Client messages in this turn's prompt."""
        self.state = state
        self.waiting: dict[str, Waiting] = {}
        """Calls waiting for the user, by interrupt id."""
        self.cancelled = False
        """Whether the application cancelled the turn."""
        self.completed = False
        """Whether the turn ran to its end, and its session has all of it."""
        self.active_agent: Agent | None = None
        """The agent a handoff left in charge, if there was one."""
        self.calls: dict[CallKey, ToolInvocation] = {}
        """Python tools that ran, or started to."""
        self.outputs: dict[CallKey, str] = {}
        """What those that finished returned."""
        self.prompt = prompt
        self.client_tools = client_tools
        self._checkpoints = checkpoints
        self._open_session = open_session
        self._max_turns = max_turns
        self._on_open = on_open
        self._hooks = (_ArgumentHooks if stream_tool_arguments else _Hooks)(self)
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._root_thread: str | None = None
        self._running: set[CallKey] = set()
        self._checks = 0
        self._unsettled: dict[str, str] = {}
        self._response_done = False
        self._task: asyncio.Task[None] | None = None
        self._ended = False

    def start(self, agent: Agent) -> None:
        """Start the turn. ``agent``'s callbacks must be bound to this turn."""
        if self._checkpoints:
            agent = replace(agent, tools=[self._watch_policies(tool) for tool in agent.tools])
            if agent.approval_handler not in (None, self.approve):
                agent.approval_handler = self._watched(agent.approval_handler)
        # Tools run in tasks started from this one, so they inherit the state.
        with use_shared_state(self.state):
            self._task = asyncio.create_task(self._run(agent))

    async def events(self) -> AsyncIterator[Any]:
        """Yield events until the turn ends or waits for the user.

        The last event of a finished turn is ``Ended``. Without one, the turn
        is waiting: answer some of ``waiting`` and call this again.
        """
        while True:
            patience = self._patience()
            if patience == 0 and self._queue.empty():
                return
            try:
                event = await asyncio.wait_for(self._queue.get(), patience or None)
            except (TimeoutError, asyncio.TimeoutError):
                return
            if isinstance(event, _Wake):
                continue
            self._track(event)
            yield event
            if isinstance(event, Ended):
                return

    async def stop(self) -> None:
        """Stop the turn and wait until the runtime has saved its session."""
        if self._task is not None:
            self._task.cancel()
            await asyncio.wait([self._task])
            if not self._ended:
                # Cancelled before its first step, so it never said goodbye.
                self._end(asyncio.CancelledError())

    async def cancel(self) -> None:
        """``stop``, on the application's behalf: the AG-UI run ends as cancelled."""
        self.cancelled = True
        await self.stop()

    # ── Callbacks given to the runtime ───────────────────────────────────

    async def approve(self, request: ApprovalRequest) -> bool:
        """The agent's approval handler: wait for the user's decision."""
        details = request.details
        thread_id = self._subagent(request.thread_id)
        if request.kind == "function_tool":
            name, arguments = details["tool"], details["arguments"]
        else:
            name, arguments = _NATIVE_TOOLS.get(request.kind, request.kind), details
        return await self._wait(
            "approval",
            (thread_id, request.call_id),
            request.turn_id,
            name,
            arguments,
            native=request.kind != "function_tool",
        )

    async def client_tool(self, arguments: dict[str, Any]) -> str:
        """The handler of every client tool: wait for the client's result."""
        call = _current_call.get()
        key = (self._subagent(call.thread_id), call.call_id)
        return await self._wait("client", key, call.turn_id, call.name, arguments)

    async def _wait(
        self,
        kind: Literal["approval", "client"],
        key: CallKey,
        turn_id: str,
        name: str,
        arguments: Any,
        *,
        native: bool = False,
    ) -> Any:
        # Never just the call id: a retried command reuses it, and a provider
        # may, and an old answer must not approve a new call.
        interrupt_id = (
            saved_interrupt_id(turn_id, key[1]) if self._checkpoints else f"int_{uuid4().hex}"
        )
        answer = asyncio.get_running_loop().create_future()
        waiting = Waiting(kind, key, interrupt_id, name, arguments, answer, native)
        self.waiting[interrupt_id] = waiting
        self._running.discard(key)
        self._queue.put_nowait(_Wake())
        try:
            return await waiting.answer
        finally:
            self.waiting.pop(interrupt_id, None)

    # ── Internals ────────────────────────────────────────────────────────

    async def _run(self, agent: Agent) -> None:
        error: BaseException | None = None
        try:
            async with self._open_session(agent, self._hooks) as session:
                snapshot = session.snapshot()
                self._root_thread = snapshot.thread_id if snapshot is not None else session.id
                await self._on_open(session)
                async with session.stream(self.prompt, max_turns=self._max_turns) as stream:
                    async for event in stream:
                        self._queue.put_nowait(event)
        except (Exception, asyncio.CancelledError) as caught:
            error = caught
        self._end(error)

    def _end(self, error: BaseException | None) -> None:
        self._ended = True
        self.completed = error is None
        self._queue.put_nowait(Ended(error))

    def _subagent(self, thread_id: str) -> str | None:
        return None if thread_id == self._root_thread else thread_id

    def _patience(self) -> float | None:
        """How long to wait for the next event before the turn counts as paused.

        None if it is not waiting for the user, or something else is running.
        """
        if not self.waiting or self._running or self._checks:
            return None
        if not self._response_done:
            return CHECKPOINT_STREAMING_DELAY if self._checkpoints else STREAMING_DELAY
        waiting = {w.key[1] for w in self.waiting.values() if w.key[0] is None}
        return UNSETTLED_DELAY if self._unsettled.keys() - waiting else 0

    def _watch_policies(self, tool: Any) -> Any:
        """Notice when a tool's own input checks run: the runtime does not say."""
        if not isinstance(tool, FunctionTool):
            return tool
        # Only wrap what is there. A policy also brings a time limit.
        watched = {
            name: self._watched(check)
            for name in ("input_transform", "input_guardrail")
            if (check := getattr(tool, name)) is not None
        }
        return replace(tool, **watched) if watched else tool

    def _watched(self, check: Callable[[Any], Any]) -> Callable[[Any], Any]:
        """Hold up the pause while ``check``, a callback of the application, runs."""
        loop = asyncio.get_running_loop()

        def count(change: int) -> None:
            self._checks += change
            self._queue.put_nowait(_Wake())

        async def finish(result: Awaitable[Any]) -> Any:
            try:
                return await result
            finally:
                count(-1)

        if inspect.iscoroutinefunction(check):

            @functools.wraps(check)
            async def watched(value: Any) -> Any:
                count(1)
                return await finish(check(value))

        else:

            @functools.wraps(check)
            def watched(value: Any) -> Any:
                # The SDK runs these in a thread, and awaits what they return.
                loop.call_soon_threadsafe(count, 1)
                result = None
                try:
                    result = check(value)
                finally:
                    if not inspect.isawaitable(result):
                        loop.call_soon_threadsafe(count, -1)
                return finish(result) if inspect.isawaitable(result) else result

        return watched

    def _track(self, event: Any) -> None:
        if isinstance(event, ResponseCompleted):
            self._response_done = True
        elif isinstance(event, ItemStarted):
            if isinstance(event.item, (MessageItem, ReasoningItem, ContextCompactionItem)):
                self._response_done = False
        elif isinstance(event, ItemCompleted):
            if isinstance(event.item, ToolCallItem) and event.item.call_id:
                # Calls come before the end of their response, so this is a new one,
                # unless a script makes them (Code Mode, never with checkpoints).
                if self._checkpoints or CODE_MODE_TOOLS.isdisjoint(self._unsettled.values()):
                    self._response_done = False
                self._unsettled[event.item.call_id] = event.item.name
            elif isinstance(event.item, ToolCallOutputItem) and event.item.call_id:
                self._unsettled.pop(event.item.call_id, None)
                self._response_done = False
            elif isinstance(event.item, (CommandExecutionItem, FileChangeItem)):
                self._unsettled.pop(event.item.id, None)
        elif isinstance(event, ToolEnded) and event.key[0] is None:
            self._unsettled.pop(event.key[1], None)


def saved_interrupt_id(turn_id: str, call_id: str) -> str:
    """The interrupt id of a call in a checkpoint. Any worker derives the same one."""
    return f"{turn_id}:{call_id}"


_NATIVE_TOOLS = {"command": COMMAND_TOOL, "patch": PATCH_TOOL}


class _Hooks(RunHooks):
    def __init__(self, turn: Turn) -> None:
        self._turn = turn

    async def on_tool_start(self, context: Any, agent: Agent, call: ToolInvocation) -> None:
        _current_call.set(call)
        key = (self._turn._subagent(call.thread_id), call.call_id)
        if key[0] is None:
            # A subagent's tools do not hold up the main agent's pause.
            self._turn._running.add(key)
        self._turn.calls[key] = call
        self._turn._queue.put_nowait(ToolStarted(key, call))

    async def on_tool_end(
        self, context: Any, agent: Agent, call: ToolInvocation, output: str
    ) -> None:
        key = (self._turn._subagent(call.thread_id), call.call_id)
        self._turn._running.discard(key)
        self._turn.outputs[key] = output
        self._turn._queue.put_nowait(ToolEnded(key, output))

    async def on_handoff(self, context: Any, from_agent: Agent, to_agent: Agent) -> None:
        self._turn.active_agent = to_agent


class _ArgumentHooks(_Hooks):
    # Separate, because overriding this hook sends model requests through the
    # SDK's local relay.
    async def on_tool_arguments_delta(
        self, context: Any, agent: Agent, event: ToolArgumentsDelta
    ) -> None:
        self._turn._queue.put_nowait(event)
