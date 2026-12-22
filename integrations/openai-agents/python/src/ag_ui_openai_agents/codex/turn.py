"""One runtime turn, running in its own task so it can outlive a request."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal
from uuid import uuid4

from openai_agents.codex import (
    Agent,
    ApprovalRequest,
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
from .events import CallKey, ToolEnded, ToolStarted

SETTLED_DELAY = 0.05
"""Seconds of silence before a turn counts as waiting for the user, once every
call of the model's response is accounted for."""

UNSETTLED_DELAY = 0.5
"""The same when a call is unaccounted for: the runtime reports a call it
rejects itself (unknown tool, bad arguments) only after the others finish."""

STREAMING_DELAY = 5.0
"""The same while the model may still be adding calls to its response."""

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
        message_ids: list[str],
        client_tools: list[str],
        checkpoints: bool,
        max_turns: int | None,
        state: SharedState,
        stream_tool_arguments: bool,
        on_open: Callable[[Session], Awaitable[None]],
    ) -> None:
        self.message_ids = message_ids
        """Client messages in this turn's prompt."""
        self.state = state
        self.waiting: dict[str, Waiting] = {}
        """Calls waiting for the user, by interrupt id."""
        self.cancelled = False
        """Whether the application cancelled the turn."""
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
        self._unsettled: set[str] = set()
        self._response_done = False
        self._task: asyncio.Task[None] | None = None
        self._ended = False

    def start(self, agent: Agent) -> None:
        """Start the turn. ``agent``'s callbacks must be bound to this turn."""
        # Tools run in tasks started from this one, so they inherit the state.
        with use_shared_state(self.state):
            self._task = asyncio.create_task(self._run(agent))

    async def events(self) -> AsyncIterator[Any]:
        """Yield events until the turn ends or waits for the user.

        The last event of a finished turn is ``Ended``. Without one, the turn
        is waiting: answer some of ``waiting`` and call this again.
        """
        while True:
            try:
                event = await asyncio.wait_for(self._queue.get(), self._patience())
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
        self._queue.put_nowait(Ended(error))

    def _subagent(self, thread_id: str) -> str | None:
        return None if thread_id == self._root_thread else thread_id

    def _patience(self) -> float | None:
        """How long to wait for the next event before the turn counts as waiting."""
        if not self.waiting or self._running:
            return None
        if not self._response_done:
            return STREAMING_DELAY
        waiting = {w.key[1] for w in self.waiting.values() if w.key[0] is None}
        return UNSETTLED_DELAY if self._unsettled - waiting else SETTLED_DELAY

    def _track(self, event: Any) -> None:
        if isinstance(event, ResponseCompleted):
            self._response_done = True
        elif isinstance(event, ItemStarted):
            if isinstance(event.item, (MessageItem, ReasoningItem)):
                self._response_done = False
        elif isinstance(event, ItemCompleted):
            if isinstance(event.item, ToolCallItem) and event.item.call_id:
                self._unsettled.add(event.item.call_id)
            elif isinstance(event.item, ToolCallOutputItem) and event.item.call_id:
                self._unsettled.discard(event.item.call_id)
                self._response_done = False
        elif isinstance(event, ToolEnded) and event.key[0] is None:
            self._unsettled.discard(event.key[1])


def saved_interrupt_id(turn_id: str, call_id: str) -> str:
    """The interrupt id of a call in a checkpoint. Any worker derives the same one."""
    return f"{turn_id}:{call_id}"


_NATIVE_TOOLS = {"command": "exec_command", "patch": "apply_patch"}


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
