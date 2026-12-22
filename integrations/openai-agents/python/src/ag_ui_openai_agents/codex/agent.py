"""Agent wrapper: a Codex-runtime ``Agent`` that speaks AG-UI."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from openai_agents.codex import Agent, Environment, RunError

from ag_ui.core import (
    PROTOCOL_VERSION,
    BaseEvent,
    EventType,
    RunAgentInput,
    RunErrorEvent,
    RunStartedEvent,
    TokenUsage,
)

from ._sdk import fingerprint, runtime_tools
from .history import HistoryEntry
from .run import CodexRequestError, Run, Thread, describe_calls
from .store import CodexStore, ThreadRecord
from .turn import Turn

logger = logging.getLogger(__name__)

THREAD_LOCK_TIMEOUT = 5.0
"""Seconds a request waits for a thread that is in use."""


class CodexAgent:
    """Serve a Codex-runtime ``Agent`` over AG-UI. Experimental.

    Each AG-UI thread is one stored SDK session, and a request adds its new
    user messages to it. If the client edited, removed or reordered earlier
    messages, a new session is started from the client's version.

    A thread is used by one request at a time, across all workers that share
    ``store``. A request waits a few seconds for its turn, then fails with the
    code ``thread_busy``.

    A call that needs the user ends the AG-UI run: an approval as an interrupt,
    a client tool as a pending tool call. The next request on the thread
    answers it and the same turn goes on. Meanwhile the turn is kept

    * on disk, if ``store`` checkpoints during turns; it survives a restart; or
    * in this process, for up to ``pending_timeout`` seconds. This works for
      every agent, including shell commands, Code Mode and subagents, but the
      next request must reach the same process.

    Example:
        agent = CodexAgent(
            Agent(model="...", tools=[refund], tool_mode="direct", subagents=False),
            store=CodexStore.sqlite("agent.db", checkpoint_during_turn=True),
        )
        async for event in agent.run_streamed(run_input):
            ...
    """

    def __init__(
        self,
        agent: Agent,
        *,
        name: str | None = None,
        store: CodexStore | None = None,
        environment: Environment | None = None,
        session_options: Mapping[str, Any] | None = None,
        max_turns: int | None = None,
        pending_timeout: float = 900,
        subagent_events: bool = False,
        stream_tool_arguments: bool = False,
        activities: bool = False,
        context_in_instructions: bool = True,
        run_error_message: str | Callable[[Exception], str] = "Agent run failed",
    ) -> None:
        """Configure the agent.

        Args:
            agent: The SDK agent. If it has no ``approval_handler``, approvals
                go to the user as interrupts; with one, your handler decides.
                If a crash or ``cancel`` cuts it off and the store checkpoints,
                the user is asked first when the thread goes on.
            name: Public name. Defaults to ``agent.name``.
            store: Where conversations are kept. Defaults to process memory.
            environment: Where the agent runs commands and edits files. None
                gives it no shell or file access.
            session_options: More arguments for ``Agent.session()``, such as
                ``provider`` or ``input_guardrail``.
            max_turns: Limit on model calls per turn. The SDK has none by default.
            pending_timeout: Seconds a turn may wait for the user in memory
                before it is stopped.
            subagent_events: Send SUBAGENT_* events and the tool calls of
                subagents. Off by default because AG-UI clients that predate
                these events reject them.
            stream_tool_arguments: Stream function arguments while the model
                writes them. The SDK then relays model requests through a local
                listener, and rejects this with structured output, output
                guardrails or ChatGPT sign-in.
            activities: Send commands, file changes, web searches and
                compactions as ``codex.*`` activity messages. They show command
                output, diffs and absolute paths to whoever uses the client, so
                they are off by default, and the runtime's shell and patch
                calls are shown by name only. An approval always shows what it
                is for.
            context_in_instructions: Add the request's AG-UI context to the
                agent's instructions.
            run_error_message: What RUN_ERROR says when a run fails, or a
                function of the exception. SDK errors can quote tool exceptions
                and provider URLs, so the default says nothing specific.

        Raises:
            ValueError: ``store`` checkpoints during turns, and the agent has a
                setting that would lose a waiting call.
        """
        self.agent = agent
        self.name = name or agent.name or "codex"
        self._store = store or CodexStore.memory()
        self._session_options = {"environment": environment, **(session_options or {})}
        self._max_turns = max_turns
        self._pending_timeout = pending_timeout
        self._subagent_events = subagent_events
        self._stream_tool_arguments = stream_tool_arguments
        self._activities = activities
        self._context_in_instructions = context_in_instructions
        self._run_error_message = run_error_message
        self._runtime_tools = runtime_tools(agent, self._session_options["environment"])
        self._threads: dict[str, Thread] = {}
        self._closed = False
        if self._store.checkpoints:
            _check_checkpointable(agent)

    async def run_streamed(self, input: RunAgentInput) -> AsyncIterator[BaseEvent]:
        """Run one AG-UI request and yield its events.

        Closing the iterator early stops the turn; the runtime saves what was
        completed.
        """
        yield RunStartedEvent(
            thread_id=input.thread_id,
            run_id=input.run_id,
            parent_run_id=input.parent_run_id,
            protocol_version=PROTOCOL_VERSION,
        )
        ended = False
        try:
            async with self._thread(input.thread_id, timeout=THREAD_LOCK_TIMEOUT) as thread:
                if self._closed:
                    raise CodexRequestError("The server is shutting down.", code="agent_closed")
                thread.run = run = Run(self, thread, input)
                try:
                    async for event in run.events():
                        ended = event.type == EventType.RUN_FINISHED
                        yield event
                except CodexRequestError:
                    raise
                except Exception as error:
                    self._log_failure(input)
                    for event in run.translator.close(failed=True):
                        yield event
                    ended = True
                    yield self._failed(error, usage=run.translator.usage())
                finally:
                    # Reached early when the client disconnects.
                    await _finish(run.release())
        except CodexRequestError as error:
            yield RunErrorEvent(message=str(error), code=error.code)
        except Exception as error:  # The store failed to lock or free the thread.
            self._log_failure(input)
            if not ended:
                yield self._failed(error)

    def _log_failure(self, input: RunAgentInput) -> None:
        logger.exception(
            "Codex run failed: agent=%s thread_id=%s run_id=%s",
            self.name,
            input.thread_id,
            input.run_id,
        )

    def _failed(self, error: Exception, usage: list[TokenUsage] | None = None) -> RunErrorEvent:
        message = self._run_error_message
        return RunErrorEvent(
            message=message if isinstance(message, str) else message(error),
            code=getattr(error, "code", None),
            usage=usage,
        )

    async def cancel(self, thread_id: str) -> bool:
        """Stop the thread's turn, running or waiting for the user.

        A running AG-UI run finishes with the ``cancelled`` outcome. The
        conversation keeps what was completed and can go on.

        Returns:
            Whether there was a turn to stop in this process.
        """
        while (thread := self._threads.get(thread_id)) is not None:
            if thread.run is not None:
                return await thread.run.cancel()
            if thread.users == 0:
                async with self._thread(thread_id) as thread:
                    return await self._drop_parked(thread)
            # A request is taking the thread over, or leaving it.
            await asyncio.sleep(0.01)
        return False

    async def aclose(self) -> None:
        """Stop every turn, and start no more. Call this when the application shuts down."""
        self._closed = True
        stopped = [self.cancel(thread_id) for thread_id in list(self._threads)]
        for result in await asyncio.gather(*stopped, return_exceptions=True):
            if isinstance(result, Exception):
                logger.error("Could not stop a turn cleanly", exc_info=result)

    # ── Threads ──────────────────────────────────────────────────────────

    @asynccontextmanager
    async def _thread(
        self, thread_id: str, *, timeout: float | None = None
    ) -> AsyncIterator[Thread]:
        """Exclusive use of a thread, in this process and among workers.

        Raises:
            CodexRequestError: It is still in use after ``timeout`` seconds.
        """
        deadline = None if timeout is None else asyncio.get_running_loop().time() + timeout
        thread = self._threads.setdefault(thread_id, Thread(thread_id))
        thread.users += 1
        try:
            try:
                await asyncio.wait_for(thread.lock.acquire(), timeout)
            except (TimeoutError, asyncio.TimeoutError) as error:
                raise _busy() from error
            try:
                if thread.guard is None:
                    thread.guard = await self._lock_thread(thread_id, deadline)
                try:
                    yield thread
                finally:
                    thread.run = None
                    # A turn parked in this process keeps the other workers out.
                    if not thread.parked:
                        guard, thread.guard = thread.guard, None
                        await _finish(guard.aclose())
            finally:
                thread.lock.release()
        finally:
            thread.users -= 1
            if not thread.users and thread.turn is None:
                self._threads.pop(thread_id, None)

    async def _lock_thread(self, thread_id: str, deadline: float | None) -> AsyncExitStack:
        loop = asyncio.get_running_loop()
        while True:
            guard = AsyncExitStack()
            try:
                await guard.enter_async_context(self._store.lock_thread(thread_id))
                return guard
            except RunError as error:
                if error.code != "conversation_busy":
                    raise
                if deadline is not None and loop.time() >= deadline:
                    raise _busy() from error
            await asyncio.sleep(0.05)

    async def _drop_parked(self, thread: Thread) -> bool:
        turn = thread.unpark()
        if turn is None:
            return False

        async def drop() -> None:
            try:
                await turn.stop()
                await self._reconcile(thread.id, turn)
            finally:
                thread.turn = thread.translator = None

        await _finish(drop())
        return True

    async def _expire(self, thread_id: str, turn: Turn) -> None:
        thread = self._threads.get(thread_id)
        if thread is None or thread.turn is not turn:
            return  # Answered in the meantime.
        async with self._thread(thread_id) as thread:
            if thread.parked and thread.turn is turn:
                logger.info("Stopping a turn nobody answered: thread_id=%s", thread_id)
                await self._drop_parked(thread)

    async def _reconcile(
        self,
        thread_id: str,
        turn: Turn | None = None,
        *,
        completed: bool = False,
        history: Sequence[HistoryEntry] | None = None,
    ) -> ThreadRecord | None:
        """Settle whether the session kept the latest prompt, and return the record.

        Args:
            thread_id: The AG-UI thread. Its turn must have ended.
            turn: The turn, if this process ran it.
            completed: The turn is known to have succeeded.
            history: The client's conversation afterwards, if it has all of it.
        """
        record = await self._store.threads.load(thread_id)
        if record is None or record.sent is None:
            return record
        sent, record.sent = record.sent, None
        if not completed:
            async with self._store.sessions.lock(record.session_id) as stored:
                completed = fingerprint(stored.state) != sent.before
        if completed:
            if history is not None:
                record.history = list(history)
            else:
                known = {entry.id for entry in record.history}
                record.history += [entry for entry in sent.messages if entry.id not in known]
            record.lost_calls = []
            if turn is not None and turn.active_agent is not None:
                record.active_agent = turn.active_agent.name
        elif turn is not None:
            record.lost_calls += describe_calls(turn)
        await self._store.threads.save(thread_id, record)
        return record


def _busy() -> CodexRequestError:
    return CodexRequestError(
        "Another request is using this conversation. Try again later.", code="thread_busy"
    )


async def _finish(work: Coroutine[Any, Any, None]) -> None:
    """Await ``work`` to its end, however often this task is cancelled meanwhile.

    A server cancels a disconnected request again and again. Letting go early
    would free the thread while its turn is still stopping.
    """
    task = asyncio.ensure_future(work)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    task.result()
    if cancelled:
        raise asyncio.CancelledError


def _check_checkpointable(agent: Agent) -> None:
    for tool in agent.tools:
        if getattr(tool, "needs_approval", False) and tool.approval_revision is None:
            raise ValueError(
                f"Tool {tool.name!r} needs approval_revision= to be saved while it waits for "
                "approval (checkpoint_during_turn=True)."
            )
    if agent.max_function_tool_concurrency not in ("auto", None):
        raise ValueError(
            "checkpoint_during_turn=True needs max_function_tool_concurrency='auto' or None: "
            "calls queued behind a waiting one would be lost."
        )
