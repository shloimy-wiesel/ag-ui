"""Agent wrapper: a Codex-runtime ``Agent`` that speaks AG-UI."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any

from openai_agents.codex import (
    Agent,
    ApprovalRequest,
    Environment,
    FunctionTool,
    RunError,
    RunHooks,
    Session,
    ToolError,
)

from ag_ui.core import (
    PROTOCOL_VERSION,
    BaseEvent,
    Interrupt,
    RunAgentInput,
    RunErrorEvent,
    RunFinishedCancelledOutcome,
    RunFinishedEvent,
    RunFinishedInterruptOutcome,
    RunFinishedSuccessOutcome,
    RunStartedEvent,
)

from ..approvals import APPROVAL_SCHEMA, is_approved
from ..state import SharedState, use_shared_state
from .events import CodexEventTranslator, output_text
from .store import CodexStore, SentPrompt, ThreadRecord
from .turn import Ended, Turn, Waiting, saved_interrupt_id

logger = logging.getLogger(__name__)

NO_RESULT = "The user moved on without answering this tool call."
"""Result of a client tool call when a new message arrives instead of its result."""

REJECTED = "Rejected by application"
"""Result of a denied call; the SDK's own text."""

FAILED = "The tool raised an error. It may have had an effect."
"""Result of a saved call whose tool raised. The exception is only logged."""

CONTINUE = "The last turn was cut short. Its tool calls now have results. Continue."
"""Prompt that goes on after a saved pause. The SDK needs one to start a turn."""


class CodexRequestError(Exception):
    """A request this agent cannot run. The message is safe to show the client."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


class CodexAgent:
    """Serve a Codex-runtime ``Agent`` over AG-UI. Experimental.

    The runtime owns the conversation: each AG-UI thread is one stored SDK
    session, and a request adds only its new user messages. Edits the client
    makes to earlier messages have no effect.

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
        activities: bool = True,
        context_in_instructions: bool = True,
        run_error_message: str | Callable[[Exception], str] = "Agent run failed",
    ) -> None:
        """Configure the agent.

        Args:
            agent: The SDK agent. If it has no ``approval_handler``, approvals
                go to the user as interrupts; with one, your handler decides.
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
                compactions as ``codex.*`` activity messages. They include
                command output, diffs and absolute paths.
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
        self._threads: dict[str, _Thread] = {}
        if self._store.checkpoints:
            _check_checkpointable(agent)

    async def run_streamed(self, input: RunAgentInput) -> AsyncIterator[BaseEvent]:
        """Run one AG-UI request and yield its events.

        Requests on the same thread run one after another. Closing the
        iterator early stops the turn; the runtime saves what was completed.
        """
        yield RunStartedEvent(
            thread_id=input.thread_id,
            run_id=input.run_id,
            parent_run_id=input.parent_run_id,
            protocol_version=PROTOCOL_VERSION,
        )
        async with self._thread(input.thread_id) as thread:
            run = _Run(self, thread, input)
            try:
                async for event in run.events():
                    yield event
            except CodexRequestError as error:
                yield RunErrorEvent(message=str(error), code=error.code)
            except Exception as error:
                logger.exception(
                    "Codex run failed: agent=%s thread_id=%s run_id=%s",
                    self.name,
                    input.thread_id,
                    input.run_id,
                )
                for event in run.translator.close(failed=True):
                    yield event
                message = self._run_error_message
                yield RunErrorEvent(
                    message=message if isinstance(message, str) else message(error),
                    code=getattr(error, "code", None),
                    usage=run.translator.usage(),
                )
            finally:
                # Reached early when the client disconnects.
                await _finish(run.release())

    async def cancel(self, thread_id: str) -> bool:
        """Stop the thread's turn, running or waiting for the user.

        A running AG-UI run finishes with the ``cancelled`` outcome. The
        conversation keeps what was completed and can go on.

        Returns:
            Whether there was a turn to stop in this process.
        """
        thread = self._threads.get(thread_id)
        if thread is None:
            return False
        if thread.approved is not None:
            thread.cancelled = True
            thread.approved.cancel()
            await asyncio.wait([thread.approved])
            return True
        if thread.turn is None:
            return False
        if thread.parked:
            async with self._thread(thread_id) as thread:
                return await self._drop_parked(thread)
        await thread.turn.cancel()
        return True

    async def aclose(self) -> None:
        """Stop every turn. Call this when the application shuts down."""
        for thread_id in list(self._threads):
            await self.cancel(thread_id)

    # ── Threads ──────────────────────────────────────────────────────────

    @asynccontextmanager
    async def _thread(self, thread_id: str) -> AsyncIterator[_Thread]:
        thread = self._threads.setdefault(thread_id, _Thread(thread_id))
        thread.users += 1
        try:
            async with thread.lock:
                yield thread
        finally:
            thread.users -= 1
            if not thread.users and thread.turn is None:
                self._threads.pop(thread_id, None)

    async def _drop_parked(self, thread: _Thread) -> bool:
        turn = thread.unpark()
        if turn is None:
            return False
        await turn.stop()
        await self._reconcile(thread.id, turn)
        thread.turn = thread.translator = None
        return True

    async def _expire(self, thread_id: str, turn: Turn) -> None:
        async with self._thread(thread_id) as thread:
            if thread.parked and thread.turn is turn:
                logger.info("Stopping a turn nobody answered: thread_id=%s", thread_id)
                await self._drop_parked(thread)

    async def _reconcile(
        self, thread_id: str, turn: Turn | None = None, *, completed: bool = False
    ) -> ThreadRecord | None:
        """Settle whether the session kept the latest prompt, and return the record.

        Args:
            thread_id: The AG-UI thread. Its turn must have ended.
            turn: The turn, if this process ran it.
            completed: The turn is known to have succeeded.
        """
        record = await self._store.threads.load(thread_id)
        if record is None or record.sent is None:
            return record
        sent, record.sent = record.sent, None
        if not completed:
            async with self._store.sessions.lock(record.session_id) as stored:
                completed = _count_prompts(stored.state, sent.prompt) > sent.earlier
        if completed:
            record.seen_messages += [
                id for id in sent.message_ids if id not in record.seen_messages
            ]
            record.lost_calls = []
            if turn is not None and turn.active_agent is not None:
                record.active_agent = turn.active_agent.name
        elif turn is not None:
            record.lost_calls += _describe_calls(turn)
        await self._store.threads.save(thread_id, record)
        return record


class _Thread:
    """Per-thread state in this process."""

    def __init__(self, id: str) -> None:
        self.id = id
        self.lock = asyncio.Lock()
        self.users = 0
        self.turn: Turn | None = None
        self.translator: CodexEventTranslator | None = None
        self.expiry: asyncio.TimerHandle | None = None
        self.approved: asyncio.Task[str] | None = None
        """A saved call that was approved and runs before its turn goes on."""
        self.cancelled = False

    @property
    def parked(self) -> bool:
        return self.expiry is not None

    def unpark(self) -> Turn | None:
        if self.expiry is None:
            return None
        self.expiry.cancel()
        self.expiry = None
        return self.turn


class _Run:
    """One AG-UI run."""

    def __init__(self, owner: CodexAgent, thread: _Thread, input: RunAgentInput) -> None:
        self._owner = owner
        self._thread = thread
        self._input = input
        self._store = owner._store
        self._record: ThreadRecord | None = None
        self._state = SharedState(input.state)
        self._keep = False
        self._interrupted = False
        """Whether the thread's last turn was cut short, with its calls on disk."""
        self._results = _tool_results(input)
        self._decisions = {
            entry.interrupt_id: entry.status == "resolved" and is_approved(entry.payload)
            for entry in input.resume or []
        }
        self.translator = thread.translator or CodexEventTranslator(
            # After a handoff another agent's model answers.
            model=None if owner.agent.handoffs else owner.agent.model,
            subagent_events=owner._subagent_events,
            activities=owner._activities,
        )

    async def release(self) -> None:
        """Let go of the thread, stopping the turn unless it waits for the user."""
        thread, turn = self._thread, self._thread.turn
        if self._keep or thread.parked:
            return  # Parked by this run, or never taken over by it.
        thread.turn = thread.translator = None
        if turn is not None:
            await turn.stop()
            await self._owner._reconcile(thread.id, turn)

    async def events(self) -> AsyncIterator[BaseEvent]:
        thread, owner = self._thread, self._owner
        users = [message for message in self._input.messages if message.role == "user"]
        if thread.parked:
            self._record = await self._store.threads.load(thread.id)
            known = [*self._seen(), *(thread.turn.message_ids if thread.turn else [])]
        else:
            self._record = await owner._reconcile(thread.id)
            known = self._seen()
        new = [message for message in users if message.id not in known]
        # Only the newest message is refused for its content: clients send the
        # whole history each time, so an old one would block the thread.
        messages = [(m.id, _text(m.content, strict=m is users[-1])) for m in new]
        for event in self.translator.begin_run(self._input.messages):
            yield event

        turn = thread.unpark()
        if turn is not None:
            if self._input.state is not None:
                turn.state.set(self._input.state)
                turn.state.drain()  # The client already has it.
            self._answer(turn, moved_on=bool(messages))
            self._warn_unknown(set())
        else:
            history = []
            if not known and messages:
                # Nothing is stored yet: pass on what the client remembers.
                history = self._history(users[-1])
            saved = await self._saved_calls()
            if saved is not None:
                left: list[Waiting] = []
                try:
                    async for event in self._answer_saved(saved, bool(messages), left):
                        yield event
                except asyncio.CancelledError:
                    if not thread.cancelled:
                        raise
                    thread.cancelled = False
                    for event in self._cancelled():
                        yield event
                    return
                if left:
                    for event in self._interrupt(left, expires=False):
                        yield event
                    return
            if not messages and saved is None:
                if self._decisions:
                    raise CodexRequestError(
                        "Nothing is waiting for this answer. It was already given, or it expired.",
                        code="interrupt_not_found",
                    )
                raise CodexRequestError(
                    "The request has no new user message.", code="no_new_message"
                )
            prompt = _prompt(messages[-1:] if history else messages, history)
            if self._record is not None and self._record.lost_calls:
                prompt = f"{_lost_calls_note(self._record.lost_calls)}\n\n{prompt}"
            turn = self._start(prompt or CONTINUE, messages)
            messages = []

        while True:
            async for event in self._read(turn):
                yield event
            if turn.cancelled:
                for event in self._cancelled():
                    yield event
                return
            if turn.waiting:
                for event in await self._pause(turn):
                    yield event
                return
            self._record = await owner._reconcile(thread.id, turn, completed=True)
            thread.turn = None
            for event in self.translator.close():
                yield event
            if not messages:
                break
            # Sent along with an answer: ask it once the answered turn is done.
            self._interrupted = False
            self.translator.begin_turn()
            turn, messages = self._start(_prompt(messages, []), messages), []

        yield self._finished(RunFinishedSuccessOutcome())

    def _cancelled(self) -> Iterator[BaseEvent]:
        yield from self.translator.close()
        yield self._finished(RunFinishedCancelledOutcome())

    def _seen(self) -> list[str]:
        return self._record.seen_messages if self._record is not None else []

    # ── The live turn ────────────────────────────────────────────────────

    def _start(self, prompt: str, messages: list[tuple[str, str]]) -> Turn:
        owner = self._owner
        turn = Turn(
            open_session=self._open_session,
            prompt=prompt,
            message_ids=[id for id, _ in messages],
            client_tools=[tool.name for tool in self._input.tools or []],
            checkpoints=self._store.checkpoints,
            max_turns=owner._max_turns,
            state=self._state,
            stream_tool_arguments=owner._stream_tool_arguments,
            on_open=lambda session: self._save_session(session, turn),
        )
        self._thread.turn = turn
        self._thread.translator = self.translator
        turn.start(self._agent(turn.approve, turn.client_tool))
        return turn

    def _open_session(self, agent: Agent, hooks: RunHooks) -> Session:
        return agent.session(
            **self._owner._session_options,
            storage=self._store.sessions,
            session_id=self._record.session_id if self._record is not None else None,
            hooks=hooks,
        )

    async def _save_session(self, session: Session, turn: Turn) -> None:
        # Before the first model call, so a crash loses neither the session
        # nor the fact that this prompt went out.
        record = self._record or ThreadRecord(session.id)
        record.client_tools = sorted(
            {*record.client_tools, *(tool.name for tool in self._input.tools or [])}
        )
        record.sent = SentPrompt(
            turn.message_ids, turn.prompt, _count_prompts(session.snapshot(), turn.prompt)
        )
        await self._store.threads.save(self._thread.id, record)
        self._record = record

    async def _read(self, turn: Turn) -> AsyncIterator[BaseEvent]:
        async for event in turn.events():
            # State first: a tool's change reaches the client before its result.
            for snapshot in turn.state.drain():
                yield snapshot
            if isinstance(event, Ended):
                if event.error is not None and not turn.cancelled:
                    if isinstance(event.error, asyncio.CancelledError):
                        raise RuntimeError("A tool cancelled the turn") from event.error
                    if isinstance(event.error, ToolError) and self._store.checkpoints:
                        await self._record_failure(event.error, event.error.turn_id)
                    raise event.error
                return
            for translated in self.translator.feed(event):
                yield translated
        for waiting in turn.waiting.values():
            self.translator.show_call(waiting.key, waiting.name, waiting.arguments)
        for event in self.translator.take():
            yield event

    def _answer(self, turn: Turn, *, moved_on: bool) -> None:
        for waiting in list(turn.waiting.values()):
            answer: Any = None
            if waiting.kind == "approval":
                answer = self._decisions.pop(waiting.interrupt_id, None)
                if answer is not None and waiting.key[0] is not None:
                    # The runtime reports neither a subagent's denied calls nor
                    # the output of its commands, so finish those calls here.
                    if not answer:
                        self.translator.show_result(waiting.key, REJECTED)
                    elif waiting.native:
                        self.translator.show_result(waiting.key, "Approved")
            else:
                answer = self._results.get(self._shown_id(waiting))
                if answer is not None:
                    self.translator.mark_answered(waiting.key)
                elif moved_on:
                    answer = NO_RESULT
            if answer is not None and not waiting.answer.done():
                turn.waiting.pop(waiting.interrupt_id)
                waiting.answer.set_result(answer)

    def _shown_id(self, waiting: Waiting) -> str:
        return self.translator.show_call(waiting.key, waiting.name, waiting.arguments)

    async def _pause(self, turn: Turn) -> list[BaseEvent]:
        """End the run with ``turn`` waiting for the user."""
        waiting = list(turn.waiting.values())
        if self._store.checkpoints:
            # The calls are on disk: free the session, so that whichever
            # worker gets the answer can open it.
            await turn.stop()
            await self._owner._reconcile(self._thread.id, turn)
            return self._interrupt(waiting, expires=False)
        self._keep = True
        loop, owner, thread_id = asyncio.get_running_loop(), self._owner, self._thread.id

        def expire() -> None:
            task = loop.create_task(owner._expire(thread_id, turn))
            _background.add(task)
            task.add_done_callback(_background.discard)

        self._thread.expiry = loop.call_later(owner._pending_timeout, expire)
        return self._interrupt(waiting, expires=True)

    def _interrupt(self, waiting: list[Waiting], *, expires: bool) -> list[BaseEvent]:
        expires_at = None
        if expires:
            deadline = datetime.now(timezone.utc) + timedelta(
                seconds=self._owner._pending_timeout
            )
            expires_at = deadline.isoformat()
        for item in waiting:
            self._shown_id(item)
        # Calls start waiting in any order; report them as the model made them.
        waiting = sorted(waiting, key=lambda item: self.translator.call_order(item.key))
        interrupts: list[Interrupt] = []
        by_subagent: dict[str | None, list[str]] = {}
        for item in waiting:
            call_id = self._shown_id(item)
            if item.kind == "client":
                continue
            by_subagent.setdefault(item.key[0], []).append(item.interrupt_id)
            interrupts.append(
                Interrupt(
                    id=item.interrupt_id,
                    # Not "tool_call": clients answer those with a tool result.
                    reason="tool_approval",
                    message=f"Approve call to {item.name}?",
                    tool_call_id=call_id,
                    response_schema=APPROVAL_SCHEMA,
                    expires_at=expires_at,
                    metadata={"tool_name": item.name, "tool_input": _plain(item.arguments)},
                    subagent_run_id=self.translator.subagent_run_id(item.key[0]),
                )
            )
        events = self.translator.close(interrupt_ids=by_subagent)
        outcome = (
            RunFinishedInterruptOutcome(interrupts=interrupts)
            if interrupts
            else RunFinishedSuccessOutcome(
                pending_tool_call_ids=[self._shown_id(item) for item in waiting]
            )
        )
        return [*events, self._finished(outcome)]

    def _finished(self, outcome: Any) -> RunFinishedEvent:
        return RunFinishedEvent(
            thread_id=self._input.thread_id,
            run_id=self._input.run_id,
            outcome=outcome,
            usage=self.translator.usage(),
        )

    # ── A turn saved on disk ─────────────────────────────────────────────

    async def _saved_calls(self) -> _Saved | None:
        """The calls of the thread's last turn, if it was cut short on disk."""
        if self._record is None or not self._store.checkpoints:
            return None
        async with self._store.sessions.lock(self._record.session_id) as stored:
            recovery = (stored.state or {}).get("sdk_recovery")
        if recovery is None:
            return None
        self._interrupted = True
        return _Saved(recovery["turn_id"], recovery["calls"])

    async def _answer_saved(
        self, saved: _Saved, moved_on: bool, left: list[Waiting]
    ) -> AsyncIterator[BaseEvent]:
        """Apply this request's answers to the checkpoint; ``left`` gets the rest."""
        assert self._record is not None
        session_id, storage = self._record.session_id, self._store.sessions
        approvals: list[Waiting] = []
        for call_id, call in saved.calls.items():
            self.translator.adopt_call(call_id, self._input.messages)
            waiting = Waiting(
                "approval" if "approval" in call else "client",
                (None, call_id),
                saved_interrupt_id(saved.turn_id, call_id),
                call["name"],
                call["arguments"],
                asyncio.get_running_loop().create_future(),
            )
            if "output" in call:
                # Finished in a run that may have ended before saying so.
                if self._shown_id(waiting) not in self._results:
                    self.translator.show_result(
                        waiting.key, output_text(call["output"]["contentItems"])
                    )
                continue
            if waiting.kind == "approval":
                approvals.append(waiting)
                continue
            if call["name"] not in self._record.client_tools or self._is_own(call["name"]):
                raise CodexRequestError(
                    f"The tool {call['name']} was interrupted and may have run. The application "
                    "must record its outcome before this conversation can go on.",
                    code="tool_outcome_unknown",
                )
            result = self._results.get(self._shown_id(waiting))
            if result is None and not moved_on:
                left.append(waiting)
                continue
            await storage.resolve_tool(
                session_id, saved.turn_id, call_id, output=NO_RESULT if result is None else result
            )
            if result is None:
                self.translator.show_result(waiting.key, NO_RESULT)
        self._warn_unknown({saved_interrupt_id(saved.turn_id, id) for id in saved.calls})

        client_calls_left = bool(left)
        for waiting in approvals:
            decision = self._decisions.get(waiting.interrupt_id)
            call_id = waiting.key[1]
            # The SDK runs no approved call while another's outcome is open, so
            # ask for that approval again together with the open calls.
            if decision is None or (decision and client_calls_left):
                left.append(waiting)
                continue
            self._shown_id(waiting)
            for event in self.translator.take():
                yield event
            if decision:
                task = asyncio.create_task(self._run_approved(saved.turn_id, call_id))
                self._thread.approved = task
                try:
                    output = await task
                finally:
                    self._thread.approved = None
            else:
                await storage.deny_approval(session_id, saved.turn_id, call_id)
                output = REJECTED
            for snapshot in self._state.drain():
                yield snapshot
            self.translator.show_result(waiting.key, output)
            for event in self.translator.take():
                yield event
        for event in self.translator.take():
            yield event

    async def _record_failure(self, error: ToolError, turn_id: str | None) -> None:
        """Give a call whose tool raised a result, or the SDK refuses to go on."""
        assert self._record is not None and turn_id is not None
        try:
            await self._store.sessions.resolve_tool(
                self._record.session_id, turn_id, error.call_id, output=FAILED
            )
        except RunError:
            pass  # It failed before the call was made.

    async def _run_approved(self, turn_id: str, call_id: str) -> str:
        assert self._record is not None

        async def approve(request: ApprovalRequest) -> bool:
            return request.call_id == call_id

        async def unused(arguments: dict[str, Any]) -> str:
            raise AssertionError("client tools do not need approval")

        agent = self._agent(approve, unused)
        options = self._owner._session_options
        with use_shared_state(self._state):
            try:
                await agent.resume_approval(
                    self._record.session_id,
                    storage=self._store.sessions,
                    turn_id=turn_id,
                    call_id=call_id,
                    provider=options.get("provider"),
                    codex_home=options.get("codex_home"),
                )
            except ToolError as error:
                logger.exception("An approved tool failed: thread_id=%s", self._thread.id)
                await self._record_failure(error, turn_id)
        async with self._store.sessions.lock(self._record.session_id) as stored:
            output = stored.state["sdk_recovery"]["calls"][call_id]["output"]
        return output_text(output["contentItems"])

    # ── Building the request ─────────────────────────────────────────────

    def _history(self, until: Any) -> list[str]:
        """The client's conversation before the message ``until``."""
        lines: list[str] = []
        for message in self._input.messages:
            if message is until:
                break
            if message.role in ("user", "assistant") and message.content:
                text = _text(message.content, strict=False)
                lines.append(f"{message.role.capitalize()}: {text}")
        return lines

    def _is_own(self, name: str) -> bool:
        return any(getattr(tool, "name", None) == name for tool in self._owner.agent.tools)

    def _agent(self, approve: Any, client_tool: Any) -> Agent:
        """The agent in charge of the thread, prepared for this request.

        Agents it can hand off to are prepared the same way: the SDK uses each
        agent's own tools and callbacks.
        """
        prepared: dict[int, Agent] = {}
        active = self._record.active_agent if self._record is not None else None

        def prepare(agent: Agent) -> Agent:
            if id(agent) not in prepared:
                copy = self._prepare(agent, approve, client_tool)
                prepared[id(agent)] = copy  # First, since handoffs can form a cycle.
                copy.handoffs = [prepare(target) for target in agent.handoffs]
            return prepared[id(agent)]

        main = prepare(self._owner.agent)
        if active is None or active == main.name:
            return main
        for agent in prepared.values():
            if agent.name == active:
                return agent
        logger.warning("Agent %r is gone; the main agent takes over", active)
        return main

    def _prepare(self, agent: Agent, approve: Any, client_tool: Any) -> Agent:
        """A copy of ``agent`` with this request's client tools, context and callbacks."""
        own = {getattr(tool, "name", "web_search") for tool in agent.tools}
        offered: dict[str, FunctionTool] = {}
        for tool in self._input.tools or []:
            if tool.name in own or tool.name in offered:
                logger.warning("Ignoring client tool %r: the name is already used", tool.name)
                continue
            offered[tool.name] = FunctionTool(
                name=tool.name,
                description=tool.description or "",
                parameters=tool.parameters or {"type": "object", "properties": {}},
                handler=client_tool,
            )
        recorded = self._record.client_tools if self._record is not None else []
        gone = [name for name in recorded if name not in offered and name not in own]
        if self._interrupted:
            # An interrupted turn must be reopened with every tool it had.
            for name in gone:
                offered[name] = FunctionTool(
                    name=name,
                    description="",
                    parameters={"type": "object", "properties": {}},
                    handler=client_tool,
                )
            gone = []
        changes: dict[str, Any] = {
            "tools": [*agent.tools, *offered.values()],
            "retired_tools": [*agent.retired_tools, *gone],
        }
        if agent.approval_handler is None:
            changes["approval_handler"] = approve
        if agent.max_function_tool_concurrency == "auto":
            # One at a time, calls behind a waiting one would never be asked
            # about together, and a checkpoint would lose them.
            changes["max_function_tool_concurrency"] = None
        context = "\n".join(
            f"{item.description}: {item.value}"
            for item in self._input.context or []
            if item.description and item.value
        )
        if context and self._owner._context_in_instructions:
            block = f"Context from the application:\n{context}"
            if agent.instructions is None:
                # Keep the runtime's default prompt and add to it.
                changes.update(instructions=block, instructions_mode="codex")
            else:
                changes["instructions"] = f"{agent.instructions}\n\n{block}"
        return replace(agent, **changes)

    def _warn_unknown(self, known: set[str]) -> None:
        for interrupt_id in self._decisions.keys() - known:
            logger.warning(
                "Ignoring an answer to an unknown interrupt: thread_id=%s interrupt_id=%s",
                self._thread.id,
                interrupt_id,
            )


@dataclass
class _Saved:
    turn_id: str
    calls: dict[str, Any]


_background: set[asyncio.Task[None]] = set()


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


def _tool_results(input: RunAgentInput) -> dict[str, str]:
    """The client's tool results by call id.

    Only results that follow the latest call with their id: a provider can
    repeat an id, and an old result must not answer a new call.
    """
    results: dict[str, str] = {}
    for message in input.messages:
        for call in getattr(message, "tool_calls", None) or []:
            results.pop(call.id, None)
        if message.role == "tool":
            results[message.tool_call_id] = output_text(message.content)
    return results


def _count_prompts(state: Mapping[str, Any] | None, prompt: str) -> int:
    """How many user messages in a session snapshot are exactly ``prompt``."""
    return sum(
        payload.get("type") == "user_message" and payload.get("message") == prompt
        for item in (state or {}).get("items", [])
        if isinstance(payload := item.get("payload"), dict)
    )


def _describe_calls(turn: Turn) -> list[str]:
    return [
        f"{call.name}({json.dumps(call.arguments, default=str)}): "
        + (turn.outputs[key] if key in turn.outputs else "started, outcome unknown")
        for key, call in turn.calls.items()
        if key in turn.outputs or call.name not in turn.client_tools
    ]


def _lost_calls_note(calls: list[str]) -> str:
    listed = "\n".join(f"- {call}" for call in calls)
    return (
        "An earlier attempt to answer failed after it made these tool calls. Do not repeat "
        f"them unless the user asks again.\n{listed}"
    )


def _prompt(messages: list[tuple[str, str]], history: list[str]) -> str:
    text = "\n\n".join(text for _, text in messages if text.strip())
    if text and history:
        earlier = "\n\n".join(history)
        return f"Earlier conversation, as reported by the client:\n\n{earlier}\n\nUser: {text}"
    return text


def _text(content: Any, *, strict: bool) -> str:
    """Message content as text. Other parts are refused if ``strict``, else named."""
    if isinstance(content, str):
        return content
    parts = []
    for part in content or []:
        if part.type == "text":
            parts.append(part.text)
        elif strict:
            raise CodexRequestError(
                f"This agent accepts text only, not {part.type} input.", code="unsupported_input"
            )
        else:
            parts.append(f"[{part.type} not shown]")
    return "\n".join(parts)


def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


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
