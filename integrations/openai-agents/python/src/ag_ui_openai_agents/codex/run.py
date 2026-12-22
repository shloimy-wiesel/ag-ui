"""One AG-UI run: takes a request to the thread's turn, and its events back."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from openai_agents.codex import (
    Agent,
    ApprovalRequest,
    FunctionTool,
    RunError,
    RunHooks,
    Session,
    ToolError,
)

from ag_ui.core import (
    BaseEvent,
    Interrupt,
    Message,
    RunAgentInput,
    RunFinishedCancelledOutcome,
    RunFinishedEvent,
    RunFinishedInterruptOutcome,
    RunFinishedSuccessOutcome,
)

from ..approvals import APPROVAL_SCHEMA, is_approved
from ..state import SharedState, use_shared_state
from ._sdk import SavedCall, SavedTurn, fingerprint, saved_turn
from .events import CodexEventTranslator, output_text
from .history import HistoryEntry, as_text, entries, message_text, new_messages
from .store import SentPrompt, ThreadRecord
from .turn import Ended, Turn, Waiting, saved_interrupt_id

if TYPE_CHECKING:
    from .agent import CodexAgent

logger = logging.getLogger(__name__)

NO_RESULT = "The user moved on without answering this tool call."
"""Result of a client tool call when a new message arrives instead of its result."""

REJECTED = "Rejected by application"
"""Result of a denied call; the SDK's own text."""

FAILED = "The tool raised an error. It may have had an effect."
"""Result of a saved call whose tool raised. The exception is only logged."""

APPROVED = "Approved"
"""Shown for a call that ran after its approval if the SDK does not report its output."""

CONTINUE = "The last turn was cut short. Its tool calls now have results. Continue."
"""Prompt that goes on after a saved pause. The SDK needs one to start a turn."""


class CodexRequestError(Exception):
    """A request this agent cannot run. The message is safe to show the client."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


class _Cancelled(Exception):
    """The application stopped this run."""


class Thread:
    """Per-thread state in this process."""

    def __init__(self, id: str) -> None:
        self.id = id
        self.lock = asyncio.Lock()
        self.guard: AsyncExitStack | None = None
        """The lock that keeps other workers out."""
        self.users = 0
        self.turn: Turn | None = None
        self.translator: CodexEventTranslator | None = None
        self.expiry: asyncio.TimerHandle | None = None
        self.run: Run | None = None
        """The run that uses the thread now."""

    @property
    def parked(self) -> bool:
        return self.expiry is not None

    def unpark(self) -> Turn | None:
        if self.expiry is None:
            return None
        self.expiry.cancel()
        self.expiry = None
        return self.turn


class Run:
    """One AG-UI run."""

    def __init__(self, owner: CodexAgent, thread: Thread, input: RunAgentInput) -> None:
        self._owner = owner
        self._thread = thread
        self._input = input
        self._store = owner._store
        self._record: ThreadRecord | None = None
        self._state = SharedState(input.state)
        self._interrupted = False
        """Whether the thread's last turn was cut short, with its calls on disk."""
        self._results = _tool_results(input)
        self._decisions: dict[str, bool] = {}
        self._stopped = False
        self._approved: asyncio.Task[str] | None = None
        """A saved call that was approved and runs before its turn goes on."""
        self.over = False
        """Whether nothing is left to run, only events to send."""
        self.translator = thread.translator or self._new_translator()

    def _new_translator(self) -> CodexEventTranslator:
        owner = self._owner
        return CodexEventTranslator(
            # After a handoff another agent's model answers.
            model=None if owner.agent.handoffs else owner.agent.model,
            subagent_events=owner._subagent_events,
            activities=owner._activities,
            hidden_tools=frozenset() if owner._activities else owner._runtime_tools,
        )

    async def cancel(self) -> bool:
        """Stop what runs, and start nothing more. False if the run has just finished.

        A turn that waits for the user is dropped once this run lets go of it.
        """
        if self.over and not self._thread.parked:
            return False
        self._stopped = True
        if self._approved is not None:
            self._approved.cancel()
            await asyncio.wait([self._approved])
        elif self._thread.turn is not None and not self._thread.parked:
            await self._thread.turn.cancel()
        return True

    def _check_stopped(self) -> None:
        if self._stopped:
            raise _Cancelled

    async def release(self) -> None:
        """Let go of the thread, stopping the turn unless it waits for the user."""
        thread, turn = self._thread, self._thread.turn
        if thread.parked:  # By this run, or it never took the turn over.
            if self._stopped:
                await self._owner._drop_parked(thread)
            thread.run = None  # From here on, cancel() has to see to the turn.
            return
        thread.turn = thread.translator = None
        if turn is not None:
            await turn.stop()
            await self._owner._reconcile(thread.id, turn)

    async def events(self) -> AsyncIterator[BaseEvent]:
        """Answer the request."""
        try:
            async for event in self._events():
                yield event
        except _Cancelled:
            self.over = True
            await self._owner._drop_parked(self._thread)  # If it was not taken over yet.
            for event in self.translator.close():
                yield event
            yield self._finished(RunFinishedCancelledOutcome())

    async def _events(self) -> AsyncIterator[BaseEvent]:
        thread, owner = self._thread, self._owner
        self._decisions = _decisions(self._input)
        saved: SavedTurn | None = None
        if thread.parked:
            self._record = await self._store.threads.load(thread.id)
            asked = thread.turn.messages if thread.turn is not None else []
        else:
            self._record = await owner._reconcile(thread.id)
            asked = []
            saved = await self._saved_turn()
        history = self._record.history if self._record is not None else []
        new = new_messages([*history, *asked], self._input.messages)

        if new == [] and saved is None and not thread.parked:
            if self._decisions:
                if any(self._decisions.values()):
                    raise CodexRequestError(
                        "Nothing is waiting for this answer. It was already given, or it expired.",
                        code="interrupt_not_found",
                    )
                # How a client gets past an approval that expired.
                self._warn_unknown(set())
                self.over = True
                yield self._finished(RunFinishedSuccessOutcome())
                return
            if history and entries(self._input.messages)[-1:] == history[-1:]:
                new = None  # Its last message has no answer: ask it again.
        if new is None:
            await self._start_over(saved)
            saved = None
        if saved is None and not thread.parked and not (self._record and self._record.history):
            # The session is empty or new, so pass on the client's conversation.
            prompt, asks = self._whole_conversation(retry=self._record is not None)
            new = []
        else:
            new = new or []
            if not new and saved is None and not thread.parked:
                raise _no_new_message()
            told = self._told() if self._store.checkpoints else []
            prompt = self._prompt(new, told=told)
            ids = {message.id for message in [*told, *new]}
            asks = entries(m for m in self._input.messages if m.id in ids)
        for event in self.translator.begin_run(self._input.messages):
            yield event

        self._check_stopped()
        turn = thread.unpark()
        if turn is not None:
            self._state = turn.state
            if self._input.state is not None:
                turn.state.set(self._input.state)
                turn.state.drain()  # The client already has it.
            self._answer(turn, moved_on=bool(new))
            self._warn_unknown(set())
        else:
            if saved is not None:
                left: list[Waiting] = []
                async for event in self._answer_saved(saved, bool(new), left):
                    yield event
                self._check_stopped()
                if left:
                    self.over = True
                    for event in self._interrupt(left, expires=False):
                        yield event
                    return
            turn = self._start(prompt, asks)
            new = []

        while True:
            async for event in self._read(turn):
                yield event
            if turn.cancelled and not turn.completed:
                raise _Cancelled
            if turn.waiting:
                self.over = True
                for event in await self._pause(turn):
                    yield event
                return
            thread.turn = None
            self.over = not new
            self._record = await owner._reconcile(
                thread.id, turn, completed=True, history=None if new else self._history_now(turn)
            )
            if turn.cancelled:  # Too late, but it is what the application asked for.
                raise _Cancelled
            for event in self.translator.close():
                yield event
            if not new:
                break
            # Sent along with an answer: ask it once the answered turn is done.
            self._interrupted = False
            self.translator.begin_turn()
            turn, new = self._start(self._prompt(new), entries(new)), []

        yield self._finished(RunFinishedSuccessOutcome())

    def _history_now(self, turn: Turn) -> list[HistoryEntry]:
        """The conversation as the client has it once the turn is done."""
        shown = entries(self.translator.messages)
        known = self._record.history if self._record is not None else []
        if entries(self._input.messages):
            return shown
        ids = {entry.id for entry in known}
        asked = [entry for entry in turn.messages if entry.id not in ids]
        return [*known, *asked, *shown]  # The request showed none of it.

    async def _start_over(self, saved: SavedTurn | None) -> None:
        """Leave the session for a new one: the client changed the conversation."""
        record, turn = self._record, self._thread.turn
        assert record is not None
        if record.last_run_id == self._input.run_id:
            raise CodexRequestError("This run was already answered.", code="no_new_message")
        if any(self._decisions.values()):
            raise CodexRequestError(
                "The conversation was changed after this approval was asked for. Nothing was run.",
                code="history_changed",
            )
        if saved is not None:
            self._check_outcomes(saved)
            pending = {
                saved_interrupt_id(saved.turn_id, call_id)
                for call_id, call in saved.calls.items()
                if call.needs_approval
            }
        else:
            pending = {
                waiting.interrupt_id
                for waiting in (turn.waiting.values() if turn is not None else [])
                if waiting.kind == "approval"
            }
        if pending - self._decisions.keys():
            raise CodexRequestError(
                "An approval is still open. Answer or cancel it before changing the conversation. "
                "To be asked again, send the conversation unchanged.",
                code="interrupt_open",
            )
        self._whole_conversation()  # Fails if there is nothing to answer.
        logger.info("The client changed the conversation: thread_id=%s", self._thread.id)
        if turn is not None:
            await self._owner._drop_parked(self._thread)
            self.translator = self._new_translator()
        self._record = None

    def _whole_conversation(self, *, retry: bool = False) -> tuple[str, list[HistoryEntry]]:
        """The prompt that passes on all the client sent, and the messages in it.

        Args:
            retry: The thread's first turn failed, so its partial answer may follow.
        """
        shown = [m for m in self._input.messages if m.role in ("user", "assistant", "tool")]
        while retry and shown and shown[-1].role == "assistant" and not shown[-1].tool_calls:
            shown.pop()
        # It must end with something to answer: a message, or a client tool's result.
        if not entries(shown) or shown[-1].role == "assistant":
            raise _no_new_message()
        asks = shown[-1:] if shown[-1].role == "user" else []
        earlier = as_text(shown[: len(shown) - len(asks)])
        return self._prompt(asks, earlier=earlier), entries(shown)

    def _told(self) -> list[Message]:
        """Texts of the assistant that the session lacks.

        A checkpoint keeps the calls of a turn that was cut short, not its texts.
        """
        known = {entry.id for entry in self._record.history} if self._record else set()
        unknown: list[Message] = []
        for message in self._input.messages:
            if message.id in known:
                unknown = []
            elif message.role == "assistant" and entries([message]):
                unknown.append(message)
        return unknown

    # ── The live turn ────────────────────────────────────────────────────

    def _prompt(
        self,
        messages: Sequence[Message],
        *,
        earlier: Sequence[str] = (),
        told: Sequence[Message] = (),
    ) -> str:
        texts = [message_text(message.content) for message in messages]
        prompt = "\n\n".join(text for text in texts if text.strip())
        if earlier:
            lines = "\n\n".join(earlier)
            prompt = f"User: {prompt}" if messages else "Continue from here."
            prompt = f"Earlier conversation, as reported by the client:\n\n{lines}\n\n{prompt}"
        elif told:
            lines = "\n\n".join(message_text(message.content) for message in told)
            prompt = f"You had already told the user:\n\n{lines}\n\n{prompt or CONTINUE}"
        lost = self._record.lost_calls if self._record is not None else []
        if lost:
            prompt = f"{_lost_calls_note(lost)}\n\n{prompt}"
        return prompt or CONTINUE

    def _start(self, prompt: str, messages: list[HistoryEntry]) -> Turn:
        self._check_stopped()
        owner = self._owner
        turn = Turn(
            open_session=self._open_session,
            prompt=prompt,
            messages=messages,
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
        record.sent = SentPrompt(turn.messages, fingerprint(session.snapshot()))
        record.last_run_id = self._input.run_id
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
            deadline = datetime.now(timezone.utc) + timedelta(seconds=self._owner._pending_timeout)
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

    async def _saved_turn(self) -> SavedTurn | None:
        """The thread's last turn, if it was cut short on disk."""
        if self._record is None or not self._store.checkpoints:
            return None
        async with self._store.sessions.lock(self._record.session_id) as stored:
            saved = saved_turn(stored.state)
        self._interrupted = saved is not None
        return saved

    def _check_outcomes(self, saved: SavedTurn) -> None:
        """Refuse to go on past a server tool that may or may not have run."""
        assert self._record is not None
        for call in saved.calls.values():
            unfinished = call.output is None and not call.needs_approval
            if unfinished and not self._is_client_tool(call):
                raise CodexRequestError(
                    f"The tool {call.name} was interrupted and may have run. The application "
                    "must record its outcome before this conversation can go on.",
                    code="tool_outcome_unknown",
                )

    def _is_client_tool(self, call: SavedCall) -> bool:
        assert self._record is not None
        own = any(getattr(tool, "name", None) == call.name for tool in self._owner.agent.tools)
        return call.name in self._record.client_tools and not own

    async def _answer_saved(
        self, saved: SavedTurn, moved_on: bool, left: list[Waiting]
    ) -> AsyncIterator[BaseEvent]:
        """Apply this request's answers to the checkpoint; ``left`` gets the rest."""
        assert self._record is not None
        session_id, storage = self._record.session_id, self._store.sessions
        self._check_outcomes(saved)
        approvals: list[Waiting] = []
        for call_id, call in saved.calls.items():
            self.translator.adopt_call(call_id, self._input.messages)
            waiting = Waiting(
                "approval" if call.needs_approval else "client",
                (None, call_id),
                saved_interrupt_id(saved.turn_id, call_id),
                call.name,
                call.arguments,
                asyncio.get_running_loop().create_future(),
            )
            if call.output is not None:
                # Finished in a run that may have ended before saying so.
                if self._shown_id(waiting) not in self._results:
                    self.translator.show_result(waiting.key, output_text(call.output))
                continue
            if waiting.kind == "approval":
                approvals.append(waiting)
                continue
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
            self._check_stopped()
            if decision:
                task = asyncio.create_task(self._run_approved(saved.turn_id, call_id))
                self._approved = task
                try:
                    output = await task
                except asyncio.CancelledError:
                    if self._stopped:
                        raise _Cancelled from None
                    raise
                finally:
                    self._approved = None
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
            saved = saved_turn(stored.state)
        call = saved.calls.get(call_id) if saved is not None else None
        # It has run, so this must not fail.
        return output_text(call.output) if call is not None and call.output else APPROVED

    # ── Building the request ─────────────────────────────────────────────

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
        own = {
            tool.name if isinstance(tool, FunctionTool) else "web_search" for tool in agent.tools
        }
        taken = own | self._owner._runtime_tools
        offered: dict[str, FunctionTool] = {}
        for tool in self._input.tools or []:
            if tool.name in taken or tool.name in offered:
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


_background: set[asyncio.Task[None]] = set()


def _no_new_message() -> CodexRequestError:
    return CodexRequestError("The request has no new user message.", code="no_new_message")


def _decisions(input: RunAgentInput) -> dict[str, bool]:
    """Whether each answered interrupt was approved.

    Raises:
        CodexRequestError: An answer is not one, or two contradict each other.
    """
    decisions: dict[str, bool] = {}
    for entry in input.resume or []:
        approved = entry.status == "resolved" and is_approved(entry.payload)
        if entry.status == "resolved" and not (
            isinstance(entry.payload, Mapping) and isinstance(entry.payload.get("approved"), bool)
        ):
            raise CodexRequestError(
                'An approval is answered with {"approved": true} or {"approved": false}.',
                code="invalid_resume",
            )
        if decisions.setdefault(entry.interrupt_id, approved) != approved:
            raise CodexRequestError(
                "The request both approves and denies the same call.", code="invalid_resume"
            )
    return decisions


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


def describe_calls(turn: Turn) -> list[str]:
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


def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))
