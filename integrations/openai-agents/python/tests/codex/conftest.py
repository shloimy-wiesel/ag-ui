"""Runs the real Codex runtime against the SDK's scripted, loopback-only model."""

import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("openai_agents.codex", reason="needs the OpenAI Agents SDK v1 alpha")

from openai_agents.codex import Agent, function_tool  # noqa: E402
from openai_agents.codex.testing import mock_responses  # noqa: E402

from ag_ui.core import RunAgentInput, Tool, UserMessage  # noqa: E402
from ag_ui_openai_agents.codex import CodexAgent, CodexStore  # noqa: E402

from .wire import ask, check_wire, why_no_client  # noqa: E402


@pytest.fixture
def model(tmp_path: Path):
    with mock_responses(tmp_path / "codex") as script:
        yield script


@pytest.fixture
def ts_client():
    """Sends requests to the TypeScript client; skips without one."""
    if reason := why_no_client():
        pytest.skip(reason)
    return ask


ran: list[str] = []
"""What the tools did, emptied before each test."""


@pytest.fixture(autouse=True)
def _reset():
    ran.clear()


@function_tool(needs_approval=True, approval_revision="1")
def pay(amount: int) -> str:
    """Pay."""
    ran.append(f"pay {amount}")
    return f"paid {amount}"


@function_tool
async def look(item: str) -> str:
    """Look up."""
    await asyncio.sleep(0.3)
    ran.append(f"look {item}")
    return f"found {item}"


def call(name, arguments, call_id):
    return {"type": "function_call", "name": name, "arguments": arguments, "call_id": call_id}


def approve(interrupt, approved=True):
    return {
        "interruptId": interrupt.id,
        "status": "resolved",
        "payload": {"approved": approved},
    }


@pytest.fixture(params=["memory", "checkpoint"])
def make_agent(request, tmp_path):
    """Builds agents over one store, in both ways a paused turn can be kept."""
    path = tmp_path / "agent.db"
    memory = CodexStore.memory()

    def make(tools=(pay, look), **options):
        checkpoint = request.param == "checkpoint"
        store = CodexStore.sqlite(path, checkpoint_during_turn=True) if checkpoint else memory
        agent = Agent(model="test", tool_mode="direct", subagents=False, tools=list(tools))
        return CodexAgent(agent, store=store, **options)

    make.checkpoint = request.param == "checkpoint"
    return make


def failure(code="invalid_prompt"):
    yield {"type": "response.created", "response": {"id": "r"}}
    error = {"code": code, "message": "no"}
    yield {"type": "response.failed", "response": {"id": "r", "error": error}}


class Client:
    """An AG-UI client on one thread: keeps the history a real one would send back."""

    def __init__(self, agent, thread_id="thread", tools=(), name="user"):
        self.agent = agent
        self.thread_id = thread_id
        self.tools = list(tools)
        self.messages = []
        self.runs = 0
        self.name = name

    async def run(self, text=None, *, resume=None, state=None, context=None, results=None):
        for call_id, content in (results or {}).items():
            self.messages.append(
                {"id": f"tool-{call_id}", "role": "tool", "toolCallId": call_id, "content": content}
            )
        self.runs += 1
        if text is not None:
            self.messages.append(UserMessage(id=f"{self.name}-{self.runs}", content=text))
        request = RunAgentInput(
            thread_id=self.thread_id,
            run_id=f"{self.name}-run-{self.runs}",
            messages=self.messages,
            tools=self.tools,
            context=context or [],
            state=state,
            resume=resume,
        )
        events = []
        async for event in self.agent.run_streamed(request):
            events.append(event)
        check_sequence(events)
        check_wire(events)
        self._apply(events)
        return Events(events)

    def _apply(self, events):
        from ag_ui_openai_agents.codex.transcript import Transcript

        transcript = Transcript(self.request_messages())
        for event in events:
            transcript.record(event)
        self.messages = list(transcript._messages.values())

    def request_messages(self):
        return RunAgentInput(thread_id="t", run_id="r", messages=self.messages).messages


class Events(list):
    def of(self, kind):
        return [event for event in self if event.type.value == kind]

    @property
    def types(self):
        return [event.type.value for event in self]

    @property
    def text(self):
        return "".join(event.delta for event in self.of("TEXT_MESSAGE_CONTENT"))

    @property
    def outcome(self):
        assert self[-1].type.value == "RUN_FINISHED", self[-1]
        return self[-1].outcome

    @property
    def interrupts(self):
        assert self.outcome.type == "interrupt", self.outcome
        return self.outcome.interrupts

    @property
    def calls(self):
        names = {e.tool_call_id: e.tool_call_name for e in self.of("TOOL_CALL_START")}
        arguments = dict.fromkeys(names, "")
        for event in self.of("TOOL_CALL_ARGS"):
            arguments[event.tool_call_id] += event.delta
        return {id: (name, json.loads(arguments[id])) for id, name in names.items()}

    @property
    def results(self):
        return {e.tool_call_id: e.content for e in self.of("TOOL_CALL_RESULT")}


OPENERS = {
    "TEXT_MESSAGE_START": ("message_id", "TEXT_MESSAGE_END"),
    "REASONING_START": ("message_id", "REASONING_END"),
    "REASONING_MESSAGE_START": ("message_id", "REASONING_MESSAGE_END"),
    "TOOL_CALL_START": ("tool_call_id", "TOOL_CALL_END"),
    "SUBAGENT_STARTED": ("subagent_run_id", "SUBAGENT_FINISHED"),
}


def check_sequence(events):
    """The AG-UI ordering rules a client enforces."""
    assert events[0].type.value == "RUN_STARTED"
    assert events[-1].type.value in ("RUN_FINISHED", "RUN_ERROR")
    open_, closers = set(), {end: field for field, end in OPENERS.values()}
    for event in events:
        kind = event.type.value
        if kind in OPENERS:
            item = (OPENERS[kind][1], getattr(event, OPENERS[kind][0]))
            assert item not in open_, f"opened twice: {item}"
            open_.add(item)
        elif kind == "SUBAGENT_ERROR":
            open_.remove(("SUBAGENT_FINISHED", event.subagent_run_id))
        elif kind in closers:
            open_.remove((kind, getattr(event, closers[kind])))
    assert not open_, f"left open: {open_}"


def client_tool(name="pick_color"):
    return Tool(
        name=name,
        description="Ask the user for a color.",
        parameters={"type": "object", "properties": {"hint": {"type": "string"}}},
    )


def outputs(request):
    """Tool results in a model request, by call id."""
    found = {}
    for item in request["input"]:
        if item.get("type") in ("function_call_output", "custom_tool_call_output"):
            output = item["output"]
            if isinstance(output, list):
                output = "".join(part.get("text", "") for part in output)
            found[item["call_id"]] = output
    return found


def prompts(request):
    """User texts in a model request, without the runtime's own context."""
    texts = [
        part["text"]
        for item in request["input"]
        if item.get("role") == "user"
        for part in item["content"]
        if "text" in part
    ]
    return [text for text in texts if not text.startswith("<")]


def run(coroutine):
    return asyncio.run(asyncio.wait_for(coroutine, 60))
