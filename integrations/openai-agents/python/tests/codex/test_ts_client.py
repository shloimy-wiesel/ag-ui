"""The TypeScript HttpAgent against the FastAPI endpoint, over a real socket."""

import asyncio
import threading
import time
from contextlib import asynccontextmanager

import pytest

from .conftest import client_tool, outputs

import uvicorn
from fastapi import FastAPI
from openai_agents.codex import Agent, function_tool

from ag_ui_openai_agents.codex import CodexAgent, add_codex_fastapi_endpoint

ran: list[str] = []
stopped = threading.Event()


@function_tool(needs_approval=True, approval_revision="1")
def pay(amount: int) -> str:
    ran.append(f"pay {amount}")
    return f"paid {amount}"


@function_tool
async def slow() -> str:
    ran.append("slow")
    try:
        await asyncio.sleep(60)
    finally:
        stopped.set()


@pytest.fixture
def serve(ts_client, model):
    ran.clear()
    stopped.clear()
    agent = CodexAgent(Agent(model="test", tool_mode="direct", subagents=False, tools=[pay, slow]))

    @asynccontextmanager
    async def lifespan(app):
        yield
        await agent.aclose()

    app = FastAPI(lifespan=lifespan)
    add_codex_fastapi_endpoint(app, agent, "/agent")
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
    runner = threading.Thread(target=server.run, daemon=True)
    runner.start()
    while not server.started:
        assert runner.is_alive()
        time.sleep(0.01)
    url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/agent"

    def ask(text=None, thread="t", messages=(), abort_on=None, **run):
        messages = [*messages]
        if text:
            messages.append({"id": f"u-{text}", "role": "user", "content": text})
        return ts_client(
            {"url": url, "thread": thread, "messages": messages, "abortOn": abort_on, "run": run}
        )

    yield ask
    server.should_exit = True
    runner.join(20)
    assert not runner.is_alive()


def kinds(reply):
    return [event["type"] for event in reply["events"]]


def test_history_continues_across_runs(serve, model):
    model.reply("Hello")
    model.reply("Again")
    first, second = serve("hi"), serve("more")
    assert (first["error"], second["error"]) == (None, None)
    assert [m["role"] for m in second["messages"]] == ["user", "assistant"] * 2
    assert second["messages"][-1]["content"] == "Again"


@pytest.mark.parametrize("approved", [True, False])
def test_approval(serve, model, approved):
    model.call("pay", {"amount": 5}, call_id="c1")
    model.reply("done")
    [interrupt] = serve("buy")["interrupts"]
    assert ran == []
    # The client itself refuses to go on without answering.
    assert "pending interrupt" in serve()["error"]
    answer = {
        "interruptId": interrupt["id"],
        "status": "resolved",
        "payload": {"approved": approved},
    }
    reply = serve(resume=[answer])
    assert reply["error"] is None and reply["interrupts"] == []
    assert ran == (["pay 5"] if approved else [])


def test_client_tool(serve, model):
    model.call("pick_color", {"hint": "x"}, call_id="c1")
    model.reply("blue it is")
    tools = [client_tool().model_dump(by_alias=True, exclude_none=True)]
    assert "TOOL_CALL_END" in kinds(serve("go", tools=tools))
    result = {"id": "tool-1", "role": "tool", "toolCallId": "c1", "content": "blue"}
    reply = serve(messages=[result], tools=tools)
    assert reply["error"] is None and reply["messages"][-1]["content"] == "blue it is"
    assert outputs(model.requests[-1])["c1"] == "blue"


def test_abort_stops_the_tool(serve, model):
    model.call("slow", {}, call_id="c1")
    model.reply("next")
    serve("first", abort_on="TOOL_CALL_END")
    # Answered only once the first turn has ended.
    reply = serve("second")
    assert reply["error"] is None and kinds(reply)[-1] == "RUN_FINISHED"
    # The abort can also come before the tool has started.
    assert stopped.is_set() or "slow" not in ran
