"""Approvals and client tools: pausing a turn and going on in a later request."""

import asyncio

import pytest

from .conftest import Client, client_tool, outputs, prompts, run

from openai_agents.codex import Agent, LocalEnvironment, function_tool

from ag_ui_openai_agents import shared_state
from ag_ui_openai_agents.codex import CodexAgent, CodexStore

ran: list[str] = []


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


def test_approved_call_runs_once(model, make_agent):
    model.call("pay", {"amount": 5}, call_id="c1")
    model.reply("thanks")

    async def scenario():
        client = Client(make_agent())
        paused = await client.run("buy")
        [interrupt] = paused.interrupts
        assert interrupt.tool_call_id == "c1" and interrupt.reason == "tool_approval"
        assert interrupt.metadata == {"tool_name": "pay", "tool_input": {"amount": 5}}
        assert (interrupt.expires_at is None) == make_agent.checkpoint
        assert paused.results == {} and ran == []
        resumed = await client.run(resume=[approve(interrupt)])
        assert resumed.calls == {}
        assert resumed.results == {"c1": "paid 5"}
        assert resumed.text == "thanks"
        assert resumed.outcome.type == "success"
        # Sending the same answer again does nothing.
        again = await client.run(resume=[approve(interrupt)])
        assert again[-1].code == "interrupt_not_found"

    run(scenario())
    assert ran == ["pay 5"]
    assert outputs(model.requests[1]) == {"c1": "paid 5"}


@pytest.mark.parametrize(
    "answer",
    [
        {"status": "resolved", "payload": {"approved": False}},
        {"status": "resolved", "payload": {"approved": "true"}},
        {"status": "cancelled"},
    ],
)
def test_anything_but_true_denies(model, make_agent, answer):
    model.call("pay", {"amount": 5}, call_id="c1")
    model.reply("ok")

    async def scenario():
        client = Client(make_agent())
        [interrupt] = (await client.run("buy")).interrupts
        return await client.run(resume=[{"interruptId": interrupt.id, **answer}])

    events = run(scenario())
    assert ran == []
    assert events.results == {"c1": "Rejected by application"}
    assert events.text == "ok"


def test_client_tool_result_comes_from_the_client(model, make_agent):
    model.call("pick_color", {"hint": "warm"}, call_id="b1")
    model.reply("red it is")

    async def scenario():
        client = Client(make_agent(), tools=[client_tool()])
        paused = await client.run("paint")
        assert paused.calls == {"b1": ("pick_color", {"hint": "warm"})}
        assert paused.outcome.type == "success"
        assert paused.outcome.pending_tool_call_ids == ["b1"]
        resumed = await client.run(results={"b1": "red"})
        assert resumed.results == {}  # The client has it already.
        assert resumed.text == "red it is"

    run(scenario())
    assert outputs(model.requests[1]) == {"b1": "red"}


def test_a_mixed_batch_keeps_every_call(model, make_agent):
    model.respond(
        call("pay", '{"amount": 1}', "c1"),
        call("look", '{"item": "x"}', "l1"),
        call("pick_color", "{}", "b1"),
        call("pay", '{"amount": 2}', "c2"),
        call("pick_color", "{}", "b2"),
    )
    model.reply("done")

    async def scenario():
        client = Client(make_agent(), tools=[client_tool()])
        paused = await client.run("go")
        assert [i.tool_call_id for i in paused.interrupts] == ["c1", "c2"]
        assert ran == ["look x"]
        first, second = paused.interrupts
        return await client.run(
            results={"b1": "red", "b2": "blue"},
            resume=[approve(first), approve(second, False)],
        )

    events = run(scenario())
    assert events.text == "done"
    assert ran == ["look x", "pay 1"]
    assert outputs(model.requests[1]) == {
        "c1": "paid 1",
        "l1": "found x",
        "b1": "red",
        "c2": "Rejected by application",
        "b2": "blue",
    }


def test_an_unknown_tool_in_the_batch_does_not_hang(model, make_agent):
    # The runtime runs an unknown call alone: later calls can stay blocked
    # behind the approval, and are then asked about in the next run (in
    # memory) or reported to the model as not run (from a checkpoint).
    model.respond(
        call("pay", '{"amount": 1}', "c1"),
        call("nope", "{}", "u1"),
        call("pay", '{"amount": 2}', "c2"),
    )
    model.reply("done")

    async def scenario():
        client = Client(make_agent())
        events = await client.run("go")
        while events.outcome.type == "interrupt":
            events = await client.run(resume=[approve(i) for i in events.interrupts])
        return events

    assert run(scenario()).text == "done"
    assert ran and len(ran) == len(set(ran))
    if not make_agent.checkpoint:
        assert sorted(ran) == ["pay 1", "pay 2"]


def test_an_undecided_approval_is_asked_again(model, make_agent):
    model.respond(call("pay", '{"amount": 1}', "c1"), call("pay", '{"amount": 2}', "c2"))
    model.reply("done")
    model.reply("sure")

    async def scenario():
        client = Client(make_agent())
        first, second = (await client.run("go")).interrupts
        # A new message does not count as a decision, and is not lost.
        paused = await client.run("also this", resume=[approve(first)])
        [second] = paused.interrupts
        assert second.tool_call_id == "c2"
        assert ran == ["pay 1"]
        assert len(model.requests) == 1
        return await client.run(resume=[approve(second)])

    events = run(scenario())
    assert events.outcome.type == "success"
    assert ran == ["pay 1", "pay 2"]
    assert prompts(model.requests[-1])[-1] == "also this"
    # In memory the turn finishes before the new message is asked.
    model._replies.clear()


def test_a_new_message_abandons_a_client_tool(model, make_agent):
    model.call("pick_color", {}, call_id="b1")
    model.reply("fine")
    model.reply("sure")

    async def scenario():
        client = Client(make_agent(), tools=[client_tool()])
        await client.run("paint")
        return await client.run("never mind")

    events = run(scenario())
    assert events.results == {"b1": "The user moved on without answering this tool call."}
    assert prompts(model.requests[-1])[-1] == "never mind"
    model._replies.clear()


def test_state_changes_of_an_approved_tool_stream(model, make_agent):
    @function_tool(needs_approval=True, approval_revision="1")
    def add_item(name: str) -> str:
        shared_state().update(items=[*shared_state().value["items"], name])
        return "added"

    model.call("add_item", {"name": "b"}, call_id="c1")
    model.reply("done")

    async def scenario():
        client = Client(make_agent([add_item]))
        [interrupt] = (await client.run("go", state={"items": []})).interrupts
        return await client.run(resume=[approve(interrupt)], state={"items": ["a"]})

    [snapshot] = run(scenario()).of("STATE_SNAPSHOT")
    assert snapshot.snapshot == {"items": ["a", "b"]}


def test_client_tools_can_change_between_requests(model, make_agent):
    model.call("pick_color", {}, call_id="b1")
    model.reply("one")
    model.reply("two")

    async def scenario():
        client = Client(make_agent(), tools=[client_tool()])
        await client.run("first")
        client.tools = []
        assert (await client.run(results={"b1": "red"})).text == "one"
        return await client.run("second")

    assert run(scenario()).text == "two"


def test_cancel_while_waiting(model, make_agent):
    model.call("pay", {"amount": 5}, call_id="c1")

    async def scenario():
        agent = make_agent()
        client = Client(agent)
        await client.run("buy")
        assert await agent.cancel("thread") is not make_agent.checkpoint
        assert not agent._threads
        await agent.aclose()

    run(scenario())
    assert ran == []


def failure(code="invalid_prompt"):
    yield {"type": "response.created", "response": {"id": "r"}}
    error = {"code": code, "message": "no"}
    yield {"type": "response.failed", "response": {"id": "r", "error": error}}


def test_an_answer_can_be_retried_after_the_model_fails(model, make_agent):
    model.call("pick_color", {}, call_id="b1")
    model.events(*failure())
    model.reply("red it is")

    async def scenario():
        client = Client(make_agent(), tools=[client_tool()])
        await client.run("paint")
        assert (await client.run(results={"b1": "red"}))[-1].type.value == "RUN_ERROR"
        return await client.run()

    assert run(scenario()).text == "red it is"


def test_an_old_answer_does_not_approve_a_call_with_a_repeated_id(model, make_agent):
    model.call("pay", {"amount": 5}, call_id="same")
    model.call("pay", {"amount": 500}, call_id="same")

    async def scenario():
        agent = make_agent()
        client = Client(agent)
        [first] = (await client.run("buy")).interrupts
        [second] = (await client.run(resume=[approve(first)])).interrupts
        assert second.metadata["tool_input"] == {"amount": 500}
        again = await client.run(resume=[approve(first)])
        assert len(again.interrupts) == 1
        await agent.aclose()

    run(scenario())
    assert ran == ["pay 5"]


def test_an_old_result_does_not_answer_a_client_call_with_a_repeated_id(model, make_agent):
    model.call("pick_color", {}, call_id="same")
    model.reply("one")
    model.respond(call("pick_color", "{}", "same"), call("pay", '{"amount": 1}', "c1"))
    model.reply("two")

    async def scenario():
        client = Client(make_agent(), tools=[client_tool()])
        await client.run("first")
        await client.run(results={"same": "OLD"})
        paused = await client.run("second")
        [call_id] = [id for id, (name, _) in paused.calls.items() if name == "pick_color"]
        assert call_id != "same"
        [interrupt] = paused.interrupts
        waiting = await client.run(resume=[approve(interrupt)])
        assert "TEXT_MESSAGE_START" not in waiting.types
        resume = [approve(i) for i in getattr(waiting.outcome, "interrupts", None) or []]
        return await client.run(results={call_id: "NEW"}, resume=resume)

    assert run(scenario()).text == "two"
    assert outputs(model.requests[-1])["same"] == "NEW"


def test_a_refused_request_leaves_the_pause_alone(model, make_agent):
    model.call("pay", {"amount": 5}, call_id="c1")
    model.reply("thanks")

    async def scenario():
        client = Client(make_agent())
        [interrupt] = (await client.run("buy")).interrupts
        image = {"type": "image", "source": {"type": "url", "value": "https://example.com/a"}}
        client.messages.append({"id": "img", "role": "user", "content": [image]})
        assert (await client.run())[-1].code == "unsupported_input"
        client.messages.pop()
        return await client.run(resume=[approve(interrupt)])

    assert run(scenario()).results == {"c1": "paid 5"}


def test_cancel_stops_an_approved_tool(model, make_agent):
    started = asyncio.Event()

    @function_tool(needs_approval=True, approval_revision="1")
    async def ship() -> str:
        ran.append("start")
        started.set()
        await asyncio.sleep(60)
        return "shipped"

    model.call("ship", {}, call_id="c1")

    async def scenario():
        agent = make_agent([ship])
        client = Client(agent)
        [interrupt] = (await client.run("go")).interrupts
        task = asyncio.create_task(client.run(resume=[approve(interrupt)]))
        await started.wait()
        assert await agent.cancel("thread")
        assert (await task).outcome.type == "cancelled"
        assert not agent._threads

    run(scenario())
    assert len(model.requests) == 1


@pytest.mark.parametrize("approval", [True, False])
def test_a_tool_that_raises_does_not_block_the_thread(model, make_agent, approval):
    options = {"needs_approval": True, "approval_revision": "1"} if approval else {}

    @function_tool(**options)
    def broken() -> str:
        raise ValueError("password=hunter2")

    model.call("broken", {}, call_id="c1")
    model.reply("next")

    async def scenario():
        client = Client(make_agent([broken]))
        events = await client.run("go")
        if approval:
            events = await client.run(resume=[approve(events.interrupts[0])])
        assert "hunter2" not in str(events)
        if events[-1].type.value == "RUN_ERROR":
            events = await client.run("again")
        return events

    assert run(scenario()).text == "next"


# ── Checkpoints ──────────────────────────────────────────────────────────


def durable(path, tools=(pay, look)):
    agent = Agent(model="test", tool_mode="direct", subagents=False, tools=list(tools))
    return CodexAgent(agent, store=CodexStore.sqlite(path, checkpoint_during_turn=True))


def test_a_checkpointed_pause_survives_a_restart(model, tmp_path):
    model.respond(
        call("pay", '{"amount": 1}', "c1"),
        call("look", '{"item": "x"}', "l1"),
        call("pick_color", "{}", "b1"),
    )
    model.reply("done")
    client = Client(None, tools=[client_tool()])
    paused = []

    async def before():
        client.agent = durable(tmp_path / "agent.db")
        paused.extend((await client.run("go")).interrupts)

    async def after():
        # New agent, storage and event loop, as in another process.
        client.agent = durable(tmp_path / "agent.db")
        return await client.run(results={"b1": "red"}, resume=[approve(paused[0])])

    run(before())
    events = run(after())
    assert events.text == "done" and ran == ["look x", "pay 1"]
    assert outputs(model.requests[1]) == {"c1": "paid 1", "l1": "found x", "b1": "red"}


def test_approvals_wait_for_open_client_calls_on_disk(model, tmp_path):
    model.respond(call("pay", '{"amount": 1}', "c1"), call("pick_color", "{}", "b1"))
    model.reply("done")

    async def scenario():
        client = Client(durable(tmp_path / "agent.db"), tools=[client_tool()])
        [interrupt] = (await client.run("go")).interrupts
        # The SDK cannot run c1 while b1 is open, so it is asked again.
        again = await client.run(resume=[approve(interrupt)])
        assert [i.tool_call_id for i in again.interrupts] == ["c1"] and ran == []
        assert again.calls == {}
        return await client.run(results={"b1": "red"}, resume=[approve(interrupt)])

    assert run(scenario()).text == "done"
    assert ran == ["pay 1"]


def test_an_interrupted_server_tool_needs_the_application(model, tmp_path):
    started = asyncio.Event()

    @function_tool
    async def ship() -> str:
        started.set()
        await asyncio.sleep(60)
        return "shipped"

    model.call("ship", {}, call_id="c1")
    model.reply("done")

    async def scenario():
        agent = durable(tmp_path / "agent.db", [ship])
        client = Client(agent)
        task = asyncio.create_task(client.run("go"))
        await started.wait()
        await agent.cancel("thread")
        assert (await task).outcome.type == "cancelled"
        refused = await client.run("again")
        assert refused[-1].code == "tool_outcome_unknown"

    run(scenario())
    model._replies.clear()


def test_a_prompt_saved_before_a_crash_is_not_sent_again(model, tmp_path):
    path = tmp_path / "agent.db"
    started = asyncio.Event()

    @function_tool
    async def ship() -> str:
        started.set()
        await asyncio.sleep(60)
        return ""

    model.call("ship", {}, call_id="c1")
    model.reply("done")
    client = Client(None)

    async def crash():
        client.agent = durable(path, [ship])
        task = asyncio.create_task(client.run("ship it"))
        await started.wait()
        # What a killed process leaves behind: nothing after this point.
        record = await client.agent._store.threads.load("thread")
        assert record.sent is not None and record.seen_messages == []
        await client.agent.cancel("thread")
        await task
        await client.agent._store.threads.save("thread", record)
        return record.session_id

    async def recover(session_id):
        client.agent = durable(path, [ship])
        refused = await client.run("status?")
        assert refused[-1].code == "tool_outcome_unknown"
        storage = client.agent._store.sessions
        async with storage.lock(session_id) as stored:
            turn_id = stored.state["sdk_recovery"]["turn_id"]
        await storage.resolve_tool(session_id, turn_id, "c1", output="shipped")
        return await client.run()

    session_id = run(crash())
    assert run(recover(session_id)).text == "done"
    assert prompts(model.requests[1]) == ["ship it", "status?"]


def test_checkpointing_needs_an_approval_revision(tmp_path):
    @function_tool(needs_approval=True)
    def pay_plain() -> str:
        return ""

    with pytest.raises(ValueError, match="approval_revision"):
        durable(tmp_path / "agent.db", [pay_plain])


def test_sqlite_conversations_survive_a_restart(model, tmp_path):
    model.reply("one")
    model.reply("two")
    client = Client(None)

    def fresh():
        return CodexAgent(
            Agent(model="test", subagents=False), store=CodexStore.sqlite(tmp_path / "a.db")
        )

    for text in ("first", "second"):
        client.agent = fresh()
        run(client.run(text))
    assert prompts(model.requests[1]) == ["first", "second"]
    assert (tmp_path / "a.db").stat().st_mode & 0o077 == 0


# ── In memory ────────────────────────────────────────────────────────────


def test_a_waiting_turn_expires(model):
    model.call("pay", {"amount": 5}, call_id="c1")
    model.reply("next")

    async def scenario():
        agent = CodexAgent(
            Agent(model="test", tool_mode="direct", subagents=False, tools=[pay]),
            pending_timeout=0.2,
        )
        client = Client(agent)
        [interrupt] = (await client.run("buy")).interrupts
        await asyncio.sleep(0.6)
        assert not agent._threads
        late = await client.run(resume=[approve(interrupt)])
        assert late[-1].code == "interrupt_not_found"
        return await client.run("hello?")

    assert run(scenario()).text == "next"
    assert ran == []


@pytest.mark.parametrize("approved", [True, False])
def test_shell_commands_can_be_approved(model, tmp_path, approved):
    workspace = tmp_path / "work"
    workspace.mkdir()
    command = {
        "cmd": "echo hi > made.txt",
        "sandbox_permissions": "require_escalated",
        "justification": "Write a file",
    }
    model.call("exec_command", command, call_id="s1")
    model.reply("done")

    async def scenario():
        agent = CodexAgent(
            Agent(model="test", tool_mode="direct", subagents=False),
            environment=LocalEnvironment(workspace_directory=str(workspace)),
        )
        client = Client(agent)
        [interrupt] = (await client.run("go")).interrupts
        assert interrupt.tool_call_id == "s1"
        assert interrupt.metadata["tool_name"] == "exec_command"
        assert "echo hi" in str(interrupt.metadata["tool_input"]["command"])
        assert not (workspace / "made.txt").exists()
        return await client.run(resume=[approve(interrupt, approved)])

    events = run(scenario())
    assert events.text == "done" and list(events.results) == ["s1"]
    assert (workspace / "made.txt").exists() is approved


def test_an_application_handler_decides_without_the_user(model):
    model.call("pay", {"amount": 5}, call_id="c1")
    model.reply("done")
    agent = Agent(
        model="test",
        tool_mode="direct",
        subagents=False,
        tools=[pay],
        approval_handler=lambda request: True,
    )
    events = run(Client(CodexAgent(agent)).run("buy"))
    assert events.outcome.type == "success" and events.results == {"c1": "paid 5"}
