"""Native subagents, Code Mode and handoffs."""

import asyncio
import time

import pytest

from .conftest import Client, client_tool, run

from openai_agents.codex import Agent, function_tool

from ag_ui_openai_agents.codex import CodexAgent


@function_tool
def look(item: str) -> str:
    """Look up."""
    return f"found {item}"


@function_tool(needs_approval=True)
def pay(amount: int) -> str:
    """Pay."""
    return f"paid {amount}"


def spawn(name, call_id):
    return {
        "type": "function_call",
        "namespace": "collaboration",
        "name": "spawn_agent",
        "arguments": f'{{"message": "do {name}", "task_name": "{name}", "fork_turns": "none"}}',
        "call_id": call_id,
    }


def wait(call_id):
    return {
        "type": "function_call",
        "namespace": "collaboration",
        "name": "wait_agent",
        "arguments": '{"timeout_ms": 10000}',
        "call_id": call_id,
    }


def subagents(tools, **options):
    agent = Agent(model="test", tool_mode="direct", subagents=True, tools=tools)
    return CodexAgent(agent, **options)


def test_concurrent_subagents_have_their_own_lifecycle_and_tools(model):
    calls = []

    @function_tool
    async def look(item: str) -> str:
        # Holds the first child until the second has called, so that each
        # takes one of the scripted calls.
        calls.append(item)
        while len(calls) < 2:
            await asyncio.sleep(0.01)
        return f"found {item}"

    model.respond(spawn("alpha", "sp1"), spawn("beta", "sp2"))
    model.reply("both started")
    child = model.subagent()
    # Both children use the same call id: ids are only unique within a thread.
    child.call("look", {"item": "x"}, call_id="same")
    child.call("look", {"item": "x"}, call_id="same")
    child.reply("child done")
    child.reply("child done")
    events = run(Client(subagents([look], subagent_events=True)).run("go"))

    started = events.of("SUBAGENT_STARTED")
    assert {(e.name, e.parent_tool_call_id) for e in started} == {("alpha", "sp1"), ("beta", "sp2")}
    ids = {e.subagent_run_id for e in started}
    assert {e.subagent_run_id for e in events.of("SUBAGENT_FINISHED")} == ids
    tools = [e for e in events.of("TOOL_CALL_START") if e.tool_call_name == "look"]
    assert {e.subagent_run_id for e in tools} == ids
    results = [e for e in events.of("TOOL_CALL_RESULT") if e.content == "found x"]
    assert {e.subagent_run_id for e in results} == ids
    # The children's tokens are counted, separately from the main agent's.
    assert [(u.model, u.input_tokens) for u in events[-1].usage] == [("test", 2), (None, 4)]


def test_subagent_events_are_opt_in(model):
    model.respond(spawn("alpha", "sp1"))
    model.reply("started")
    child = model.subagent()
    child.call("look", {"item": "x"}, call_id="k1")
    child.reply("child done")
    events = run(Client(subagents([look])).run("go"))
    assert not events.of("SUBAGENT_STARTED")
    assert [name for name, _ in events.calls.values()] == ["spawn_agent"]


@pytest.mark.parametrize("shown", [True, False])
@pytest.mark.parametrize("approved", [True, False])
def test_a_subagents_approval_suspends_and_resumes_it(model, shown, approved):
    model.respond(spawn("alpha", "sp1"))
    model.respond(wait("w1"))
    model.reply("all done")
    child = model.subagent()
    child.call("pay", {"amount": 3}, call_id="k1")
    child.reply("child done")

    async def scenario():
        client = Client(subagents([pay], subagent_events=shown))
        paused = await client.run("go")
        [interrupt] = paused.interrupts
        assert paused.calls[interrupt.tool_call_id] == ("pay", {"amount": 3})
        if shown:
            [finished] = paused.of("SUBAGENT_FINISHED")
            assert finished.outcome.type == "suspended"
            assert finished.outcome.interrupt_ids == [interrupt.id]
            assert interrupt.subagent_run_id == finished.subagent_run_id
        resumed = await client.run(
            resume=[
                {
                    "interruptId": interrupt.id,
                    "status": "resolved",
                    "payload": {"approved": approved},
                }
            ]
        )
        expected = "paid 3" if approved else "Rejected by application"
        assert resumed.results[interrupt.tool_call_id] == expected
        if shown:
            assert resumed.of("SUBAGENT_STARTED")[0].subagent_run_id == interrupt.subagent_run_id
        return resumed

    assert run(scenario()).text == "all done"


def test_code_mode_calls_can_wait_for_the_user(model):
    script = 'text(await tools.pay({amount: 4}) + "|" + await tools.pick_color({}))'
    model.respond({"type": "custom_tool_call", "name": "exec", "input": script, "call_id": "x1"})
    model.reply("done")

    async def scenario():
        agent = CodexAgent(
            Agent(model="gpt-6.2-sol", subagents=False, tools=[pay]), activities=True
        )
        client = Client(agent, tools=[client_tool()])
        began = time.monotonic()
        paused = await client.run("go")
        assert time.monotonic() - began < 4  # Not the wait for an unfinished response.
        assert paused.calls["x1"] == ("exec", {"input": script})
        [interrupt] = paused.interrupts
        paused = await client.run(
            resume=[
                {
                    "interruptId": interrupt.id,
                    "status": "resolved",
                    "payload": {"approved": True},
                }
            ]
        )
        assert paused.results[interrupt.tool_call_id] == "paid 4"
        [color] = paused.outcome.pending_tool_call_ids
        return await client.run(results={color: "red"})

    events = run(scenario())
    assert events.text == "done"
    assert "paid 4|red" in events.results["x1"]


def test_handoffs_continue_in_the_same_run(model):
    billing = Agent(name="billing", model="test", tool_mode="direct", subagents=False)
    triage = Agent(model="test", tool_mode="direct", subagents=False, handoffs=[billing])
    model.call("transfer_to_billing", {}, call_id="h1")
    model.reply("billing here")
    events = run(Client(CodexAgent(triage)).run("hi"))
    assert events.text == "billing here"
    assert events.calls["h1"][0] == "transfer_to_billing"


def test_a_handoff_target_works_like_the_main_agent(model):
    """It keeps the thread, asks for approvals and has the client's tools."""
    billing = Agent(
        name="billing",
        model="test",
        tool_mode="direct",
        subagents=False,
        instructions="BILLING",
        tools=[pay],
    )
    triage = Agent(
        name="triage",
        model="test",
        tool_mode="direct",
        subagents=False,
        instructions="TRIAGE",
        handoffs=[billing],
    )
    billing.handoffs = [triage]
    model.call("transfer_to_billing", {}, call_id="h1")
    model.call("pay", {"amount": 1}, call_id="p1")
    model.reply("paid")
    model.call("pick_color", {}, call_id="b1")
    model.reply("red")
    model.call("transfer_to_triage", {}, call_id="h2")
    model.reply("triage again")
    model.reply("still triage")

    async def scenario():
        client = Client(CodexAgent(triage), tools=[client_tool()])
        [interrupt] = (await client.run("hi")).interrupts
        answer = {
            "interruptId": interrupt.id,
            "status": "resolved",
            "payload": {"approved": True},
        }
        assert (await client.run(resume=[answer])).results == {"p1": "paid 1"}
        paused = await client.run("color?")
        assert paused.outcome.pending_tool_call_ids == ["b1"]
        assert (await client.run(results={"b1": "red"})).text == "red"
        assert (await client.run("back")).text == "triage again"
        assert (await client.run("more")).text == "still triage"

    run(scenario())
    offered = [{tool.get("name") for tool in request["tools"]} for request in model.requests]
    assert "pay" in offered[3] and "transfer_to_billing" not in offered[3]
    assert "transfer_to_billing" in offered[-1] and "pay" not in offered[-1]


def followup(call_id):
    return {
        "type": "function_call",
        "namespace": "collaboration",
        "name": "followup_task",
        "arguments": '{"target": "/root/alpha", "message": "more"}',
        "call_id": call_id,
    }


def test_followup_tasks_are_new_subagent_runs_with_the_same_name(model):
    model.respond(spawn("alpha", "sp1"))
    model.respond(wait("w1"))
    model.respond(followup("f1"))
    model.respond(wait("w2"))
    model.reply("done")
    child = model.subagent()
    child.reply("one")
    child.reply("two")
    model.respond(followup("f2"))
    model.reply("later")
    child.reply("three")

    async def scenario():
        client = Client(subagents([look], subagent_events=True))
        first = await client.run("go")
        started = first.of("SUBAGENT_STARTED")
        assert [(e.name, e.parent_tool_call_id) for e in started] == [
            ("alpha", "sp1"),
            ("alpha", "f1"),
        ]
        assert len({e.subagent_run_id for e in started}) == 2
        later = await client.run("again")
        [again] = later.of("SUBAGENT_STARTED")
        assert (again.name, again.parent_tool_call_id) == ("alpha", "f2")

    run(scenario())


def test_a_message_cut_off_by_a_pause_goes_on_under_its_id():
    """A subagent can need the user while the main agent is mid-output."""
    from openai_agents.codex import (
        ItemCompleted,
        ItemStarted,
        MessageItem,
        ReasoningItem,
        ReasoningSummaryDelta,
        TextDelta,
        ToolArgumentsDelta,
        ToolCallItem,
    )

    from ag_ui_openai_agents.codex.events import CodexEventTranslator

    translator = CodexEventTranslator(model="test")

    def arguments(delta):
        return ToolArgumentsDelta(
            request_id="r",
            thread_id="t",
            turn_id="t",
            item_id="fc",
            call_id="c1",
            name="look",
            delta=delta,
        )

    def message(text):
        return MessageItem(id="m", raw={}, role="assistant", text=text)

    before, after = [], []
    for event in (
        ItemStarted(item=message("")),
        TextDelta(item_id="m", delta="Hel"),
        ReasoningSummaryDelta(item_id="rs", delta="A", summary_index=0),
        arguments('{"item":'),
    ):
        before += translator.feed(event)
    before += translator.close(interrupt_ids={})
    after += translator.begin_run([])
    call = ToolCallItem(id="fc", raw={}, call_id="c1", name="look", arguments={"item": "x"})
    for event in (
        arguments(' "x"}'),
        ItemCompleted(item=message("Hello")),
        ItemCompleted(item=ReasoningItem(id="rs", raw={}, summary=["A", "B"])),
        ItemCompleted(item=call),
    ):
        after += translator.feed(event)

    # As the TypeScript client applies them: text goes on, arguments start over.
    shown = {}
    for event in before + after:
        if event.type.value == "TOOL_CALL_START":
            shown[event.tool_call_id] = ""
        if hasattr(event, "delta"):
            id = getattr(event, "message_id", None) or event.tool_call_id
            shown[id] = shown.get(id, "") + event.delta
    assert sorted(shown.values()) == ["A", "B", "Hello", '{"item": "x"}']


def test_threads_run_side_by_side(model):
    both = asyncio.Barrier(2) if hasattr(asyncio, "Barrier") else None
    if both is None:
        pytest.skip("asyncio.Barrier needs Python 3.11")

    @function_tool
    async def meet() -> str:
        await both.wait()
        return "met"

    for _ in range(2):
        model.call("meet", {}, call_id="c1")
    for _ in range(2):
        model.reply("ok")

    async def scenario():
        agent = CodexAgent(Agent(model="test", tool_mode="direct", subagents=False, tools=[meet]))
        return await asyncio.gather(Client(agent, "one").run("hi"), Client(agent, "two").run("hi"))

    assert [events.text for events in run(scenario())] == ["ok", "ok"]
