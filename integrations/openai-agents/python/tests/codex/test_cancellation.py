"""Stopping a turn at any point leaves no task, no lock and a thread that goes on."""

import asyncio
import json
import time

import pytest

from .conftest import (
    Client,
    approve,
    call,
    check_sequence,
    client_tool,
    pay,
    ran,
    run,
)

from openai_agents.codex import (
    ContextCompactionItem,
    ItemCompleted,
    ItemStarted,
    ResponseCompleted,
    ToolCallItem,
    ToolGuardrailFunctionOutput,
    function_tool,
)

from ag_ui.core import RunAgentInput, UserMessage
from ag_ui_openai_agents.codex import CodexStore, agent as agent_module, turn as turn_module


@function_tool(needs_approval=True, approval_revision="1")
async def ship() -> str:
    """Ship."""
    ran.append("start")
    try:
        await asyncio.sleep(60)
    finally:
        ran.append("stopped")
    return "shipped"


@function_tool
async def slow() -> str:
    """Take long."""
    ran.append("start")
    try:
        await asyncio.sleep(60)
    finally:
        ran.append("stopped")
    return "late"


async def until(condition):
    while not condition():
        await asyncio.sleep(0.01)


async def nothing_left(agent, tasks):
    """No task of the run is left, and another worker could take the thread."""
    assert not agent._threads
    async with agent._store.lock_thread("thread"):
        pass
    await asyncio.sleep(0.05)
    assert asyncio.all_tasks() - tasks == set()


async def interrupted(client, model, stage):
    """Bring the thread to ``stage`` and return the request that runs, if one does."""
    if stage == "tool":
        model.call("slow", {}, call_id="c1")
        task = asyncio.create_task(client.run("go"))
        await until(lambda: "start" in ran)
    elif stage == "approval":
        model.call("ship", {}, call_id="c1")
        assert (await client.run("go")).interrupts
        task = None
    else:
        model.call("ship", {}, call_id="c1")
        [interrupt] = (await client.run("go")).interrupts
        task = asyncio.create_task(client.run(resume=[approve(interrupt)]))
        await until(lambda: "start" in ran)
    return task


@pytest.mark.parametrize("how", ["cancel", "disconnect", "shutdown"])
@pytest.mark.parametrize("stage", ["tool", "approval", "approved tool"])
def test_a_stopped_turn_leaves_nothing_behind(model, make_agent, stage, how):
    async def scenario():
        agent = make_agent([ship, slow])
        client = Client(agent)
        tasks = asyncio.all_tasks()
        task = await interrupted(client, model, stage)
        if how == "disconnect":
            if task is None:
                await agent.aclose()  # Nobody is connected while it waits.
            else:
                # A server cancels a dropped request until it ends.
                while not task.done():
                    task.cancel()
                    await asyncio.sleep(0)
        elif how == "cancel":
            stopped = await agent.cancel("thread")
            # On disk nothing runs while an approval waits.
            assert stopped or (stage == "approval" and make_agent.checkpoint)
        else:
            await agent.aclose()
        if task is not None and how != "disconnect":
            assert (await task).outcome.type == "cancelled"
        await nothing_left(agent, tasks)

    run(scenario())
    assert ran == ([] if stage == "approval" else ["start", "stopped"])


def test_cancel_while_the_model_answers(model, make_agent):
    item = {"type": "message", "role": "assistant", "id": "m", "content": []}
    delta = {"item_id": "m", "output_index": 0, "content_index": 0, "delta": "Hel"}
    # The response never completes, so the model is still answering.
    model.events(
        {"type": "response.created", "response": {"id": "r"}},
        {"type": "response.output_item.added", "output_index": 0, "item": item},
        {"type": "response.output_text.delta", **delta},
    )
    model.reply("next")

    async def scenario():
        agent = make_agent()
        client = Client(agent)
        tasks = asyncio.all_tasks()
        request = RunAgentInput(
            thread_id="thread",
            run_id="r",
            messages=[UserMessage(id="u", content="go")],
            tools=[],
            context=[],
        )
        events = []
        async for event in agent.run_streamed(request):
            events.append(event)
            if event.type.value == "TEXT_MESSAGE_CONTENT":
                assert await agent.cancel("thread")
        check_sequence(events)
        assert events[-1].outcome.type == "cancelled"
        await nothing_left(agent, tasks)
        assert (await client.run("again")).text == "next"

    run(scenario())


def test_a_settled_pause_needs_no_timer(model, make_agent, monkeypatch):
    """Slow tools, a client tool and two approvals in one response."""
    for name in ("UNSETTLED_DELAY", "STREAMING_DELAY", "CHECKPOINT_STREAMING_DELAY"):
        monkeypatch.setattr(turn_module, name, 1000)
    model.respond(
        call("pay", '{"amount": 1}', "c1"),
        call("look", '{"item": "x"}', "c2"),
        call("pick_color", "{}", "c3"),
        call("pay", '{"amount": 2}', "c4"),
    )
    model.reply("done")

    async def scenario():
        client = Client(make_agent(), tools=[client_tool()])
        paused = await client.run("go")
        assert ran == ["look x"]
        assert [i.tool_call_id for i in paused.interrupts] == ["c1", "c4"]
        first, second = paused.interrupts
        return await client.run(
            resume=[approve(first), approve(second, False)], results={"c3": "red"}
        )

    assert run(scenario()).text == "done"
    assert ran == ["look x", "pay 1"]


@pytest.mark.parametrize("sync", [True, False])
def test_a_slow_input_check_beside_an_approval_is_waited_for(model, make_agent, sync):
    def check_sync(call):
        time.sleep(0.9)
        return ToolGuardrailFunctionOutput.allow()

    async def check(call):
        await asyncio.sleep(0.9)
        return ToolGuardrailFunctionOutput.allow()

    @function_tool(input_guardrail=check_sync if sync else check)
    def guarded() -> str:
        """Guarded."""
        ran.append("guarded")
        return "checked"

    @function_tool(needs_approval=True, approval_revision="1")
    def buy() -> str:
        """Buy."""
        ran.append("buy")
        return "bought"

    model.respond(call("buy", "{}", "c1"), call("guarded", "{}", "c2"))
    model.reply("done")

    async def scenario():
        client = Client(make_agent([buy, guarded]))
        [interrupt] = (await client.run("go")).interrupts
        await client.run(resume=[approve(interrupt)])

    run(scenario())
    assert sorted(ran) == ["buy", "guarded"]


class Slow:
    """Makes one store operation wait until it is let go."""

    def __init__(self, target, name, monkeypatch):
        self.entered, self.go = asyncio.Event(), asyncio.Event()
        original = getattr(target, name)

        async def slow(*args, **options):
            self.entered.set()
            await self.go.wait()
            return await original(*args, **options)

        monkeypatch.setattr(target, name, slow)


def test_cancel_reaches_a_request_that_is_still_loading(model, make_agent, monkeypatch):
    model.call("ship", {}, call_id="c1")

    async def scenario():
        agent = make_agent([ship])
        client = Client(agent)
        tasks = asyncio.all_tasks()
        [interrupt] = (await client.run("go")).interrupts
        with monkeypatch.context() as patch:
            load = Slow(agent._store.threads, "load", patch)
            task = asyncio.create_task(client.run(resume=[approve(interrupt)]))
            await load.entered.wait()
            assert await asyncio.wait_for(agent.cancel("thread"), 5)
            load.go.set()
            assert (await task).outcome.type == "cancelled"
        await nothing_left(agent, tasks)

    run(scenario())
    assert ran == []


def test_cancel_between_an_approved_call_and_the_rest(model, make_agent):
    model.call("pay", {"amount": 1}, call_id="c1")

    async def scenario():
        agent = make_agent()
        client = Client(agent)
        [interrupt] = (await client.run("go")).interrupts
        request = RunAgentInput(
            thread_id="thread",
            run_id="r",
            messages=client.request_messages(),
            tools=[],
            context=[],
            resume=[approve(interrupt)],
        )
        events = []
        async for event in agent.run_streamed(request):
            events.append(event)
            if event.type.value == "TOOL_CALL_RESULT":
                assert await agent.cancel("thread")
        assert events[-1].outcome.type == "cancelled"

    run(scenario())
    assert ran == ["pay 1"]


def test_nothing_starts_after_shutdown(model, make_agent):
    model.call("slow", {}, call_id="c1")

    async def scenario():
        agent = make_agent([slow])
        running = asyncio.create_task(Client(agent).run("go"))
        await until(lambda: "start" in ran)
        queued = asyncio.create_task(Client(agent, name="queued").run("me too"))
        await asyncio.sleep(0.05)
        await agent.aclose()
        assert (await running).outcome.type == "cancelled"
        assert (await queued)[-1].code == "agent_closed"
        assert not agent._threads

    run(scenario())
    assert len(model.requests) == 1


def test_a_cancel_that_is_cut_off_still_finishes(model, make_agent):
    if make_agent.checkpoint:
        pytest.skip("on disk nothing runs while an approval waits")
    model.call("ship", {}, call_id="c1")
    model.reply("next")

    async def scenario():
        agent = make_agent([ship])
        client = Client(agent)
        tasks = asyncio.all_tasks()
        await client.run("go")
        cancelling = asyncio.create_task(agent.cancel("thread"))
        await asyncio.sleep(0)
        assert not agent._threads["thread"].parked
        cancelling.cancel()
        await asyncio.wait([cancelling])
        await nothing_left(agent, tasks)
        assert (await client.run("again")).text == "next"

    run(scenario())


def test_one_failure_does_not_keep_other_threads_from_closing(model, make_agent, monkeypatch):
    if make_agent.checkpoint:
        pytest.skip("on disk nothing runs while an approval waits")
    for _ in range(2):
        model.call("ship", {}, call_id="c1")

    async def scenario():
        agent = make_agent([ship])
        tasks = asyncio.all_tasks()
        for thread_id in ("x", "thread"):
            await Client(agent, thread_id).run("go")
        load = agent._store.threads.load

        async def broken(thread_id):
            if thread_id == "x":
                raise OSError("disk")
            return await load(thread_id)

        monkeypatch.setattr(agent._store.threads, "load", broken)
        await agent.aclose()
        await nothing_left(agent, tasks)

    run(scenario())


def test_a_store_that_fails_is_reported(model, make_agent, monkeypatch):
    async def scenario():
        agent = make_agent()

        def broken(self, thread_id):
            raise OSError("no lock at /secret/path")

        monkeypatch.setattr(CodexStore, "lock_thread", broken)
        [_, error] = await Client(agent).run("go")
        assert (error.type.value, error.message) == ("RUN_ERROR", "Agent run failed")

    run(scenario())


def test_a_request_gives_up_on_a_busy_thread(model, make_agent, monkeypatch):
    monkeypatch.setattr(agent_module, "THREAD_LOCK_TIMEOUT", 0.2)
    model.call("slow", {}, call_id="c1")

    async def scenario():
        agent = make_agent([slow])
        running = asyncio.create_task(Client(agent).run("go"))
        await until(lambda: "start" in ran)
        assert (await Client(agent, name="other").run("hi"))[-1].code == "thread_busy"
        await agent.cancel("thread")
        await running

    run(scenario())


# When a turn counts as waiting


def test_a_slow_tool_beside_an_approval_is_waited_for(model, make_agent):
    @function_tool
    async def crawl() -> str:
        """Crawl."""
        await asyncio.sleep(1.2)
        ran.append("crawled")
        return "crawled"

    model.respond(call("pay", '{"amount": 1}', "c1"), call("crawl", "{}", "c2"))
    model.reply("done")

    async def scenario():
        client = Client(make_agent([pay, crawl]))
        paused = await client.run("go")
        assert ran == ["crawled"]
        return await client.run(resume=[approve(paused.interrupts[0])])

    assert run(scenario()).text == "done"
    assert ran == ["crawled", "pay 1"]


@pytest.mark.parametrize("before", ["response that goes on", "compaction"])
def test_a_response_is_waited_for_also_after_another(before):
    """No tool output comes between the two responses."""
    turn = turn_module.Turn(
        open_session=None,
        prompt="",
        messages=[],
        client_tools=[],
        checkpoints=False,
        max_turns=None,
        state=None,
        stream_tool_arguments=False,
        on_open=None,
    )
    done = ResponseCompleted(response=None)
    if before == "compaction":
        turn._track(ItemStarted(item=ContextCompactionItem(id="k", raw={})))
    turn._track(done)
    item = ToolCallItem(id="i", call_id="c1", name="pay", arguments={}, raw={})
    turn._track(ItemCompleted(item=item))
    turn.waiting["w"] = turn_module.Waiting("approval", (None, "c1"), "w", "pay", {}, None)
    assert turn._patience() == turn_module.STREAMING_DELAY
    turn._track(done)
    assert turn._patience() == 0


class Check:
    """A check whose class, not the function, is asynchronous."""

    async def __call__(self, value):
        await asyncio.sleep(0.9)
        ran.append("checked")
        return ToolGuardrailFunctionOutput.allow()


def test_an_asynchronous_check_object_is_waited_for(model, make_agent):
    @function_tool(input_guardrail=Check())
    def guarded() -> str:
        """Guarded."""
        return "ok"

    model.respond(call("pay", '{"amount": 1}', "c1"), call("guarded", "{}", "c2"))
    model.reply("done")

    async def scenario():
        client = Client(make_agent([pay, guarded]))
        paused = await client.run("go")
        await client.run(resume=[approve(paused.interrupts[0])])

    run(scenario())
    assert sorted(ran) == ["checked", "pay 1"]


@pytest.mark.parametrize("sync", [True, False])
def test_the_applications_own_approval_handler_is_waited_for(model, make_agent, sync):
    def handler_sync(request):
        time.sleep(0.9)
        ran.append("asked")
        return True

    async def handler(request):
        await asyncio.sleep(0.9)
        ran.append("asked")
        return True

    model.respond(call("pick_color", "{}", "c1"), call("pay", '{"amount": 1}', "c2"))
    model.reply("done")

    async def scenario():
        agent = make_agent()
        agent.agent.approval_handler = handler_sync if sync else handler
        client = Client(agent, tools=[client_tool()])
        assert (await client.run("go")).outcome.pending_tool_call_ids == ["c1"]
        assert (await client.run(results={"c1": "red"})).text == "done"

    run(scenario())
    assert ran == ["asked", "pay 1"]


@pytest.mark.parametrize("how", ["disconnect", "refused"])
def test_a_cancelled_request_that_never_got_going(model, make_agent, monkeypatch, how):
    if make_agent.checkpoint:
        pytest.skip("on disk nothing runs while an approval waits")
    model.call("ship", {}, call_id="c1")

    async def scenario():
        agent = make_agent([ship])
        client = Client(agent)
        tasks = asyncio.all_tasks()
        [interrupt] = (await client.run("go")).interrupts
        if how == "refused":
            client.messages[0] = client.messages[0].model_copy(update={"content": "edited"})
        with monkeypatch.context() as patch:
            load = Slow(agent._store.threads, "load", patch)
            task = asyncio.create_task(client.run(resume=[approve(interrupt)]))
            await load.entered.wait()
            assert await agent.cancel("thread")
            if how == "disconnect":
                task.cancel()
            load.go.set()
            await asyncio.wait([task])
        await nothing_left(agent, tasks)

    run(scenario())
    assert ran == []


def test_cancel_by_the_reader_of_the_interrupt(model, make_agent):
    model.call("ship", {}, call_id="c1")

    async def scenario():
        agent = make_agent([ship])
        tasks = asyncio.all_tasks()
        request = RunAgentInput(
            thread_id="thread",
            run_id="r",
            messages=[UserMessage(id="u", content="go")],
            tools=[],
            context=[],
        )
        async for event in agent.run_streamed(request):
            if event.type.value == "RUN_FINISHED":
                stopped = await asyncio.wait_for(agent.cancel("thread"), 5)
                assert stopped is not make_agent.checkpoint
        await nothing_left(agent, tasks)

    run(scenario())


def test_an_answer_that_was_finished_when_cancelled_is_known(model, make_agent):
    model.reply("ANSWER")
    model.reply("next")

    async def scenario():
        agent = make_agent()
        client = Client(agent)
        end = turn_module.Turn._end

        def cancel_at_the_end(turn, error):
            turn.cancelled = True
            end(turn, error)

        turn_module.Turn._end = cancel_at_the_end
        try:
            assert (await client.run("go")).outcome.type == "cancelled"
        finally:
            turn_module.Turn._end = end
        await client.run("again")

    run(scenario())
    assert json.dumps(model.requests[-1]["input"]).count("ANSWER") == 1
