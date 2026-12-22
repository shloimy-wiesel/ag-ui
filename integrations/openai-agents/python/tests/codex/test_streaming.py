"""Text, reasoning, tools, retries, state and errors on a real runtime."""

import asyncio

import pytest

from .conftest import Client, client_tool, outputs, prompts, run

from openai_agents.codex import Agent, LocalEnvironment, function_tool

from ag_ui.core import Context
from ag_ui_openai_agents import shared_state
from ag_ui_openai_agents.codex import CodexAgent


@function_tool
def add(a: int, b: int) -> str:
    """Add numbers."""
    return str(a + b)


def direct(**options):
    options = {"model": "test", "tool_mode": "direct", "subagents": False, **options}
    return Agent(**options)


def message_events(text_parts, *, item_id="msg_1", response_id="r1", done=True):
    yield {"type": "response.created", "response": {"id": response_id}}
    item = {"type": "message", "role": "assistant", "id": item_id, "content": []}
    yield {"type": "response.output_item.added", "output_index": 0, "item": item}
    for part in text_parts:
        yield {
            "type": "response.output_text.delta",
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
            "delta": part,
        }
    if done:
        content = [{"type": "output_text", "text": "".join(text_parts)}]
        yield {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {**item, "content": content},
        }
        yield completed(response_id)


def completed(response_id="r1"):
    usage = {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
    return {"type": "response.completed", "response": {"id": response_id, "usage": usage}}


def test_text_streams_as_it_arrives_with_usage(model):
    model.events(*message_events(["Hel", "lo"]))
    events = run(Client(CodexAgent(direct())).run("hi"))
    assert [e.delta for e in events.of("TEXT_MESSAGE_CONTENT")] == ["Hel", "lo"]
    assert events.outcome.type == "success"
    [usage] = events[-1].usage
    assert (usage.model, usage.input_tokens, usage.output_tokens) == ("test", 7, 3)


def test_text_without_deltas_is_sent_once(model):
    model.reply("Hello")
    events = run(Client(CodexAgent(direct())).run("hi"))
    assert events.text == "Hello"


def test_a_dropped_connection_takes_back_the_partial_answer(model):
    model.events(*message_events(["wro", "ng"], done=False))
    model.events(*message_events(["right"]))
    events = run(Client(CodexAgent(direct())).run("hi"))
    assert events.of("CUSTOM")[0].name == "codex.retrying"
    [snapshot] = events.of("MESSAGES_SNAPSHOT")
    assert [m.role for m in snapshot.messages] == ["user"]
    after = events[events.index(snapshot) :]
    assert "".join(e.delta for e in after if e.type.value == "TEXT_MESSAGE_CONTENT") == "right"


def test_reasoning_summary_parts_are_separate_messages(model):
    def delta(text, index):
        return {
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1",
            "output_index": 0,
            "summary_index": index,
            "delta": text,
        }

    item = {"type": "reasoning", "id": "rs_1", "summary": []}
    summary = [{"type": "summary_text", "text": text} for text in ("AB", "C")]
    model.events(
        {"type": "response.created", "response": {"id": "r1"}},
        {"type": "response.output_item.added", "output_index": 0, "item": item},
        delta("A", 0),
        delta("B", 0),
        delta("C", 1),
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {**item, "summary": summary},
        },
        {
            "type": "response.output_item.done",
            "output_index": 1,
            "item": {
                "type": "message",
                "role": "assistant",
                "id": "m",
                "content": [{"type": "output_text", "text": "done"}],
            },
        },
        completed(),
    )
    events = run(Client(CodexAgent(direct())).run("hi"))
    assert len(events.of("REASONING_START")) == 1
    texts = {}
    for event in events.of("REASONING_MESSAGE_CONTENT"):
        texts[event.message_id] = texts.get(event.message_id, "") + event.delta
    assert list(texts.values()) == ["AB", "C"]
    assert events.text == "done"


def test_tool_call_and_result(model):
    model.call("add", {"a": 1, "b": 2}, call_id="c1")
    model.reply("3")
    events = run(Client(CodexAgent(direct(tools=[add]))).run("sum"))
    assert events.calls == {"c1": ("add", {"a": 1, "b": 2})}
    assert events.results == {"c1": "3"}


def test_tool_arguments_can_stream(model):
    call = {"type": "function_call", "id": "fc", "call_id": "c1", "name": "add", "arguments": ""}
    parts = ['{"a": 1,', ' "b": 2}']
    model.events(
        {"type": "response.created", "response": {"id": "r1"}},
        {"type": "response.output_item.added", "output_index": 0, "item": call},
        *(
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc",
                "output_index": 0,
                "delta": part,
            }
            for part in parts
        ),
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {**call, "arguments": "".join(parts)},
        },
        completed(),
    )
    model.reply("3")
    agent = CodexAgent(direct(tools=[add]), stream_tool_arguments=True)
    events = run(Client(agent).run("sum"))
    assert [e.delta for e in events.of("TOOL_CALL_ARGS")] == parts
    assert events.results == {"c1": "3"}


def test_history_continues_and_messages_are_sent_once(model):
    model.reply("one")
    model.reply("two")

    async def scenario():
        client = Client(CodexAgent(direct()))
        await client.run("first")
        await client.run("second")

    run(scenario())
    assert prompts(model.requests[1]) == ["first", "second"]


def test_history_of_an_unknown_thread_is_passed_on(model):
    model.reply("one")
    model.reply("two")

    async def scenario():
        client = Client(CodexAgent(direct()))
        await client.run("my name is Ana")
        client.agent = CodexAgent(direct())  # A restart without a durable store.
        await client.run("who am I?")
        await client.run("thanks")

    model.reply("three")
    run(scenario())
    assert prompts(model.requests[2])[1:] == ["thanks"]
    [prompt] = prompts(model.requests[1])
    assert "User: my name is Ana" in prompt and "Assistant: one" in prompt
    assert prompt.endswith("User: who am I?")


def test_tools_share_state_and_context_reaches_instructions(model):
    @function_tool
    def rename(name: str) -> str:
        shared_state().update(name=name)
        return "ok"

    model.call("rename", {"name": "B"}, call_id="c1")
    model.reply("done")
    agent = CodexAgent(direct(tools=[rename], instructions="Be brief."))
    events = run(
        Client(agent).run(
            "go", state={"name": "A", "n": 1}, context=[Context(description="Page", value="Cart")]
        )
    )
    [snapshot] = events.of("STATE_SNAPSHOT")
    assert snapshot.snapshot == {"name": "B", "n": 1}
    assert events.index(snapshot) < events.index(events.of("TOOL_CALL_RESULT")[0])
    instructions = [
        part["text"]
        for item in model.requests[0]["input"]
        if item.get("role") == "developer"
        for part in item["content"]
    ]
    assert "Be brief.\n\nContext from the application:\nPage: Cart" in instructions


def test_errors_are_not_disclosed_and_the_thread_recovers(model):
    @function_tool
    def broken() -> str:
        raise RuntimeError("password=hunter2")

    model.call("broken", {}, call_id="c1")
    model.reply("better")

    async def scenario():
        client = Client(CodexAgent(direct(tools=[broken])))
        failed = await client.run("first")
        assert failed[-1].type.value == "RUN_ERROR"
        assert failed[-1].code == "tool_error"
        assert "hunter2" not in failed[-1].message
        return await client.run("second")

    assert run(scenario()).text == "better"
    # The runtime dropped the failed turn, so the next prompt makes up for it.
    [prompt] = prompts(model.requests[1])
    assert "- broken({}): started, outcome unknown" in prompt
    assert "User: first" in prompt and prompt.endswith("User: second")


def test_structured_answers_are_sent_once_accepted(model):
    schema = {
        "type": "object",
        "properties": {"n": {"type": "integer"}},
        "required": ["n"],
        "additionalProperties": False,
    }
    model.reply('{"n": 1}')
    events = run(Client(CodexAgent(direct(output_type=schema))).run("hi"))
    assert events.text == '{"n": 1}'


@pytest.mark.parametrize("activities", [False, True])
def test_commands_are_shown_only_on_request(model, tmp_path, activities):
    command = "echo sec''ret"
    model.call("exec_command", {"cmd": command}, call_id="s1")
    model.reply("done")
    workspace = tmp_path / "work"
    workspace.mkdir()
    agent = CodexAgent(
        direct(approval_policy="never"),
        environment=LocalEnvironment(workspace_directory=str(workspace)),
        activities=activities,
    )
    events = run(Client(agent).run("go"))
    assert list(events.results) == ["s1"]
    assert "secret" in outputs(model.requests[-1])["s1"]
    if activities:
        final = events.of("ACTIVITY_SNAPSHOT")[-1]
        assert final.activity_type == "codex.command"
        assert final.content["output"] == ["secret\n"] and final.content["exitCode"] == 0
    else:
        sent = "".join(event.model_dump_json() for event in events)
        for hidden in ("secret", "echo", str(workspace)):
            assert hidden not in sent


def test_cancel_finishes_the_run_as_cancelled_and_keeps_history(model):
    started = asyncio.Event()

    @function_tool
    async def slow() -> str:
        started.set()
        await asyncio.sleep(60)
        return "late"

    model.call("slow", {}, call_id="c1")
    model.reply("next")

    async def scenario():
        agent = CodexAgent(direct(tools=[slow]))
        client = Client(agent)
        task = asyncio.create_task(client.run("first"))
        await started.wait()
        assert await agent.cancel("thread")
        cancelled = await task
        assert cancelled.outcome.type == "cancelled"
        assert not await agent.cancel("thread")
        await client.run("second")

    run(scenario())
    texts = prompts(model.requests[1])
    assert texts[0] == "first" and texts[-1] == "second"


def test_disconnect_stops_the_turn(model):
    stopped = asyncio.Event()

    @function_tool
    async def slow() -> str:
        try:
            await asyncio.sleep(60)
        finally:
            stopped.set()
        return "late"

    model.call("slow", {}, call_id="c1")
    model.reply("next")

    async def scenario():
        agent = CodexAgent(direct(tools=[slow]))
        client = Client(agent)
        from ag_ui.core import RunAgentInput, UserMessage

        message = UserMessage(id="user-0", content="first")
        client.messages.append(message)
        stream = agent.run_streamed(
            RunAgentInput(thread_id="thread", run_id="r", messages=[message])
        )
        async for event in stream:
            if event.type.value == "TOOL_CALL_END":
                await asyncio.sleep(0.2)
                break
        await stream.aclose()
        assert stopped.is_set()
        assert not agent._threads
        return await client.run("second")

    assert run(scenario()).text == "next"


def test_repeated_cancellation_does_not_let_go_of_the_thread(model):
    """A server cancels a disconnected request until it ends."""
    started = asyncio.Event()

    @function_tool
    async def slow() -> str:
        started.set()
        await asyncio.sleep(60)
        return "late"

    model.call("slow", {}, call_id="c1")
    model.reply("next")

    async def scenario():
        agent = CodexAgent(direct(tools=[slow]))
        client = Client(agent)
        first = asyncio.create_task(client.run("first"))
        await started.wait()
        second = asyncio.create_task(Client(agent, name="other").run("second"))
        while not first.done():
            first.cancel()
            await asyncio.sleep(0)
        events = await second
        assert not agent._threads
        return events

    assert run(scenario()).text == "next"


def test_cancel_as_soon_as_a_turn_exists(model):
    async def scenario(ticks):
        agent = CodexAgent(direct())
        task = asyncio.create_task(Client(agent).run("hi"))
        for _ in range(ticks):
            await asyncio.sleep(0)
        while not await agent.cancel("thread"):
            await asyncio.sleep(0)
        return await asyncio.wait_for(task, 10)

    for ticks in range(4):
        assert run(scenario(ticks)).outcome.type == "cancelled"


def test_queued_requests_each_get_their_answer(model):
    schema = {
        "type": "object",
        "properties": {"n": {"type": "integer"}},
        "required": ["n"],
        "additionalProperties": False,
    }
    model.reply('{"n": 1}')
    model.reply('{"n": 2}')

    async def scenario():
        agent = CodexAgent(direct(output_type=schema))
        first, second = Client(agent), Client(agent, name="other")
        return await asyncio.gather(first.run("one"), second.run("two"))

    assert [events.text for events in run(scenario())] == ['{"n": 1}', '{"n": 2}']


def test_a_model_failure_after_a_tool_does_not_hide_that_it_ran(model):
    model.call("add", {"a": 1, "b": 2}, call_id="c1")
    model.events(
        {"type": "response.created", "response": {"id": "r"}},
        {
            "type": "response.failed",
            "response": {"id": "r", "error": {"code": "invalid_prompt", "message": "no"}},
        },
    )
    model.reply("ok")

    async def scenario():
        client = Client(CodexAgent(direct(tools=[add])))
        assert (await client.run("sum"))[-1].code == "invalid_prompt"
        await client.run("hello?")

    run(scenario())
    [prompt] = prompts(model.requests[2])
    assert '- add({"a": 1, "b": 2}): 3' in prompt and "Do not repeat" in prompt


def test_a_retry_takes_back_partial_reasoning(model):
    item = {"type": "reasoning", "id": "rs_1", "summary": []}
    model.events(
        {"type": "response.created", "response": {"id": "r1"}},
        {"type": "response.output_item.added", "output_index": 0, "item": item},
        {
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1",
            "output_index": 0,
            "summary_index": 0,
            "delta": "wrong",
        },
    )
    model.events(*message_events(["right"]))
    events = run(Client(CodexAgent(direct())).run("hi"))
    # Clients keep reasoning a snapshot does not mention, so it is emptied.
    [snapshot] = events.of("MESSAGES_SNAPSHOT")
    assert [(m.role, m.content) for m in snapshot.messages] == [("user", "hi"), ("reasoning", "")]


def test_requests_without_anything_new_are_refused(model):
    events = run(Client(CodexAgent(direct())).run(None))
    assert (events[-1].type.value, events[-1].code) == ("RUN_ERROR", "no_new_message")


def test_a_client_tool_cannot_replace_a_server_tool(model):
    model.call("add", {"a": 1, "b": 2}, call_id="c1")
    model.reply("3")
    agent = CodexAgent(direct(tools=[add]))
    events = run(Client(agent, tools=[client_tool("add")]).run("sum"))
    assert events.results == {"c1": "3"}
    assert outputs(model.requests[1]) == {"c1": "3"}
