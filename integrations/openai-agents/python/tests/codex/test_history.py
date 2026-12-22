"""The client's conversation is the one that counts, also when it changes."""

import asyncio
import json

import pytest

from .conftest import (
    Client,
    approve,
    call,
    client_tool,
    failure,
    outputs,
    pay,
    prompts,
    ran,
    run,
)

from openai_agents.codex import function_tool

from ag_ui.core import AssistantMessage, FunctionCall, ToolCall, UserMessage
from ag_ui_openai_agents import shared_state


async def two_turns(client, model):
    model.reply("ONE")
    model.reply("TWO")
    await client.run("first")
    await client.run("second")


def edited(message, text):
    return message.model_copy(update={"content": text})


def test_a_growing_history_stays_in_one_session(model, make_agent):
    async def scenario():
        client = Client(make_agent())
        await two_turns(client, model)
        model.reply("THREE")
        await client.run("third")

    run(scenario())
    assert prompts(model.requests[-1]) == ["first", "second", "third"]


def edit_last(messages):
    return [*messages[:2], edited(messages[2], "SECOND")]


def edit_last_with_a_new_id(messages):
    return [*messages[:2], messages[2].model_copy(update={"id": "new", "content": "SECOND"})]


def edit_first_and_continue(messages):
    return [
        edited(messages[0], "FIRST"),
        *messages[1:],
        messages[0].model_copy(update={"id": "new", "content": "third"}),
    ]


def edit_the_answer_and_ask_again(messages):
    return [messages[0], edited(messages[1], "UNO"), messages[2]]


def remove_the_first_turn(messages):
    return messages[2:3]


def regenerate(messages):
    return messages[:3]


def replace_everything(messages):
    return [messages[0].model_copy(update={"id": "new", "content": "other"})]


@pytest.mark.parametrize(
    ("change", "present", "absent"),
    [
        (edit_last, ["User: first", "Assistant: ONE", "User: SECOND"], ["second", "TWO"]),
        (edit_last_with_a_new_id, ["User: first", "User: SECOND"], ["second", "TWO"]),
        (edit_first_and_continue, ["User: FIRST", "Assistant: TWO", "User: third"], ["first"]),
        (edit_the_answer_and_ask_again, ["Assistant: UNO", "User: second"], ["ONE", "TWO"]),
        (remove_the_first_turn, ["second"], ["first", "ONE", "TWO"]),
        (regenerate, ["User: first", "Assistant: ONE", "User: second"], ["TWO"]),
        (replace_everything, ["other"], ["first", "second"]),
    ],
)
def test_the_model_sees_the_changed_conversation(model, make_agent, change, present, absent):
    async def scenario():
        client = Client(make_agent())
        await two_turns(client, model)
        client.messages = change(client.messages)
        model.reply("NEW")
        assert (await client.run()).text == "NEW"
        # The new session goes on like any other.
        model.reply("NEXT")
        await client.run("more")

    run(scenario())
    [prompt] = prompts(model.requests[2])
    assert all(text in prompt for text in present), prompt
    assert not any(text in prompt for text in absent), prompt
    assert prompts(model.requests[3]) == [prompt, "more"]


def test_tool_calls_are_part_of_a_changed_conversation(model, make_agent):
    model.call("look", {"item": "lamp"}, call_id="c1")
    model.reply("found it")
    model.reply("again")

    async def scenario():
        client = Client(make_agent())
        await client.run("first")
        client.messages[0] = edited(client.messages[0], "FIRST")
        await client.run("more")

    run(scenario())
    [prompt] = prompts(model.requests[-1])
    assert 'Tool call: look({"item": "lamp"})' in prompt and "Result of look: found lamp" in prompt


def test_the_same_request_is_not_answered_twice(model, make_agent):
    model.call("look", {"item": "x"}, call_id="c1")
    model.reply("done")

    async def scenario():
        client = Client(make_agent())
        await client.run("go")
        repeated = Client(client.agent)
        assert (await repeated.run("go"))[-1].code == "no_new_message"

    run(scenario())
    assert ran == ["look x"]


def test_partial_answers_do_not_count_as_changes(model, make_agent):
    async def scenario():
        client = Client(make_agent())
        await two_turns(client, model)
        partial = client.messages[1].model_copy(update={"id": "partial", "content": "par"})
        model.reply("THREE")
        client.messages.append(partial)
        await client.run("third")

    run(scenario())
    first, second, third = prompts(model.requests[-1])
    assert (first, second) == ("first", "second") and third.endswith("third")


def test_no_approval_survives_a_changed_conversation(model, make_agent):
    model.respond(call("pay", '{"amount": 5}', "c1"), call("pay", '{"amount": 6}', "c2"))

    async def scenario():
        client = Client(make_agent())
        interrupts = (await client.run("buy both")).interrupts
        original = client.messages
        client.messages = [edited(original[0], "buy nothing"), *original[1:]]
        changed = await client.run(resume=[approve(i) for i in interrupts])
        assert changed[-1].code == "history_changed"
        assert (await client.run())[-1].code == "interrupt_open"
        assert ran == []

        # Cancelled, they are gone, and the changed message is answered.
        client.messages = client.messages[:1]
        cancel = [{"interruptId": i.id, "status": "cancelled"} for i in interrupts]
        model.reply("nothing bought")
        assert (await client.run(resume=cancel)).text == "nothing bought"
        late = await client.run(resume=[approve(i) for i in interrupts])
        assert late[-1].code == "interrupt_not_found"

    run(scenario())
    assert ran == []
    assert prompts(model.requests[-1]) == ["buy nothing"]


def test_a_changed_conversation_drops_an_open_client_tool(model, make_agent):
    model.call("pick_color", {}, call_id="b1")
    model.reply("fine")

    async def scenario():
        client = Client(make_agent(), tools=[client_tool()])
        await client.run("paint")
        client.messages = [edited(client.messages[0], "do not paint")]
        assert (await client.run()).text == "fine"

    run(scenario())
    assert prompts(model.requests[-1]) == ["do not paint"]
    assert outputs(model.requests[-1]) == {}


def test_a_failed_message_can_be_edited(model, make_agent):
    async def scenario():
        client = Client(make_agent())
        await two_turns(client, model)
        model.events(*failure())
        assert (await client.run("third"))[-1].type.value == "RUN_ERROR"
        client.messages[-1] = edited(client.messages[-1], "THIRD")
        model.reply("ok")
        assert (await client.run()).text == "ok"

    run(scenario())
    text = "\n".join(prompts(model.requests[-1]))
    assert "THIRD" in text and "third" not in text


def test_a_message_put_between_others_is_not_dropped(model, make_agent):
    async def scenario():
        client = Client(make_agent())
        await two_turns(client, model)
        extra = client.messages[0].model_copy(update={"id": "x", "content": "between"})
        client.messages.insert(2, extra)
        model.reply("ok")
        await client.run("third")

    run(scenario())
    [prompt] = prompts(model.requests[-1])
    assert prompt.index("between") < prompt.index("second") < prompt.index("third")


def test_a_request_without_messages_changes_nothing(model, make_agent):
    model.call("pay", {"amount": 5}, call_id="c1")
    model.reply("thanks")
    model.reply("sure")

    async def scenario():
        client = Client(make_agent())
        [interrupt] = (await client.run("buy")).interrupts
        bare = Client(client.agent, name="bare")
        await bare.run(resume=[approve(interrupt)])
        client.messages += bare.messages
        await client.run("more")

    run(scenario())
    assert prompts(model.requests[-1])[0] == "buy" and prompts(model.requests[-1])[-1] == "more"
    assert ran == ["pay 5"]


def test_text_before_a_pause_stays_known(model, make_agent):
    text = {
        "type": "message",
        "role": "assistant",
        "id": "m1",
        "content": [{"type": "output_text", "text": "THE PLAN"}],
    }
    model.respond(text, call("pay", '{"amount": 5}', "c1"))
    model.reply("thanks")
    model.reply("sure")

    async def scenario():
        client = Client(make_agent())
        [interrupt] = (await client.run("buy")).interrupts
        await client.run(resume=[approve(interrupt)])
        await client.run("more")

    run(scenario())
    for request in model.requests[1:]:
        assert json.dumps(request["input"]).count("THE PLAN") == 1


def test_an_unknown_thread_goes_on_from_a_client_tool_result(model, make_agent):
    model.reply("painted")

    async def scenario():
        client = Client(make_agent(), tools=[client_tool()])
        picked = ToolCall(id="b1", function=FunctionCall(name="pick_color", arguments="{}"))
        client.messages = [
            UserMessage(id="u1", content="paint"),
            AssistantMessage(id="a1", tool_calls=[picked]),
        ]
        assert (await client.run())[-1].code == "no_new_message"
        assert (await client.run(results={"b1": "red"})).text == "painted"

    run(scenario())
    [prompt] = prompts(model.requests[0])
    assert "User: paint" in prompt and "Result of pick_color: red" in prompt


def test_a_tool_that_may_have_run_blocks_a_changed_conversation(model, make_agent):
    if not make_agent.checkpoint:
        pytest.skip("only a checkpoint can tell")

    @function_tool
    async def send() -> str:
        """Send."""
        ran.append("send")
        await asyncio.sleep(60)
        return "sent"

    model.call("send", {}, call_id="c1")

    async def scenario():
        client = Client(make_agent([send]))
        task = asyncio.create_task(client.run("go"))
        while not ran:
            await asyncio.sleep(0.01)
        await client.agent.cancel("thread")
        await task
        client.messages = [edited(client.messages[0], "go on")]
        assert (await client.run())[-1].code == "tool_outcome_unknown"

    run(scenario())
    assert ran == ["send"]


def test_state_carries_over_to_a_message_sent_with_an_answer(model, make_agent):
    @function_tool
    def note(item: str) -> str:
        """Note."""
        state = shared_state()
        state.update(items=[*state.value["items"], item])
        return "noted"

    if make_agent.checkpoint:
        pytest.skip("one turn: the message is part of the prompt that goes on")
    model.respond(call("note", '{"item": "b"}', "c1"), call("pay", '{"amount": 1}', "c2"))
    model.reply("done")
    model.call("note", {"item": "c"}, call_id="c3")
    model.reply("done")

    async def scenario():
        client = Client(make_agent([note, pay]))
        [interrupt] = (await client.run("go", state={"items": ["a"]})).interrupts
        return await client.run("more", resume=[approve(interrupt)], state={"items": ["a", "b"]})

    snapshots = run(scenario()).of("STATE_SNAPSHOT")
    assert snapshots[-1].snapshot == {"items": ["a", "b", "c"]}


def note(text):
    """A message the client adds on its own."""
    return AssistantMessage(id=f"note-{text}", content=text)


def test_notes_of_the_client_do_not_void_an_approval(model, make_agent):
    model.reply("ONE")
    model.call("pay", {"amount": 5}, call_id="c1")
    model.reply("thanks")

    async def scenario():
        client = Client(make_agent())
        await client.run("first")
        client.messages += [UserMessage(id="u2", content="second"), note("local")]
        [interrupt] = (await client.run("buy")).interrupts
        assert (await client.run(resume=[approve(interrupt)])).text == "thanks"

    run(scenario())
    assert ran == ["pay 5"]


def test_a_note_alone_is_not_answered(model, make_agent):
    model.reply("ONE")

    async def scenario():
        client = Client(make_agent())
        await client.run("first")
        client.messages.append(note("local"))
        assert (await client.run())[-1].code == "no_new_message"

    run(scenario())
    assert len(model.requests) == 1


def test_a_first_message_that_failed_midway_can_be_sent_again(model, make_agent):
    if make_agent.checkpoint:
        pytest.skip("a checkpoint keeps the message, so it is not new")
    created, *rest = failure()
    item = {"type": "message", "role": "assistant", "id": "m", "content": []}
    delta = {"item_id": "m", "output_index": 0, "content_index": 0, "delta": "par"}
    model.events(
        created,
        {"type": "response.output_item.added", "output_index": 0, "item": item},
        {"type": "response.output_text.delta", **delta},
        *rest,
    )
    model.reply("whole")

    async def scenario():
        client = Client(make_agent())
        failed = await client.run("first")
        assert failed.text == "par" and failed[-1].type.value == "RUN_ERROR"
        assert (await client.run()).text == "whole"

    run(scenario())
