"""What ``codex/_sdk.py`` assumes about the SDK beyond its documentation.

If one of these fails after an SDK update, change ``_sdk.py`` first.
"""

import asyncio
import logging

import pytest

from .conftest import call, failure, run

from openai_agents.codex import (
    Agent,
    InMemorySessionStorage,
    ItemCompleted,
    ItemStarted,
    LocalEnvironment,
    RunError,
    SQLiteSessionStorage,
    UnknownItem,
    function_tool,
)

from ag_ui_openai_agents.codex import _sdk


@function_tool(needs_approval=True, approval_revision="1")
def pay(amount: int) -> str:
    return f"paid {amount}"


def agent(**options):
    return Agent(
        **{"model": "test", "tool_mode": "direct", "subagents": False, "tools": [pay], **options}
    )


def test_a_saved_turn_can_be_read_and_an_approved_call_has_its_output(model, tmp_path):
    model.respond(call("pay", '{"amount": 5}', "c1"))
    storage = SQLiteSessionStorage(tmp_path / "s.db", checkpoint_during_turn=True)

    async def scenario():
        waiting = asyncio.Event()

        async def handler(request):
            waiting.set()
            return await asyncio.Event().wait()

        session_id = None

        async def turn():
            nonlocal session_id
            async with agent(approval_handler=handler).session(storage=storage) as session:
                session_id = session.id
                async with session.stream("buy") as stream:
                    async for _ in stream:
                        pass

        task = asyncio.create_task(turn())
        await waiting.wait()
        task.cancel()
        await asyncio.wait([task])

        async def saved():
            async with storage.lock(session_id) as stored:
                return _sdk.saved_turn(stored.state)

        before = await saved()
        assert before.calls == {"c1": _sdk.SavedCall("pay", {"amount": 5}, True, None)}

        # The public way to learn the same, minus name and arguments.
        with pytest.raises(RunError) as refused:
            async with agent().session(storage=storage, session_id=session_id) as session:
                await session.run("go on")
        assert refused.value.code == "approval_pending"
        assert refused.value.details["turn_id"] == before.turn_id

        async def allow(request):
            return True

        await agent(approval_handler=allow).resume_approval(
            session_id, storage=storage, turn_id=before.turn_id, call_id="c1"
        )
        after = (await saved()).calls["c1"]
        assert after.needs_approval is False
        assert after.output == [{"type": "inputText", "text": "paid 5"}]

    run(scenario())


def test_a_checkpoint_of_another_form_is_refused():
    assert _sdk.saved_turn(None) is None and _sdk.saved_turn({"items": []}) is None
    good = {"version": 1, "turn_id": "t", "calls": {}}
    assert _sdk.saved_turn({"sdk_recovery": good}).turn_id == "t"
    for bad in ({**good, "version": 2}, {"version": 1}, {**good, "calls": {"c": {}}}, []):
        with pytest.raises(RuntimeError, match="not supported"):
            _sdk.saved_turn({"sdk_recovery": bad})


@pytest.mark.parametrize("kind", ["memory", "sqlite", "checkpoint"])
@pytest.mark.parametrize("ending", ["answer", "failure", "failure after a tool"])
def test_a_session_changes_exactly_when_it_keeps_the_prompt(model, tmp_path, kind, ending):
    storage = (
        InMemorySessionStorage()
        if kind == "memory"
        else SQLiteSessionStorage(tmp_path / "s.db", checkpoint_during_turn=kind == "checkpoint")
    )

    @function_tool
    def look() -> str:
        return "seen"

    model.reply("hello")
    if ending == "failure after a tool":
        model.call("look", {}, call_id="c1")
    if ending == "answer":
        model.reply("fine")
    else:
        model.events(*failure())

    async def scenario():
        session_id = (await agent().run("hi", storage=storage)).session_id
        # Other tools and instructions must not count as a change.
        other = agent(tools=[pay, look], instructions="Be brief.")
        async with other.session(storage=storage, session_id=session_id) as session:
            before = _sdk.fingerprint(session.snapshot())
            try:
                await session.run("REMEMBER THIS")
            except RunError:
                assert ending != "answer"
        async with storage.lock(session_id) as stored:
            changed = _sdk.fingerprint(stored.state) != before
            assert changed == ("REMEMBER THIS" in stored.state.to_json())
            assert changed == (ending == "answer" or kind == "checkpoint")

    run(scenario())


def test_subagent_items_say_which_subagent_and_call(model):
    model.respond(
        {
            "type": "function_call",
            "namespace": "collaboration",
            "name": "spawn_agent",
            "arguments": '{"message": "go", "task_name": "alpha", "fork_turns": "none"}',
            "call_id": "sp1",
        }
    )
    model.reply("done")
    model.subagent().reply("ok")

    async def scenario():
        found = []
        async with agent(subagents=True).session() as session:
            async with session.stream("go") as stream:
                async for event in stream:
                    if isinstance(event, (ItemStarted, ItemCompleted)) and isinstance(
                        event.item, UnknownItem
                    ):
                        found.append(_sdk.subagent_activity(event.item.raw))
        return [item for item in found if item is not None]

    started = run(scenario())[0]
    assert (started.kind, started.name, started.call_id) == ("started", "alpha", "sp1")


def test_session_locks_exclude_each_other_and_store_nothing(tmp_path):
    async def scenario(storage):
        async with storage.lock("ag-ui-thread-x"):
            with pytest.raises(RunError) as busy:
                async with storage.lock("ag-ui-thread-x"):
                    pass
            assert busy.value.code == "conversation_busy"
            async with storage.lock("another"):
                pass
        async with storage.lock("ag-ui-thread-x") as stored:
            assert stored.state is None

    run(scenario(InMemorySessionStorage()))
    run(scenario(SQLiteSessionStorage(tmp_path / "s.db")))


def test_another_sdk_version_is_reported(monkeypatch, caplog):
    monkeypatch.setattr(_sdk, "version", lambda name: "1.0.0")
    with caplog.at_level(logging.WARNING):
        _sdk.warn_if_untested()
    assert "tested with openai-agents 1.0.0a7; 1.0.0 is installed" in caplog.text


def test_the_runtime_offers_the_tools_that_are_hidden(model, tmp_path):
    model.reply("hi")
    model.reply("hi")

    async def scenario():
        here = LocalEnvironment(workspace_directory=str(tmp_path))
        await agent(tools=[], subagents=True).run("go", environment=here)
        await agent(tools=[], subagents=True, model="gpt-6.2-sol", tool_mode=None).run("go")

    run(scenario())
    plain = {tool.get("name") for tool in model.requests[0]["tools"]}
    code_mode = {
        tool["name"]
        for item in model.requests[1]["input"]
        for group in item.get("tools", [])
        for tool in group["tools"]
    }
    # The runtime offers its patch tool only to models it knows can use it.
    assert _sdk.WORKSPACE_TOOLS - {_sdk.PATCH_TOOL} <= plain
    assert _sdk.CODE_MODE_TOOLS <= code_mode
    assert _sdk.SUBAGENT_WORK_TOOL in code_mode
