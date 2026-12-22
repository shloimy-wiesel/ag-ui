"""A server process for test_workers.py: one command per stdin line, one reply per stdout line."""

import asyncio
import json
import sys
from pathlib import Path

from openai_agents.codex import Agent, function_tool
from openai_agents.codex.testing import mock_responses

from ag_ui.core import RunAgentInput
from ag_ui_openai_agents.codex import CodexAgent, CodexStore, agent as agent_module

folder, name, checkpoints, approval = Path(sys.argv[1]), sys.argv[2], *map(int, sys.argv[3:5])
agent_module.THREAD_LOCK_TIMEOUT = float(sys.argv[5])


def pay(amount: int) -> str:
    """Pay."""
    with open(folder / "paid", "a", encoding="utf-8") as log:
        log.write(f"{name}\n")
    return "paid"


async def main():
    options = {"needs_approval": True, "approval_revision": "1"} if approval else {}
    agent = CodexAgent(
        Agent(
            model="test",
            tool_mode="direct",
            subagents=False,
            tools=[function_tool(**options)(pay)],
        ),
        store=CodexStore.sqlite(folder / "agent.db", checkpoint_during_turn=bool(checkpoints)),
    )
    print("ready", flush=True)
    while line := await asyncio.to_thread(sys.stdin.readline):
        events = [event async for event in agent.run_streamed(RunAgentInput(**json.loads(line)))]
        print(events[-1].model_dump_json(by_alias=True, exclude_none=True), flush=True)
    await agent.aclose()


with mock_responses(folder / f"codex-{name}") as model:
    model.call("pay", {"amount": 5}, call_id="c1")
    for _ in range(3):
        model.reply("done")
    try:
        asyncio.run(main())
    finally:
        model._replies.clear()
