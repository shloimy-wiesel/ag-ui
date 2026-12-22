"""An OpenAI Agents SDK v1 alpha (Codex runtime) agent served over AG-UI.

Two agents, one per way of keeping a turn that waits for the user:

/support    Function tools and an approval, saved on disk: stop the server
            while it waits for the approval, start it again, and approve.
/workspace  Commands, file edits and subagents in a scratch folder. A turn
            that waits for an approval is kept in memory.
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from openai_agents.codex import Agent, LocalEnvironment, function_tool

from ag_ui_openai_agents import shared_state
from ag_ui_openai_agents.codex import CodexAgent, CodexStore, add_codex_fastapi_endpoint

DATA = Path(os.environ.get("CODEX_EXAMPLE_DATA", Path(__file__).parent / ".data"))
WORKSPACE = DATA / "workspace"
WORKSPACE.mkdir(parents=True, exist_ok=True)
MODEL = os.environ["OPENAI_MODEL"]


@function_tool
def find_order(order_id: str) -> dict[str, str]:
    """Look up an order."""
    return {"order_id": order_id, "item": "Desk lamp", "status": "delivered"}


@function_tool(needs_approval=True, approval_revision="1")
def refund_order(order_id: str) -> str:
    """Refund an order. The user approves it first."""
    state = shared_state()
    state.update(refunds=[*(state.value.get("refunds") or []), order_id])
    return f"Refunded order {order_id}."


support = CodexAgent(
    Agent(
        name="support",
        model=MODEL,
        instructions="You are a support agent. Look an order up before you refund it.",
        tools=[find_order, refund_order],
        tool_mode="direct",
        subagents=False,
    ),
    store=CodexStore.sqlite(DATA / "support.db", checkpoint_during_turn=True),
    max_turns=20,
)

workspace = CodexAgent(
    Agent(name="workspace", model=MODEL, subagents=True),
    store=CodexStore.sqlite(DATA / "workspace.db"),
    environment=LocalEnvironment(workspace_directory=str(WORKSPACE)),
    subagent_events=True,
    activities=True,  # Shows commands, their output and diffs to the client.
    max_turns=40,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await support.aclose()
    await workspace.aclose()


app = FastAPI(title="AG-UI Codex runtime example", lifespan=lifespan)
add_codex_fastapi_endpoint(app, support, "/support")
add_codex_fastapi_endpoint(app, workspace, "/workspace")


if __name__ == "__main__":
    uvicorn.run(
        app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8034"))
    )
