"""FastAPI endpoint helper for a ``CodexAgent``."""

from __future__ import annotations

from fastapi import FastAPI

from ..endpoint import mount_agent
from .agent import CodexAgent


def add_codex_fastapi_endpoint(
    app: FastAPI, agent: CodexAgent, path: str = "/", *, include_health: bool = True
) -> None:
    """Serve ``agent`` over AG-UI (SSE) at ``path``.

    The client chooses ``thread_id``, and it alone selects the stored
    conversation. Check that the caller may use it before the run starts, for
    example in a FastAPI dependency or middleware.

    Call ``await agent.aclose()`` when the application shuts down.

    Args:
        app: The FastAPI application to register the route on.
        agent: The agent to serve.
        path: The POST path for the agent. Defaults to "/".
        include_health: Also register ``GET {path}/health``.
    """
    mount_agent(app, agent, path, include_health=include_health)
