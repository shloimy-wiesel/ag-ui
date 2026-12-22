"""Experimental AG-UI adapter for the OpenAI Agents SDK v1 alpha (Codex runtime).

Tested with ``openai-agents`` 1.0.0a7. The SDK is an alpha: expect both it and
this module to change. The classic adapter in ``ag_ui_openai_agents`` is
separate and unaffected.

Example:
    from openai_agents.codex import Agent
    from ag_ui_openai_agents.codex import CodexAgent, add_codex_fastapi_endpoint

    agent = CodexAgent(Agent(model="...", tools=[...]))
    add_codex_fastapi_endpoint(app, agent, "/agent")
"""

try:
    import openai_agents.codex as _sdk  # noqa: F401
except ModuleNotFoundError as error:
    if error.name not in ("openai_agents", "openai_agents.codex"):
        raise
    raise ImportError(
        "ag_ui_openai_agents.codex needs the OpenAI Agents SDK v1 alpha (openai-agents 1.0.0a7), "
        "which is installed from its GitHub release. See the package README.",
        name=error.name,
    ) from error

from .agent import CodexAgent, CodexRequestError
from .endpoint import add_codex_fastapi_endpoint
from .store import (
    CodexStore,
    InMemoryThreadStore,
    SQLiteThreadStore,
    ThreadRecord,
    ThreadStore,
)

__all__ = [
    "CodexAgent",
    "CodexRequestError",
    "CodexStore",
    "InMemoryThreadStore",
    "SQLiteThreadStore",
    "ThreadRecord",
    "ThreadStore",
    "add_codex_fastapi_endpoint",
]
