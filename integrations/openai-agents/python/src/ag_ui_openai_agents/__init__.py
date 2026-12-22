"""OpenAI Agents SDK × AG-UI Protocol integration.

Compose it yourself (recommended, full control of the agent and server): AGUITranslator, TranslatedInput.
Serve a fixed agent instead (less code, less control): OpenAIAgentsAgent, add_openai_agents_fastapi_endpoint.
OpenAI Agents SDK v1 alpha (Codex runtime, experimental): ag_ui_openai_agents.codex.
Need a custom mapping? Subclass a translator in ag_ui_openai_agents.engine.
"""

from typing import TYPE_CHECKING

from ._lazy import lazy_exports

if TYPE_CHECKING:
    from .agent import OpenAIAgentsAgent
    from .approvals import ApprovalSigner, ConsumedTokens, default_approval_signer
    from .endpoint import add_openai_agents_fastapi_endpoint
    from .engine import TranslatedInput
    from .interrupts import ResumedInput, approval_interrupts, resume_tool_calls
    from .state import SharedState, shared_state, use_shared_state
    from .translator import AGUITranslator

__version__ = "0.1.0"

__all__ = [
    "add_openai_agents_fastapi_endpoint",
    "AGUITranslator",
    "ApprovalSigner",
    "ConsumedTokens",
    "OpenAIAgentsAgent",
    "ResumedInput",
    "SharedState",
    "TranslatedInput",
    "approval_interrupts",
    "default_approval_signer",
    "resume_tool_calls",
    "shared_state",
    "use_shared_state",
]

if not TYPE_CHECKING:  # Hidden from type checkers, which would accept any name.
    __getattr__, __dir__ = lazy_exports(
        __name__,
        globals(),
        {
            "OpenAIAgentsAgent": "agent",
            "ApprovalSigner": "approvals",
            "ConsumedTokens": "approvals",
            "default_approval_signer": "approvals",
            "add_openai_agents_fastapi_endpoint": "endpoint",
            "TranslatedInput": "engine",
            "ResumedInput": "interrupts",
            "approval_interrupts": "interrupts",
            "resume_tool_calls": "interrupts",
            "SharedState": "state",
            "shared_state": "state",
            "use_shared_state": "state",
            "AGUITranslator": "translator",
        },
    )
