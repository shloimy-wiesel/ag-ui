"""Everything here relies on SDK details that are not documented as stable.

The rest of the package uses the SDK's public API only. What is left has no
public counterpart in 1.0.0a7:

* what a checkpoint says about the calls of a turn that was cut short, and
  the output of a call run by ``Agent.resume_approval()``, which returns none;
* which subagent an item is about: its fields are only in ``UnknownItem.raw``;
* the names of the runtime's own tools.

A checkpoint this module cannot read stops the run before any tool runs.
``tests/codex/test_sdk_contract.py`` checks each assumption against the SDK.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from openai_agents.codex import Agent, Environment

logger = logging.getLogger(__name__)

TESTED_VERSION = "1.0.0a7"

COMMAND_TOOL = "exec_command"
PATCH_TOOL = "apply_patch"

WORKSPACE_TOOLS = frozenset({COMMAND_TOOL, "write_stdin", PATCH_TOOL, "view_image"})
"""What the runtime offers for an environment: commands, patches and files."""

CODE_MODE_TOOLS = frozenset({"exec", "wait"})
"""What the runtime offers in Code Mode, which runs scripts that call the tools."""

SUBAGENT_WORK_TOOL = "followup_task"
"""Gives a subagent that was already started more work."""


def runtime_tools(agent: Agent, environment: Environment | None) -> frozenset[str]:
    """Names the runtime may use itself. A tool of that name does not replace its own."""
    names = WORKSPACE_TOOLS if environment is not None else frozenset()
    seen, left = set(), [agent]
    while left:
        current = left.pop()
        if id(current) not in seen:
            seen.add(id(current))
            left += current.handoffs
            if current.tool_mode != "direct":  # The model decides.
                names |= CODE_MODE_TOOLS
    return names


def warn_if_untested() -> None:
    """Log a warning when the installed SDK is not the one this was tested with."""
    try:
        installed = version("openai-agents")
    except PackageNotFoundError:
        return
    if installed != TESTED_VERSION:
        logger.warning(
            "ag_ui_openai_agents.codex is tested with openai-agents %s; %s is installed",
            TESTED_VERSION,
            installed,
        )


def fingerprint(state: Mapping[str, Any] | None) -> str:
    """Identifies a session's saved state without looking into it."""
    if state is None:
        return ""
    return hashlib.sha256(json.dumps(state, sort_keys=True, default=str).encode()).hexdigest()


@dataclass(frozen=True)
class SavedCall:
    """A Python tool call of a turn that was cut short."""

    name: str
    arguments: dict[str, Any]
    needs_approval: bool
    output: list[Any] | None
    """None if the call has not finished, or nobody knows whether it did."""


@dataclass(frozen=True)
class SavedTurn:
    """A turn that was cut short, as its checkpoint has it."""

    turn_id: str
    calls: dict[str, SavedCall]


def saved_turn(state: Mapping[str, Any] | None) -> SavedTurn | None:
    """The turn a session has to recover before it can go on, if any.

    Raises:
        RuntimeError: The checkpoint has a form this module does not know.
    """
    recovery = (state or {}).get("sdk_recovery")
    if recovery is None:
        return None
    try:
        if recovery["version"] != 1:
            raise ValueError("unknown version")
        return SavedTurn(
            recovery["turn_id"],
            {
                call_id: SavedCall(
                    name=call["name"],
                    arguments=call["arguments"],
                    needs_approval="approval" in call,
                    output=call["output"]["contentItems"] if "output" in call else None,
                )
                for call_id, call in recovery["calls"].items()
            },
        )
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise RuntimeError(
            "Cannot read this checkpoint: the installed openai-agents version is not supported"
        ) from error


@dataclass(frozen=True)
class SubagentActivity:
    """Something the main agent did with a native subagent, or its end."""

    kind: str
    """``started``, ``interacted`` or ``completed``."""
    thread_id: str
    name: str
    call_id: str
    """The call that spawned or addressed it."""


def subagent_activity(raw: Mapping[str, Any]) -> SubagentActivity | None:
    """Read an ``UnknownItem``, or return None if it is about something else."""
    thread_id = raw.get("agentThreadId")
    if raw.get("type") != "subAgentActivity" or not isinstance(thread_id, str):
        return None
    path = raw.get("agentPath") or thread_id
    return SubagentActivity(
        str(raw.get("kind")), thread_id, str(path).rsplit("/", 1)[-1], str(raw.get("id"))
    )
