"""Package exports that load on first use.

The classic adapter imports ``agents``, which the OpenAI Agents SDK v1 alpha
does not ship; the ``codex`` adapter imports ``openai_agents.codex``, which v0
does not ship. Loading exports on first use lets one package serve both.
"""

from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Any


def lazy_exports(
    package: str, namespace: dict[str, Any], exports: Mapping[str, str]
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Build a package's module-level ``__getattr__`` and ``__dir__`` (PEP 562).

    Args:
        package: The package's ``__name__``.
        namespace: The package's ``globals()``, where loaded exports are kept.
        exports: Public name to the submodule that defines it.
    """
    submodules = frozenset(exports.values())

    def load(name: str) -> Any:
        if name not in exports and name not in submodules:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        try:
            module = import_module(f"{package}.{exports.get(name, name)}")
        except ModuleNotFoundError as error:
            if error.name != "agents":
                raise
            raise ImportError(
                f"{package}.{name} needs the classic OpenAI Agents SDK (openai-agents 0.x), "
                "which provides the 'agents' module. With the v1 alpha, use "
                "ag_ui_openai_agents.codex instead.",
                name="agents",
            ) from error
        if name in exports:
            namespace[name] = getattr(module, name)
            return namespace[name]
        return module

    def names() -> list[str]:
        return sorted({*namespace, *exports, *submodules})

    return load, names
