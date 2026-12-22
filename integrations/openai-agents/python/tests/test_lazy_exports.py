"""The package loads its adapters on first use, so either SDK can be missing."""

import importlib.util
import subprocess
import sys

import pytest


def test_importing_the_package_loads_no_sdk():
    code = (
        "import sys, ag_ui_openai_agents, ag_ui_openai_agents.engine\n"
        "from ag_ui_openai_agents import shared_state\n"
        "assert not {'agents', 'openai_agents'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_unknown_names_are_attribute_errors():
    import ag_ui_openai_agents

    assert not hasattr(ag_ui_openai_agents, "nope")


@pytest.mark.skipif(importlib.util.find_spec("agents") is None, reason="needs the classic SDK")
def test_every_export_resolves():
    import ag_ui_openai_agents
    import ag_ui_openai_agents.engine as engine

    for module in (ag_ui_openai_agents, engine):
        assert set(module.__all__) <= set(dir(module))
        for name in module.__all__:
            assert getattr(module, name) is not None


@pytest.mark.skipif(
    importlib.util.find_spec("openai_agents") is not None, reason="the v1 SDK is installed"
)
def test_the_codex_adapter_explains_which_sdk_it_needs():
    with pytest.raises(ImportError, match="v1 alpha"):
        import ag_ui_openai_agents.codex  # noqa: F401
