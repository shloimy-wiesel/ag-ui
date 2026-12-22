"""The FastAPI endpoint, and importing the package without the classic SDK."""

import json

import pytest

from .conftest import run  # noqa: F401 — skips this module without the v1 SDK

from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai_agents.codex import Agent

import ag_ui_openai_agents
from ag_ui_openai_agents.codex import CodexAgent, add_codex_fastapi_endpoint


def test_a_request_streams_as_sse(model):
    model.reply("Hello")
    app = FastAPI()
    agent = CodexAgent(Agent(name="helper", model="test", subagents=False))
    add_codex_fastapi_endpoint(app, agent, "/codex")
    body = {
        "threadId": "t",
        "runId": "r",
        "messages": [{"id": "u", "role": "user", "content": "hi"}],
    }
    with TestClient(app) as client:
        assert client.get("/codex/health").json()["agent"] == {"name": "helper"}
        response = client.post("/codex", json=body)
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line]
    assert events[0]["type"] == "RUN_STARTED" and events[-1]["type"] == "RUN_FINISHED"
    assert "Hello" in [event.get("delta") for event in events]


def test_images_are_refused_clearly(model):
    app = FastAPI()
    add_codex_fastapi_endpoint(app, CodexAgent(Agent(model="test", subagents=False)))
    image = {"type": "image", "source": {"type": "url", "value": "https://example.com/a.png"}}
    body = {
        "threadId": "t",
        "runId": "r",
        "messages": [{"id": "u", "role": "user", "content": [image]}],
    }
    with TestClient(app) as client:
        last = client.post("/", json=body).text.strip().splitlines()[-1]
        assert json.loads(last[6:])["code"] == "unsupported_input"
        # It stays in the client's history, and must not block the thread.
        model.reply("fine")
        body["messages"].append({"id": "u2", "role": "user", "content": "just text"})
        last = client.post("/", json=body).text.strip().splitlines()[-1]
        assert json.loads(last[6:])["type"] == "RUN_FINISHED"


def test_classic_names_explain_which_sdk_they_need():
    try:
        import agents  # noqa: F401
    except ModuleNotFoundError:
        pass
    else:
        pytest.skip("the classic SDK is installed")
    with pytest.raises(ImportError, match="ag_ui_openai_agents.codex"):
        ag_ui_openai_agents.OpenAIAgentsAgent
