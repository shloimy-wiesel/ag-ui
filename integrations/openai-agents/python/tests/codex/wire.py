"""Checks streams as a client receives them: the AG-UI schema and the TypeScript client."""

import atexit
import json
import os
import shutil
import subprocess
from functools import cache
from pathlib import Path

from jsonschema import Draft202012Validator

from ag_ui.encoder import EventEncoder

REPO = Path(__file__).resolve().parents[5]
CLIENT = REPO / "sdks/typescript/packages/client/dist/index.mjs"
# Read at import: mock_responses() replaces the environment while a test runs.
REQUIRED = bool(os.environ.get("AG_UI_REQUIRE_TS_CLIENT"))


@cache
def _validators():
    schema = json.loads((REPO / "spec/1.0/schema.json").read_text(encoding="utf-8"))
    return {
        definition["properties"]["type"]["const"]: Draft202012Validator(
            {**schema, "$ref": f"#/$defs/{name}"}
        )
        for name, definition in schema["$defs"].items()
        if name.endswith("Event") and "const" in definition.get("properties", {}).get("type", {})
    }


@cache
def _client():
    """The running client, or why there is none."""
    node = shutil.which("node")
    missing = None if node else "Node.js is not installed"
    if node and not CLIENT.exists():
        missing = "@ag-ui/client is not built (pnpm exec nx build @ag-ui/client)"
    if missing:
        if REQUIRED:
            raise RuntimeError(missing)
        return missing
    process = subprocess.Popen(
        [node, str(Path(__file__).with_name("ts_client.mjs")), CLIENT.as_uri()],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    atexit.register(process.kill)
    return process


def why_no_client():
    """Why the TypeScript client cannot run, or None if it can."""
    client = _client()
    return client if isinstance(client, str) else None


def ask(request):
    """Send one request to ts_client.mjs and return its reply."""
    process = _client()
    process.stdin.write(json.dumps(request) + "\n")
    process.stdin.flush()
    return json.loads(process.stdout.readline())


def check_wire(events):
    """Every event matches the schema, and the TypeScript client accepts the stream."""
    encoder = EventEncoder()
    frames = [encoder.encode(event) for event in events]
    for frame in frames:
        event = json.loads(frame.removeprefix("data: "))
        errors = [
            f"{error.json_path}: {error.message}"
            for error in _validators()[event["type"]].iter_errors(event)
        ]
        assert not errors, f"{event['type']} does not match the schema: {errors}"
    if why_no_client() is None:
        reply = ask({"sse": "".join(frames)})
        assert reply["error"] is None, reply["error"]
        assert [e["type"] for e in reply["events"]] == [e.type.value for e in events]
