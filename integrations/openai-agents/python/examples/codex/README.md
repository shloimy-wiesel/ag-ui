# Codex runtime example (experimental)

Serves two agents of the OpenAI Agents SDK v1 alpha over AG-UI:

- `POST /support`: function tools, one of which needs approval. A turn that
  waits for the approval is saved on disk and survives a restart.
- `POST /workspace`: shell commands, file edits and subagents in
  `.data/workspace`.

It is separate from the other examples because the alpha cannot be installed
next to the classic SDK.

## Run it

From this folder, on Linux x86-64 (other wheels are in the
[release notes](https://github.com/openai/openai-agents-python/releases/tag/v1.0.0-alpha.7)):

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ../..
pip install "openai-agents @ https://github.com/openai/openai-agents-python/releases/download/v1.0.0-alpha.7/openai_agents-1.0.0a7-cp310-abi3-manylinux_2_28_x86_64.whl#sha256=f9b514fbe191ba4a78644355840774498855087b9b24717f6989fa5e106abffb"

export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="..."   # a model your project can use with Codex
python server.py
```

The server listens on `127.0.0.1:8034`. It has no authentication, and
`/workspace` runs commands on your machine: keep it local.

## Try it

```bash
curl -N http://127.0.0.1:8034/support -H 'content-type: application/json' -d '{
  "threadId": "t1", "runId": "r1",
  "messages": [{"id": "m1", "role": "user", "content": "Refund order A12"}]
}'
```

The run ends with an interrupt. Restart the server if you like, then approve it
with the interrupt's `id`:

```bash
curl -N http://127.0.0.1:8034/support -H 'content-type: application/json' -d '{
  "threadId": "t1", "runId": "r2", "messages": [],
  "resume": [{"interruptId": "<id>", "status": "resolved", "payload": {"approved": true}}]
}'
```
