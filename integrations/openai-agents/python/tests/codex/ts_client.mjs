// Runs the workspace's @ag-ui/client for wire.py: one JSON request per stdin
// line, one JSON reply per stdout line. {"sse"} replays a recorded stream into
// a fresh HttpAgent; {"url"} runs an agent, kept per thread, against a server.
import { createInterface } from "node:readline";

const { HttpAgent } = await import(process.argv[2]);
const agents = new Map();
console.log = console.error; // stdout carries replies only

function agentFor({ sse, url, thread }) {
  if (sse !== undefined) {
    const headers = { "content-type": "text/event-stream" };
    return new HttpAgent({ url: "http://unused/", fetch: async () => new Response(sse, { headers }) });
  }
  const key = `${url} ${thread}`;
  if (!agents.has(key)) agents.set(key, new HttpAgent({ url, threadId: thread }));
  return agents.get(key);
}

for await (const line of createInterface({ input: process.stdin })) {
  const request = JSON.parse(line);
  const agent = agentFor(request);
  const events = [];
  let error = null;
  for (const message of request.messages ?? []) agent.addMessage(message);
  try {
    await agent.runAgent(request.run, {
      onEvent: ({ event }) => {
        events.push(event);
        if (event.type === request.abortOn) agent.abortRun();
      },
    });
  } catch (e) {
    error = String(e?.message ?? e);
  }
  const { messages, state, pendingInterrupts: interrupts } = agent;
  process.stdout.write(JSON.stringify({ error, events, messages, state, interrupts }) + "\n");
}
