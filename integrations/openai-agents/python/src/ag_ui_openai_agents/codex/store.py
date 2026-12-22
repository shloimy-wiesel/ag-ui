"""Where a ``CodexAgent`` keeps its conversations between requests.

The Codex runtime owns the conversation history and names each session itself,
so two things are stored: the SDK's session snapshots, and which session
belongs to an AG-UI thread.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
from contextlib import AbstractAsyncContextManager, closing
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from openai_agents.codex import InMemorySessionStorage, SessionStorage, SQLiteSessionStorage

from .history import HistoryEntry


@dataclass
class SentPrompt:
    """A prompt given to the runtime.

    A turn can fail or be cut off before or after the runtime saves its
    prompt, or the process can die. Whether the session has it is therefore
    told by whether the session changed.
    """

    messages: list[HistoryEntry]
    """The client messages it was made from."""

    before: str
    """Fingerprint of the session before the prompt."""


@dataclass
class ThreadRecord:
    """What the adapter remembers about one AG-UI thread."""

    session_id: str
    """The SDK session holding the thread's history."""

    history: list[HistoryEntry] = field(default_factory=list)
    """The client's messages that this session covers."""

    client_tools: list[str] = field(default_factory=list)
    """Names of every client tool the session was opened with. The SDK needs
    to be told when one of them is gone."""

    active_agent: str | None = None
    """Name of the agent a handoff left in charge, or None for the main agent."""

    sent: SentPrompt | None = None
    """The latest prompt, until it is known whether the session kept it."""

    lost_calls: list[str] = field(default_factory=list)
    """Tool calls made for a prompt the session did not keep, for the retry."""

    last_run_id: str | None = None
    """The AG-UI run that sent the latest prompt, to tell a repeated request
    from a request to answer again."""

    def to_json(self) -> str:
        """For a ``ThreadStore`` that keeps text."""
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> ThreadRecord:
        """The record ``to_json`` was called on."""
        record = cls(**json.loads(text))
        history: Any = record.history
        record.history = [HistoryEntry(**entry) for entry in history]
        if record.sent is not None:
            sent: Any = record.sent
            messages = [HistoryEntry(**entry) for entry in sent["messages"]]
            record.sent = SentPrompt(messages, sent["before"])
        return record


class ThreadStore(Protocol):
    """Maps AG-UI thread ids to SDK sessions.

    Needs no locking of its own: ``CodexAgent`` holds the thread's lock (see
    ``CodexStore.lock_thread``) from before ``load`` until after ``save``.
    """

    async def load(self, thread_id: str) -> ThreadRecord | None:
        """The record saved for ``thread_id``, or None."""
        ...

    async def save(self, thread_id: str, record: ThreadRecord) -> None:
        """Save ``record``, replacing the previous one."""
        ...


class InMemoryThreadStore:
    """Thread records kept for the lifetime of this object."""

    def __init__(self) -> None:
        self._records: dict[str, ThreadRecord] = {}

    async def load(self, thread_id: str) -> ThreadRecord | None:
        return deepcopy(self._records.get(thread_id))

    async def save(self, thread_id: str, record: ThreadRecord) -> None:
        self._records[thread_id] = deepcopy(record)


class SQLiteThreadStore:
    """Thread records in a local SQLite file, shared by workers on one machine."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._path = os.fspath(path)

    async def load(self, thread_id: str) -> ThreadRecord | None:
        return await asyncio.to_thread(self._load, thread_id)

    async def save(self, thread_id: str, record: ThreadRecord) -> None:
        await asyncio.to_thread(self._save, thread_id, record.to_json())

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self._path)
        db.execute(
            "CREATE TABLE IF NOT EXISTS ag_ui_codex_threads "
            "(thread_id TEXT PRIMARY KEY, record TEXT NOT NULL)"
        )
        return db

    def _load(self, thread_id: str) -> ThreadRecord | None:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT record FROM ag_ui_codex_threads WHERE thread_id = ?", (thread_id,)
            ).fetchone()
        return ThreadRecord.from_json(row[0]) if row else None

    def _save(self, thread_id: str, record: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO ag_ui_codex_threads (thread_id, record) VALUES (?, ?) "
                "ON CONFLICT (thread_id) DO UPDATE SET record = excluded.record",
                (thread_id, record),
            )


@dataclass(frozen=True)
class CodexStore:
    """SDK session storage and the thread records that go with it.

    Both must live equally long: a thread record is useless without its
    session. Use ``memory()`` or ``sqlite()``, or pass your own pair.
    """

    sessions: SessionStorage
    threads: ThreadStore
    checkpoints: bool = False
    """Whether ``sessions`` was created with ``checkpoint_during_turn=True``.
    A call waiting for the user is then left on disk, not held in memory."""

    @classmethod
    def memory(cls) -> CodexStore:
        """Keep conversations in this process. They are lost on restart and never evicted."""
        return cls(InMemorySessionStorage(), InMemoryThreadStore())

    @classmethod
    def sqlite(
        cls, path: str | os.PathLike[str], *, checkpoint_during_turn: bool = False
    ) -> CodexStore:
        """Keep conversations in one SQLite file, readable after a restart.

        Args:
            path: The database file. It holds full conversations: keep it private.
            checkpoint_during_turn: Also save during a turn, so a tool call
                waiting for the user survives a restart and any worker on the
                machine can resume it. The SDK allows this only for an agent
                with ``tool_mode="direct"``, ``subagents=False`` and function
                tools, without an environment, handoffs or Guardian.
        """
        # Creates the file readable by its owner only, as the SDK does.
        os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
        return cls(
            SQLiteSessionStorage(path, checkpoint_during_turn=checkpoint_during_turn),
            SQLiteThreadStore(path),
            checkpoints=checkpoint_during_turn,
        )

    def lock_thread(self, thread_id: str) -> AbstractAsyncContextManager[Any]:
        """Exclusive use of an AG-UI thread, among all workers that share ``sessions``.

        Without it, two workers could answer the same message at once, each in
        a session of its own, and run its tools twice. The SDK's session locks
        reach exactly as far as its sessions do, and end with the process that
        holds them. An id without a session stores nothing.
        """
        digest = hashlib.sha256(thread_id.encode()).hexdigest()
        return self.sessions.lock(f"ag-ui-thread-{digest}")
