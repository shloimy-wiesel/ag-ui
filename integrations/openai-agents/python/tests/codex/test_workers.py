"""Two server processes that share one SQLite store."""

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from . import conftest  # noqa: F401 — skips this module without the v1 SDK

HERE = Path(__file__).parent


class Worker:
    def __init__(self, folder, name, *, checkpoints, approval, patience):
        settings = [str(int(checkpoints)), str(int(approval)), str(patience)]
        self.process = subprocess.Popen(
            [sys.executable, str(HERE / "worker.py"), str(folder), name, *settings],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=os.environ.copy(),
        )

    def ready(self):
        assert self.process.stdout.readline() == "ready\n"

    def send(self, run_id, **fields):
        message = {"id": "u1", "role": "user", "content": "pay"}
        request = {"threadId": "t", "runId": run_id, "messages": [message], **fields}
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()

    def reply(self):
        return json.loads(self.process.stdout.readline())

    def kill(self):
        self.process.kill()
        self.process.wait()


@contextmanager
def workers(folder, *, checkpoints, approval=False, patience=20.0):
    pair = [
        Worker(folder, name, checkpoints=checkpoints, approval=approval, patience=patience)
        for name in "AB"
    ]
    try:
        for worker in pair:
            worker.ready()
        yield pair
    finally:
        for worker in pair:
            worker.kill()


def paid(folder):
    log = folder / "paid"
    return log.read_text(encoding="utf-8").split() if log.exists() else []


@pytest.mark.parametrize("checkpoints", [False, True])
def test_one_message_sent_to_both_is_answered_once(tmp_path, checkpoints):
    with workers(tmp_path, checkpoints=checkpoints) as pair:
        for worker in pair:
            worker.send("r1")
        replies = [worker.reply() for worker in pair]
    assert sorted(reply["type"] for reply in replies) == ["RUN_ERROR", "RUN_FINISHED"]
    assert [r["code"] for r in replies if r["type"] == "RUN_ERROR"] == ["no_new_message"]
    assert len(paid(tmp_path)) == 1


def test_a_pause_in_memory_keeps_the_other_worker_out(tmp_path):
    with workers(tmp_path, checkpoints=False, approval=True, patience=0.5) as (first, second):
        first.send("r1")
        [interrupt] = first.reply()["outcome"]["interrupts"]
        approve = {
            "interruptId": interrupt["id"],
            "status": "resolved",
            "payload": {"approved": True},
        }
        second.send("r2", resume=[approve])
        assert second.reply()["code"] == "thread_busy"
        assert paid(tmp_path) == []
        # The lock ends with the process that holds it.
        first.kill()
        second.send("r3")
        assert second.reply()["outcome"]["type"] == "interrupt"


def test_only_one_of_two_approvals_on_disk_runs_the_call(tmp_path):
    with workers(tmp_path, checkpoints=True, approval=True) as (first, second):
        first.send("r1")
        [interrupt] = first.reply()["outcome"]["interrupts"]
        approve = {
            "interruptId": interrupt["id"],
            "status": "resolved",
            "payload": {"approved": True},
        }
        for run_id, worker in (("r2", first), ("r3", second)):
            worker.send(run_id, resume=[approve])
        assert "RUN_FINISHED" in [first.reply()["type"], second.reply()["type"]]
    assert len(paid(tmp_path)) == 1
