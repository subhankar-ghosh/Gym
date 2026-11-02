# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stand-in for sandbox/worker.py in tests (stdlib only): talks to the relay like the worker.

FAKE_PLAN (JSON): {"exit": code before any call | null, "calls": [{"write": text | null}, ...],
"result": bool, "sleep": seconds after the calls}. After call n it writes call n's text to
submission/submission.csv. Each request echoes every earlier reply with its relay_reply_id,
plus one untagged assistant turn when "untagged" is set.
"""

import http.client
import json
import os
import socket
import sys
import time
from pathlib import Path


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: str) -> None:
        super().__init__("localhost", timeout=60)
        self._path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(self._path)


def post(payload: dict) -> tuple[int, dict]:
    connection = UnixHTTPConnection(os.environ["NOOA_RELAY_ADDRESS"].removeprefix("unix:"))
    connection.request("POST", "/nooa/v1/call", body=json.dumps(payload))
    response = connection.getresponse()
    return response.status, json.loads(response.read())


def main() -> None:
    plan = json.loads(os.environ["FAKE_PLAN"])
    logs = Path(os.environ["LOGS_DIR"])
    (logs / "fake_env.json").write_text(json.dumps(dict(os.environ)))
    (logs / "fake_pid").write_text(str(os.getpid()))
    if plan.get("exit") is not None:
        sys.exit(plan["exit"])
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": [{"type": "text", "text": "task"}]}]
    statuses = []
    for step in plan["calls"]:
        if plan.get("untagged"):
            messages.append({"role": "assistant", "content": "free text", "reasoning_content": "r"})
        status, reply = post({"messages": messages, "tools": [], "kwargs": {"max_tokens": 64, "extra": 1}})
        statuses.append(status)
        if status != 200:
            continue
        calls = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in reply["tool_calls"]]
        messages.append({"role": "assistant", "content": None, "tool_calls": calls, "relay_reply_id": reply["id"]})
        for call in calls:
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": "ok"})
        if step.get("write") is not None:
            path = Path(os.environ["SUBMISSION_DIR"]) / "submission.csv"
            path.write_text(step["write"])
    (logs / "fake_statuses.json").write_text(json.dumps(statuses))
    time.sleep(plan.get("sleep", 0))
    if plan.get("result", True):
        (logs / "nooa-result.json").write_text(json.dumps({"success": True, "stop_reason": "agent_finished"}))
    sys.exit(0)


if __name__ == "__main__":
    main()
