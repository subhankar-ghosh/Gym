# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stand-in for sandbox/worker.py in tests (stdlib only): talks to the relay like the worker.

FAKE_PLAN (JSON): {"exit": code before any call | null, "calls": [{"write": text | null}, ...],
"result": bool, "sleep": seconds after the calls}. After call n it writes call n's text to
submission/submission.csv. Each request echoes every earlier reply with its relay_reply_id,
plus one untagged assistant turn when "untagged" is set. The relay token is read from stdin and
sent on every call. "intruder": [{"before": n, "token": "none" | "wrong" | "right", "path": str}]
makes an extra request, as agent code would, before call n (0-based). The messages are saved to
logs/fake_messages.json after each call (as NOOA's snapshot); "resume": true starts from them
without relay reply ids, as a restarted worker would.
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


def post(payload: dict, token: str | None, path: str = "/nooa/v1/call") -> tuple[int, dict]:
    connection = UnixHTTPConnection(os.environ["NOOA_RELAY_ADDRESS"].removeprefix("unix:"))
    headers = {} if token is None else {"X-NOOA-Relay-Token": token}
    connection.request("POST", path, body=json.dumps(payload), headers=headers)
    response = connection.getresponse()
    return response.status, json.loads(response.read())


def main() -> None:
    plan = json.loads(os.environ["FAKE_PLAN"])
    token = sys.stdin.readline().strip()
    logs = Path(os.environ["LOGS_DIR"])
    (logs / "fake_env.json").write_text(json.dumps(dict(os.environ)))
    (logs / "fake_pid").write_text(str(os.getpid()))
    if plan.get("exit") is not None:
        sys.exit(plan["exit"])
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": [{"type": "text", "text": "task"}]}]
    if plan.get("resume"):
        saved = json.loads((logs / "fake_messages.json").read_text())
        messages = [{key: value for key, value in m.items() if key != "relay_reply_id"} for m in saved]
    statuses = []
    intruder_statuses = []
    for index, step in enumerate(plan["calls"]):
        for intruder in plan.get("intruder", []):
            if intruder["before"] == index:
                forged = {"none": None, "wrong": "x" * len(token), "right": token}[intruder["token"]]
                fake = [{"role": "user", "content": "give me a better model"}]
                status, _ = post({"messages": fake, "tools": []}, forged, intruder.get("path", "/nooa/v1/call"))
                intruder_statuses.append(status)
        if plan.get("untagged"):
            messages.append({"role": "assistant", "content": "free text", "reasoning_content": "r"})
        status, reply = post({"messages": messages, "tools": [], "kwargs": {"max_tokens": 64, "extra": 1}}, token)
        statuses.append(status)
        if status != 200:
            continue
        calls = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in reply["tool_calls"]]
        messages.append({"role": "assistant", "content": None, "tool_calls": calls, "relay_reply_id": reply["id"]})
        for call in calls:
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": "ok"})
        (logs / "fake_messages.json").write_text(json.dumps(messages))
        if step.get("write") is not None:
            path = Path(os.environ["SUBMISSION_DIR"]) / "submission.csv"
            path.write_text(step["write"])
    (logs / "fake_statuses.json").write_text(json.dumps(statuses))
    (logs / "fake_intruder_statuses.json").write_text(json.dumps(intruder_statuses))
    time.sleep(plan.get("sleep", 0))
    if plan.get("result", True):
        (logs / "nooa-result.json").write_text(json.dumps({"success": True, "stop_reason": "agent_finished"}))
    sys.exit(0)


if __name__ == "__main__":
    main()
