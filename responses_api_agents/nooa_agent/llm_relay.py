# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Per-episode HTTP relay (Unix socket) between a sandboxed NOOA worker and Gym's model.

The worker (``sandbox/worker.py``) posts each NOOA model call here. The relay makes it with
``GymResponsesLLM`` in this process, so the policy budget, windows and token capture work as
in embedded mode. Echoed assistant turns carry ``relay_reply_id``; they are replaced by the
stored Gym response, so the model sees its exact earlier output.

Each call has a client-side timeout and bounded retries (a reply the client never reads must
not hang the episode). Errors that end the episode (policy budget, context full, invalid
output, timeouts and transient failures after the retries) are kept in ``terminal_error``;
the runner then stops the worker.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import aiohttp
from aiohttp import web
from pydantic import BaseModel, ConfigDict

from nemo_gym.openai_utils import NeMoGymResponse
from nemo_gym.rollout_observability import ObservationGap
from responses_api_agents.nooa_agent.gym_llm import (
    GymResponsesLLM,
    InvalidPolicyOutputError,
    PolicyCallBudgetExceeded,
    RolloutLLMState,
    is_context_full_error,
)
from responses_api_agents.nooa_agent.windows import WindowRecorder


LOGGER = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 512 << 20  # the whole history is posted on every call


class ModelCallTimeout(RuntimeError):
    """A model call got no reply within the timeout, every attempt. Ends the episode (graded)."""


def termination_reason(error: BaseException) -> str | None:
    """The keep_reward reason for an error that ends the episode; None if it is infrastructure."""
    if isinstance(error, PolicyCallBudgetExceeded):
        return "policy_budget_exceeded"
    if isinstance(error, InvalidPolicyOutputError):
        return "invalid_policy_output"
    if isinstance(error, ModelCallTimeout):
        return "model_call_timeout"
    if is_context_full_error(error):
        return "context_full"
    return None


def is_transient(error: BaseException) -> bool:
    if isinstance(error, aiohttp.ClientResponseError):
        return 500 <= error.status < 600
    return isinstance(error, (aiohttp.ClientConnectionError, ConnectionError, TimeoutError))


@dataclass(frozen=True)
class RelayTool:
    """A NOOA tool as the worker described it (GymResponsesLLM needs only these fields)."""

    name: str
    description: str
    parameters: dict[str, Any]

    def get_parameter_schema(self, *, strict: bool = False) -> dict[str, Any]:
        return self.parameters


def _output_model(spec: dict[str, Any]) -> type[BaseModel]:
    """A stand-in for the worker's output model: same name and JSON schema, any fields."""
    schema = spec["schema"]

    class RelayOutput(BaseModel):
        model_config = ConfigDict(extra="allow")

        @classmethod
        def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return schema

    RelayOutput.__name__ = RelayOutput.__qualname__ = str(spec["name"])
    return RelayOutput


def _text(content: Any) -> Any:
    """Chat content parts -> one string, joined as vLLM joins text parts."""
    if isinstance(content, list):
        return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return content


def _reasoning_text(response: NeMoGymResponse) -> str | None:
    parts: list[str] = []
    for item in response.output:
        if item.type != "reasoning":
            continue
        for field in ("summary", "content"):
            for part in getattr(item, field, None) or []:
                text = getattr(part, "text", None)
                if text:
                    parts.append(text)
    return "\n".join(parts) or None


class LLMRelay:
    def __init__(
        self,
        *,
        llm: GymResponsesLLM,
        state: RolloutLLMState,
        socket_path: str,
        call_timeout_secs: float,
        call_retries: int,
        windows: WindowRecorder | None = None,
    ) -> None:
        self._llm = llm
        self._state = state
        self.socket_path = socket_path
        self._call_timeout = call_timeout_secs
        self._retries = call_retries
        self._windows = windows
        self._replies: dict[str, Any] = {}  # relay reply id -> GymResponsesLLM's LLMResponse
        self._runner: web.AppRunner | None = None
        self.terminal = asyncio.Event()
        self.terminal_error: BaseException | None = None
        self.unmatched_assistant_turns = 0

    async def start(self) -> None:
        app = web.Application(client_max_size=MAX_REQUEST_BYTES)
        app.router.add_get("/v1/models", self._models)
        app.router.add_post("/nooa/v1/call", self._handle_call)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        if os.path.exists(self.socket_path):
            os.unlink(self.socket_path)
        site = web.UnixSite(self._runner, self.socket_path)
        await site.start()
        os.chmod(self.socket_path, 0o600)

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        try:
            os.unlink(self.socket_path)
        except FileNotFoundError:
            pass

    async def _models(self, _request: web.Request) -> web.Response:
        # The sandbox leak preflight checks that the model is reachable through the bridge.
        return web.json_response({"object": "list", "data": [{"id": "gym-policy", "object": "model"}]})

    def _end(self, error: BaseException) -> None:
        if self.terminal_error is None:
            self.terminal_error = error
            self.terminal.set()

    def _message(self, message: dict[str, Any]) -> Any:
        reply_id = message.get("relay_reply_id")
        if message.get("role") == "assistant":
            if reply_id in self._replies:
                return self._replies[reply_id]
            self.unmatched_assistant_turns += 1
            self._state.gaps.append(
                ObservationGap(
                    code="relay_assistant_turn_unmatched",
                    detail="An echoed assistant turn had no stored Gym reply; its chat-format fields were sent.",
                )
            )
        kept = {key: message[key] for key in ("role", "content", "tool_calls", "tool_call_id") if key in message}
        if "content" in kept:
            kept["content"] = _text(kept["content"])
        return kept

    async def call(self, body: dict[str, Any]) -> dict[str, Any]:
        """One NOOA model call with timeout and retries; returns the reply for the worker."""
        messages = [self._message(message) for message in body["messages"]]
        tools = [RelayTool(**tool) for tool in body.get("tools") or []]
        output_model = _output_model(body["output_schema"]) if body.get("output_schema") else None
        kwargs = dict(body.get("kwargs") or {})
        last: BaseException | None = None
        for attempt in range(self._retries + 1):
            if self._windows is not None:
                await self._windows.wait_resumed()  # a trainer pause is not a timeout
            try:
                async with asyncio.timeout(self._call_timeout) as deadline:
                    response = await self._llm.acall(messages, tools, output_model, **kwargs)
                break
            except TimeoutError as error:
                if not deadline.expired():
                    last = error  # a timeout below us (HTTP client): transient
                else:
                    last = ModelCallTimeout(
                        f"no model reply within {self._call_timeout}s ({attempt + 1} attempts)"
                    )
                LOGGER.warning("model call attempt %d timed out: %s", attempt + 1, last)
            except Exception as error:  # noqa: BLE001 -- classified below
                if termination_reason(error) is not None or not is_transient(error):
                    raise
                last = error
                LOGGER.warning("model call attempt %d failed: %s: %s", attempt + 1, type(error).__name__, error)
        else:
            assert last is not None
            raise last

        reply_id = uuid4().hex
        self._replies[reply_id] = response
        raw = response.raw_response
        content = response.content
        if isinstance(content, BaseModel):
            content = content.model_dump_json()
        usage = raw.usage if isinstance(raw, NeMoGymResponse) else None
        return {
            "id": reply_id,
            "content": content or "",
            "reasoning": _reasoning_text(raw) if isinstance(raw, NeMoGymResponse) else None,
            "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in response.tool_calls],
            "finish_reason": response.finish_reason if response.finish_reason in {"stop", "length"} else "stop",
            "usage": (
                {
                    "prompt_tokens": usage.input_tokens,
                    "completion_tokens": usage.output_tokens,
                    "total_tokens": usage.total_tokens,
                }
                if usage is not None
                else None
            ),
        }

    async def _handle_call(self, request: web.Request) -> web.Response:
        if self.terminal_error is not None:
            return web.json_response({"detail": "episode ended"}, status=409)
        try:
            body = json.loads(await request.read())
            reply = await self.call(body)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 -- reported to the worker or ends the episode
            detail = f"{type(error).__name__}: {error}"[:2000]
            if termination_reason(error) is not None or is_transient(error):
                self._end(error)
                return web.json_response({"detail": detail}, status=409)
            # Other model errors go back to NOOA, which counts them as recoverable errors.
            LOGGER.warning("model call failed: %s", detail)
            return web.json_response({"detail": detail}, status=502)
        return web.json_response(reply)
