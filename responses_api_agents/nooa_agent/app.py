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

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any
from uuid import uuid4

import aiohttp
from fastapi import Body, FastAPI, HTTPException, Request, Response
from openai.types.responses.response_error import ResponseError
from pydantic import ConfigDict, Field

from nemo_gym.base_resources_server import (
    AggregateMetrics,
    AggregateMetricsRequest,
    BaseRunRequest,
    BaseVerifyResponse,
)
from nemo_gym.base_responses_api_agent import SimpleResponsesAPIAgent
from nemo_gym.openai_utils import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.rollout_collection import NG_FAILURE_CLASS_KEY, NG_TERMINAL_KEY
from nemo_gym.rollout_correlation import maybe_rollout_id_from_run_body
from nemo_gym.rollout_observability import AgentObservationBundle
from nemo_gym.server_utils import get_response_json, raise_for_status
from nemo_gym.token_id_capture.delivery import TERMINAL_RESPONSE_ID_KEY
from responses_api_agents.nooa_agent.config import NOOAAgentConfig
from responses_api_agents.nooa_agent.episode_registry import EpisodeRegistry
from responses_api_agents.nooa_agent.observability import ensure_verifier_final_message, finalize_observation_gaps
from responses_api_agents.nooa_agent.runner import (
    EmbeddedNOOARunner,
    NOOARunFailure,
    NOOARunRequest,
    NOOARunResult,
)
from responses_api_agents.nooa_agent.sandbox_runner import SandboxedNOOARunner
from responses_api_agents.nooa_agent.windows import ClosedWindow, WindowCutter, WindowRecorder


NOOA_TERMINATION_REASON_KEY = "nooa_termination_reason"
NOOA_TERMINATION_ERROR_KEY = "nooa_termination_error"
LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class _RunContext:
    model_url_path: str
    model_cookies: dict[str, str]
    resource_cookies: dict[str, str]
    task_id: str
    rollout_id: str
    result: NOOARunResult | None = None
    windows: WindowRecorder | None = None
    seed: dict[str, Any] = field(default_factory=dict)
    resume_state_path: str | None = None


@dataclass(slots=True)
class _Episode:
    """A window-RL episode: ``state`` is what the registry persists."""

    state: dict[str, Any]
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None
    recorder: WindowRecorder | None = None

    def notify(self) -> None:
        changed, self.changed = self.changed, asyncio.Event()
        changed.set()


_RUN_CONTEXT: ContextVar[_RunContext | None] = ContextVar("nooa_agent_run_context", default=None)


class _EpisodeTimeoutExceeded(TimeoutError):
    """Marks expiration of the configured NOOA episode budget."""

    def __init__(self, result: NOOARunResult | None = None) -> None:
        super().__init__("NOOA episode timed out")
        self.result = result


class NOOACookieConflictError(ValueError):
    """Raised when model and resources services return different values for one cookie."""


def _identity(body: NOOAAgentRunRequest, rollout_id: str | None = None) -> dict[str, str]:
    row = body.model_dump()
    task_id = next(
        (
            str(row[key])
            for key in ("task_id", "problem_id", "instance_id", "_ng_task_index")
            if row.get(key) is not None
        ),
        "unknown",
    )
    rollout_id = rollout_id or maybe_rollout_id_from_run_body(body)
    if rollout_id is None and row.get("_ng_task_index") is not None and row.get("_ng_rollout_index") is not None:
        rollout_id = f"{row['_ng_task_index']}-{row['_ng_rollout_index']}"
    return {"task_id": task_id, "rollout_id": rollout_id or uuid4().hex}


def _evidence(result: NOOARunResult, observations: AgentObservationBundle) -> dict[str, Any]:
    fields: dict[str, Any] = {"ng_agent_observations": observations.model_dump(mode="json")}
    if result.trajectory is not None:
        fields["ng_trajectory"] = result.trajectory.model_copy(update={"gaps": observations.gaps}).model_dump(
            mode="json"
        )
    return fields


def _placeholder_response() -> NeMoGymResponse:
    return NeMoGymResponse(
        id="nooa_agent_failure",
        created_at=0.0,
        model="nooa",
        object="response",
        output=[
            {
                "id": "nooa_failure_message",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "", "annotations": []}],
            }
        ],
        parallel_tool_calls=False,
        tool_choice="none",
        tools=[],
    )


def _end_marker_window(record: dict[str, Any], index: int) -> dict[str, Any]:
    """A masked final window with no policy calls; it only tells the caller the episode ended."""
    return record | {
        "response": _placeholder_response().model_dump(mode="json"),
        "reward": 0.0,
        TERMINAL_RESPONSE_ID_KEY: None,
        "ng_window": {
            "index": index,
            "first_call_id": None,
            "last_call_id": None,
            "call_ids": [],
            "first_turn": None,
            "last_turn": None,
            "value": None,
            "reward": None,
            "masked": True,
            "cheat": False,
            "final": True,
            "segment": 0,
        },
    }


def _is_transient_infrastructure_error(error: BaseException) -> bool:
    """Apply Stirrup's retry policy to downstream HTTP and connection failures."""

    if isinstance(error, aiohttp.ClientResponseError):
        return 500 <= error.status < 600
    if isinstance(error, aiohttp.ClientConnectionError):
        return True
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    return any(
        _is_transient_infrastructure_error(nested)
        for nested in (error.__cause__, error.__context__)
        if nested is not None
    )


class NOOAAgentRunRequest(BaseRunRequest):
    """Run request that preserves benchmark-specific fields for the NOOA agent."""

    model_config = ConfigDict(extra="allow")


class NOOAAgentVerifyResponse(BaseVerifyResponse):
    """Verification response containing NOOA agent observations and benchmark fields."""

    model_config = ConfigDict(extra="allow")

    ng_agent_observations: AgentObservationBundle | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )


def _merge_cookies(current: dict[str, str], response: Any) -> None:
    current.update({name: morsel.value for name, morsel in response.cookies.items()})


def _merge_downstream_cookies(model_cookies: dict[str, str], resource_cookies: dict[str, str]) -> dict[str, str]:
    conflicts = sorted(
        name
        for name in model_cookies.keys() & resource_cookies.keys()
        if model_cookies[name] != resource_cookies[name]
    )
    if conflicts:
        names = ", ".join(repr(name) for name in conflicts)
        raise NOOACookieConflictError(
            f"NOOA model and resources services returned conflicting values for cookie(s): {names}"
        )
    return model_cookies | resource_cookies


class NOOAAgent(SimpleResponsesAPIAgent):
    """Embedded NOOA adapter that keeps Gym authoritative for every external interaction."""

    ray_enabled = False

    config: NOOAAgentConfig
    runner: Any = None
    registry: Any = None
    episodes: dict[str, Any] = Field(default_factory=dict)
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def model_post_init(self, context: Any) -> None:
        self.registry = EpisodeRegistry(self.config.episode_registry_dir)
        # With carry-over, an unfinished episode is resumed or closed when the trainer polls it
        # (_episode), so nothing is read at startup: the registry holds every finished episode
        # too (100+ GB), and reading it took ~10 min before the server listened.
        if not self.config.carry_over_episodes:
            for state in self.registry.iter_all():
                if not state["done"]:
                    self._close_interrupted(state)
        if self.config.nooa.execution_mode == "sandboxed":
            self.runner = SandboxedNOOARunner(
                sandbox=self.config.nooa.sandbox,
                server_client=self.server_client,
                model_server_name=self.config.model_server.name,
                max_policy_calls=self.config.max_policy_calls,
                # Other episodes' windows and grades must stay out of every sandbox.
                hide_paths=[self.config.episode_registry_dir] if self.config.episode_registry_dir else [],
            )
        else:
            self.runner = EmbeddedNOOARunner(
                invocation=self.config.nooa,
                server_client=self.server_client,
                model_server_name=self.config.model_server.name,
                resources_server_name=self.config.resources_server.name,
                max_policy_calls=self.config.max_policy_calls,
            )
        super().model_post_init(context)

    @staticmethod
    def _set_response_lifecycle(response: NeMoGymResponse, reason: str | None, error: str | None) -> NeMoGymResponse:
        if reason is None:
            return response.model_copy(update={"status": "completed", "error": None})
        status = (
            "incomplete" if reason in {"timeout", "cancelled", "agent_run_timeout", "timeout_exceeded"} else "failed"
        )
        return response.model_copy(
            update={
                "status": status,
                "error": ResponseError(
                    # Responses error codes are a closed OpenAI enum. Keep the
                    # NOOA-specific reason in the message and rollout metadata.
                    code="server_error",
                    message=error or f"NOOA execution terminated with {reason}.",
                ),
            }
        )

    def _finalize_run_result(self, run_result: NOOARunResult) -> tuple[NeMoGymResponse, AgentObservationBundle]:
        verify_response, verify_gaps = ensure_verifier_final_message(
            run_result.episode.response, run_result.return_value
        )
        observations = finalize_observation_gaps(
            run_result.episode.observations,
            extra_gaps=verify_gaps,
            termination_reason=run_result.termination_reason,
            termination_error=run_result.termination_error,
        )
        return self._set_response_lifecycle(
            verify_response, run_result.termination_reason, run_result.termination_error
        ), observations

    async def responses(
        self,
        request: Request,
        response: Response,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        run_context = _RUN_CONTEXT.get()
        is_run_request = run_context is not None
        if run_context is None:
            run_body = NOOAAgentRunRequest(responses_create_params=body)
            cookies = dict(request.cookies)
            run_context = _RunContext(
                model_url_path=self.url_path_for_request("/v1/responses", request),
                model_cookies=dict(cookies),
                resource_cookies=dict(cookies),
                **_identity(run_body, request.path_params.get("rollout_id")),
            )

        # /run owns the episode timeout so it can distinguish budget expiry from
        # downstream timeouts. Direct /v1/responses requests enforce it here.
        timeout = None if is_run_request else self.config.run_timeout_secs
        async with asyncio.timeout(timeout):
            run_result = await self.runner.run(
                NOOARunRequest(
                    responses_create_params=body,
                    model_url_path=run_context.model_url_path,
                    model_cookies=run_context.model_cookies,
                    resource_cookies=run_context.resource_cookies,
                    task_id=run_context.task_id,
                    rollout_id=run_context.rollout_id,
                    windows=run_context.windows,
                    seed=run_context.seed,
                    resume_state_path=run_context.resume_state_path,
                )
            )
        if is_run_request:
            run_context.result = run_result
        else:
            for name, value in _merge_downstream_cookies(
                run_result.model_cookies, run_result.resource_cookies
            ).items():
                response.set_cookie(name, value)
        return run_result.episode.response

    async def run(
        self,
        request: Request,
        response: Response,
        body: NOOAAgentRunRequest,
    ) -> NOOAAgentVerifyResponse:
        if self.config.window_rl:
            return await self._poll_window(request, body)
        record = body.model_dump()
        try:
            result = await self._execute_rollout(request, body, record)
        except NOOACookieConflictError:
            raise
        # Preserve the terminal episode timeout: the generic classifier treats its
        # TimeoutError base class as transient.
        except _EpisodeTimeoutExceeded as error:
            result = self._failure_response(
                record,
                f"NOOA episode exceeded run_timeout_secs={self.config.run_timeout_secs}s",
                failure_class="timeout_exceeded",
                terminal=True,
                partial=error.result,
            )
        except Exception as error:  # noqa: BLE001 -- isolate one rollout from the batch
            failure_class = "transient" if _is_transient_infrastructure_error(error) else "legitimate"
            result = self._failure_response(
                record,
                f"{type(error).__name__}: {error}",
                failure_class=failure_class,
                partial=error.result if isinstance(error, NOOARunFailure) else None,
            )

        for name, value in (result.model_extra or {}).pop("_response_cookies", {}).items():
            response.set_cookie(name, value)
        return result

    async def _execute_rollout(
        self,
        request: Request,
        body: NOOAAgentRunRequest,
        record: dict[str, Any],
    ) -> NOOAAgentVerifyResponse:
        resource_cookies = dict(request.cookies)
        run_result = await self._seed_and_run(request, dict(request.cookies), resource_cookies, body, record)
        try:
            projected, observations = self._finalize_run_result(run_result)
            response_json = projected.model_dump(mode="json")
            if self.config.skip_verification:
                result: dict[str, Any] = record | {
                    "response": response_json,
                    "reward": float(self.config.skip_verification_reward),
                    "verification_skipped": True,
                }
            else:
                verify = await self.server_client.post(
                    server_name=self.config.resources_server.name,
                    url_path="/verify",
                    json=record | {"response": response_json},
                    cookies=resource_cookies,
                )
                await raise_for_status(verify)
                _merge_cookies(resource_cookies, verify)
                result = record | await get_response_json(verify)
            if run_result.termination_reason is not None:
                result[NOOA_TERMINATION_REASON_KEY] = run_result.termination_reason
                result[NOOA_TERMINATION_ERROR_KEY] = run_result.termination_error
            result.update(_evidence(run_result, observations))
            result["_response_cookies"] = _merge_downstream_cookies(
                run_result.model_cookies, run_result.resource_cookies
            )
            return NOOAAgentVerifyResponse.model_validate(result)
        except NOOACookieConflictError:
            raise
        except Exception as error:
            raise NOOARunFailure(error, run_result) from error

    async def _seed_and_run(
        self,
        request: Request,
        model_cookies: dict[str, str],
        resource_cookies: dict[str, str],
        body: NOOAAgentRunRequest,
        record: dict[str, Any],
        windows: WindowRecorder | None = None,
        on_seed: Callable[[dict[str, Any]], None] | None = None,
        resume_state_path: str | None = None,
    ) -> NOOARunResult:
        """Seed the resources session (updating ``resource_cookies``) and run the episode."""
        seed = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/seed_session",
            json=record,
            cookies=resource_cookies,
        )
        await raise_for_status(seed)
        _merge_cookies(resource_cookies, seed)
        seed_info = await get_response_json(seed)
        seed_info = seed_info if isinstance(seed_info, dict) else {}
        if on_seed is not None:
            on_seed(seed_info)

        run_context = _RunContext(
            model_url_path=self.url_path_for_run("/v1/responses", body),
            model_cookies=model_cookies,
            resource_cookies=resource_cookies,
            windows=windows,
            seed=seed_info,
            resume_state_path=resume_state_path,
            **_identity(body),
        )
        token = _RUN_CONTEXT.set(run_context)
        try:
            try:
                async with asyncio.timeout(self.config.run_timeout_secs) as episode_timeout:
                    if windows is not None:
                        windows.episode_timeout = episode_timeout
                    await self.responses(request, Response(), body.responses_create_params)
                    if run_context.result is None:
                        raise RuntimeError("NOOA responses execution completed without a run result")
                    return run_context.result
            except TimeoutError as error:
                if not episode_timeout.expired():
                    raise
                raise _EpisodeTimeoutExceeded(getattr(error.__cause__, "nooa_result", None)) from error
        finally:
            _RUN_CONTEXT.reset(token)

    # ---- window-level RL (config.window_rl) ----

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/suspend_all")(self.suspend_all)
        app.post("/resume_all")(self.resume_all)
        app.post("/end_all")(self.end_all)
        return app

    def _live_recorders(self) -> list[tuple[str, WindowRecorder]]:
        return [
            (episode_id, episode.recorder)
            for episode_id, episode in self.episodes.items()
            if episode.recorder is not None and not episode.state["done"]
        ]

    async def suspend_all(self) -> dict[str, list[str]]:
        """Before a trainer checkpoint: pause every running episode at its next policy call.

        Returns once each episode's in-flight policy call finished, so everything it
        generated is staged. Tools already running keep running; ``resume_all`` lets the
        episodes go on, with their open windows still open.
        """
        live = self._live_recorders()
        await asyncio.gather(*(recorder.suspend() for _, recorder in live))
        return {"suspended": [episode_id for episode_id, _ in live]}

    async def resume_all(self) -> dict[str, list[str]]:
        """After a trainer checkpoint: let every paused episode continue."""
        live = [(episode_id, recorder) for episode_id, recorder in self._live_recorders() if recorder.suspended]
        await asyncio.gather(*(recorder.resume() for _, recorder in live))
        return {"resumed": [episode_id for episode_id, _ in live]}

    async def end_all(self) -> dict[str, list[str]]:
        """Before the job's last trainer checkpoint: end every running episode with graded windows.

        Each episode is paused (its in-flight policy call finishes), then stopped like an
        expired run_timeout (reason ``link_end``): the file is graded, and the open window
        gets its real reward if the file changed in it. With no change it is the final tail:
        masked if the file changed earlier in the episode, else reward 0. Returns once the episodes' last windows are emitted.
        An episode still starting is left paused; the trainer saves it as before, and the
        next server ends it with a masked ``agent_restarted`` window.
        """
        live = self._live_recorders()
        # Keep the episodes: one whose last window is taken during the pause leaves self.episodes.
        episodes = {episode_id: self.episodes[episode_id] for episode_id, _ in live}
        await asyncio.gather(*(recorder.suspend() for _, recorder in live))
        # Carry-over: these stay paused; the trainer saves them as live episodes and the next
        # job's server continues them (see _episode).
        carried = [episode_id for episode_id, _ in live if self._resumable(episodes[episode_id].state)]
        ended = [episode_id for episode_id, recorder in live if episode_id not in carried and recorder.end()]
        tasks = [task for episode_id in ended if (task := episodes[episode_id].task) is not None]
        if tasks:
            await asyncio.wait(tasks)  # not gather: a dropped request must not cancel the episodes
        return {"ended": ended, "carried": carried} if self.config.carry_over_episodes else {"ended": ended}

    def _resumable(self, state: dict[str, Any]) -> bool:
        """Carry-over is on, the episode was seeded (its workspace exists) and has turns left to carry."""
        return (
            self.config.carry_over_episodes
            and not state.get("done")
            and "seed" in state
            and "resource_cookies" in state
            and state.get("carry_overs", 0) < self.config.max_carry_overs
        )

    async def _poll_window(self, request: Request, body: NOOAAgentRunRequest) -> NOOAAgentVerifyResponse:
        """Long-poll: return window ``after + 1`` of the episode, starting the episode if new.

        Asking again with the same ``after`` returns the same window, so a lost response is
        recovered by re-polling.
        """
        extra = body.model_extra or {}
        episode_id = extra.get("episode_id")
        if not episode_id:
            raise HTTPException(status_code=400, detail="window_rl /run needs an episode_id")
        after = int(extra.get("after", 0))
        episode = self._episode(str(episode_id), request, body)
        windows = episode.state["windows"]
        while len(windows) <= after and not episode.state["done"]:
            await episode.changed.wait()
        if after >= len(windows):
            raise HTTPException(
                status_code=404,
                detail=f"episode {episode_id} ended with {len(windows)} windows; none after {after}",
            )
        if windows[after]["ng_window"]["final"] and self.config.episode_registry_dir:
            # Finished episodes are re-read from the registry if this response is lost.
            self.episodes.pop(episode_id, None)
        return NOOAAgentVerifyResponse.model_validate(windows[after])

    def _episode(self, episode_id: str, request: Request, body: NOOAAgentRunRequest) -> _Episode:
        if (episode := self.episodes.get(episode_id)) is not None:
            return episode
        if (state := self.registry.load(episode_id)) is not None:
            episode = _Episode(state)
            if not state["done"]:
                if self._resumable(state):
                    # Carried over from the previous trainer job: continue it.
                    state["carry_overs"] = state.get("carry_overs", 0) + 1
                    self.registry.save(state)
                    episode.task = asyncio.create_task(self._run_window_episode(episode, request, body, resume=True))
                else:
                    self._close_interrupted(state)
        elif int((body.model_extra or {}).get("after", 0)) > 0:
            # The caller already took windows of this episode, but this server no
            # longer has it (restarted without a registry): it cannot continue.
            raise HTTPException(status_code=404, detail=f"episode {episode_id} is unknown to this server")
        else:
            record = body.model_dump(mode="json")
            record.pop("after", None)
            episode = _Episode({"episode_id": episode_id, "record": record, "windows": [], "done": False})
            self.registry.save(episode.state)
            episode.task = asyncio.create_task(self._run_window_episode(episode, request, body))
        self.episodes[episode_id] = episode
        return episode

    def _close_interrupted(self, state: dict[str, Any]) -> None:
        """An episode the previous server process did not finish: end it with a masked window.

        Not resumed: the embedded NOOA run (CodeAct session, its message history and
        Python namespace) lives only in that process's running coroutine, and NOOA's
        agent snapshots do not capture an in-flight strategy call.
        """
        state["windows"].append(
            _end_marker_window(state["record"], len(state["windows"]) + 1)
            | {NOOA_TERMINATION_REASON_KEY: "agent_restarted", NOOA_TERMINATION_ERROR_KEY: None}
        )
        state["done"] = True
        self.registry.save(state)

    async def _run_window_episode(
        self, episode: _Episode, request: Request, body: NOOAAgentRunRequest, resume: bool = False
    ) -> None:
        """Run the episode; if this task itself crashes, end it with a masked window so polls never hang."""
        try:
            await self._window_episode_body(episode, request, body, resume)
        except Exception as error:  # noqa: BLE001 -- any bug here would otherwise hang every poller
            LOGGER.exception("window episode %s crashed", episode.state["episode_id"])
            state = episode.state
            if not (state["windows"] and state["windows"][-1]["ng_window"]["final"]):
                state["windows"].append(
                    _end_marker_window(state["record"], len(state["windows"]) + 1)
                    | {
                        NOOA_TERMINATION_REASON_KEY: "episode_crashed",
                        NOOA_TERMINATION_ERROR_KEY: f"{type(error).__name__}: {error}",
                    }
                )
            state["done"] = True
            try:
                self.registry.save(state)
            except Exception:  # noqa: BLE001 -- pollers are still answered from memory
                LOGGER.exception("could not persist crashed episode %s", state["episode_id"])
            episode.notify()

    async def _window_episode_body(
        self, episode: _Episode, request: Request, body: NOOAAgentRunRequest, resume: bool = False
    ) -> None:
        state = episode.state
        record = state["record"]
        # A carried-over episode re-seeds with its saved resources session: same workspace.
        resource_cookies = dict(state["resource_cookies"]) if resume else dict(request.cookies)

        def emit(window: ClosedWindow, extra: dict[str, Any] | None = None) -> None:
            state["windows"].append(self._window_result(record, recorder, window) | (extra or {}))
            state["cutter"] = vars(recorder.cutter).copy()
            state["call_ids"] = recorder.call_ids
            self.registry.save(state)
            episode.notify()

        def save_seed(seed: dict[str, Any]) -> None:
            # The episode's workspace (NOOA snapshot, submission history) for a later restart.
            state["seed"] = seed
            state["resource_cookies"] = dict(resource_cookies)  # the session, for a carry-over
            self.registry.save(state)

        def save_turn() -> None:
            # After every policy call, so a restart sees the cutter as it was.
            state["cutter"] = vars(recorder.cutter).copy()
            state["call_ids"] = recorder.call_ids
            self.registry.save(state)

        recorder = WindowRecorder(
            server_client=self.server_client,
            resources_server_name=self.config.resources_server.name,
            cookies=resource_cookies,
            on_window=emit,
            on_turn=save_turn,
            cutter=WindowCutter(
                level_weight=self.config.window_level_weight,
                level_min_turns=self.config.window_level_min_turns,
                level_max_windows=self.config.window_level_max_windows,
            ),
        )
        if resume:
            # The worker restarts from its NOOA snapshot and the relay from its saved chain;
            # the recorder continues the saved cutter, call ids and window count.
            for key, value in (state.get("cutter") or {}).items():
                setattr(recorder.cutter, key, value)
            recorder.restore(
                [_placeholder_response().model_copy(update={"id": call_id}) for call_id in state.get("call_ids") or []],
                closed_windows=len(state["windows"]),
            )
        episode.recorder = recorder
        run_result: NOOARunResult | None = None
        error: str | None = None
        transient = False
        try:
            run_result = await self._seed_and_run(
                request,
                dict(request.cookies),
                resource_cookies,
                body,
                record,
                recorder,
                save_seed,
                # In the registry dir, which every sandbox hides.
                resume_state_path=self.registry.resume_state_path(state["episode_id"]),
            )
            reason, error = run_result.termination_reason, run_result.termination_error
        except _EpisodeTimeoutExceeded as timeout:
            # keep_reward: the episode budget ran out, or the trainer's job ends (end_all);
            # the file is graded below like any end.
            run_result = timeout.result
            if recorder.ended:
                reason, error = "link_end", "the trainer job ended the episode at its last checkpoint"
            else:
                reason = "run_timeout"
                error = f"NOOA episode exceeded run_timeout_secs={self.config.run_timeout_secs}s"
        except Exception as failure:  # noqa: BLE001 -- the episode ends; its file is still graded
            run_result = failure.result if isinstance(failure, NOOARunFailure) else None
            transient = _is_transient_infrastructure_error(failure)
            reason = "infra_error" if transient else "agent_error"
            error = f"{type(failure).__name__}: {failure}"

        closed = await recorder.close()
        # None: NOOA returned its result normally.
        final: dict[str, Any] = {NOOA_TERMINATION_REASON_KEY: reason or "completed", NOOA_TERMINATION_ERROR_KEY: error}
        if run_result is not None:
            observations = finalize_observation_gaps(
                run_result.episode.observations, termination_reason=reason, termination_error=error
            )
            final.update(_evidence(run_result, observations))
        state["done"] = True
        if not closed:
            state["windows"].append(_end_marker_window(record, len(recorder.windows) + 1) | final)
            self.registry.save(state)
            episode.notify()
            return
        closed[-1].final = True
        for window in closed:
            if transient:
                # Not the policy's fault: the cut-short tail gets no reward.
                window.window = replace(window.window, reward=None)
            emit(window, final if window.final else None)

    @staticmethod
    def _window_result(record: dict[str, Any], recorder: WindowRecorder, window: ClosedWindow) -> dict[str, Any]:
        response = recorder.responses[window.window.last_turn]
        return record | {
            "response": response.model_dump(mode="json"),
            "reward": 0.0 if window.masked else window.window.reward,
            TERMINAL_RESPONSE_ID_KEY: window.last_call_id,
            "ng_window": window.to_json(),
        }

    def _failure_response(
        self,
        record: dict[str, Any],
        error: str,
        *,
        failure_class: str,
        terminal: bool = False,
        partial: NOOARunResult | None = None,
    ) -> NOOAAgentVerifyResponse:
        response = _placeholder_response()
        routing: dict[str, Any] = {
            NG_FAILURE_CLASS_KEY: failure_class,
            "error": error,
        }
        if terminal:
            routing[NG_TERMINAL_KEY] = True
        if partial is not None:
            response = self._set_response_lifecycle(partial.episode.response, failure_class, error)
            observations = finalize_observation_gaps(
                partial.episode.observations, termination_reason=failure_class, termination_error=error
            )
            routing.update(_evidence(partial, observations))
            routing["_response_cookies"] = _merge_downstream_cookies(partial.model_cookies, partial.resource_cookies)
        else:
            response = self._set_response_lifecycle(response, failure_class, error)
        return NOOAAgentVerifyResponse.model_validate(
            record | {"response": response.model_dump(mode="json"), "reward": 0.0} | routing
        )

    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        if self.config.skip_verification:
            return await super().aggregate_metrics(body)
        async with asyncio.timeout(self.config.run_timeout_secs):
            response = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path="/aggregate_metrics",
                json=body,
            )
            await raise_for_status(response)
            return AggregateMetrics.model_validate(await get_response_json(response))


if __name__ == "__main__":
    NOOAAgent.run_webserver()
