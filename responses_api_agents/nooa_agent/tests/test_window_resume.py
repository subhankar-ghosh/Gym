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
"""Window RL across a trainer checkpoint: suspend/resume, per-turn registry saves."""

import asyncio
from pathlib import Path

import pytest
from fastapi import HTTPException

from responses_api_agents.nooa_agent.app import _Episode
from responses_api_agents.nooa_agent.tests.test_window_rl import poll, window_agent
from responses_api_agents.nooa_agent.tests.test_windows import FakeResources, llm_with_windows, rounded


async def solve(llm) -> None:
    await llm.acall([{"role": "user", "content": "solve"}])


@pytest.mark.asyncio
async def test_resume_masks_the_open_window_and_regrades_the_file() -> None:
    resources = FakeResources({"a": 0.30, "b": 0.50, "c": 0.90})
    llm, recorder, emitted = llm_with_windows(resources, {1: "a", 3: "c"})
    await solve(llm)
    await solve(llm)  # closes window 1 (call 1 wrote "a"); window 2 is open
    model_calls = lambda: sum(
        call.kwargs["server_name"] == "policy" for call in llm._server_client.post.call_args_list
    )  # noqa: E731

    await recorder.suspend()
    held = asyncio.create_task(solve(llm))
    await asyncio.sleep(0.05)
    assert model_calls() == 2  # the next policy call waits for the resume
    resources.pending = "b"  # a tool still running during the pause rewrites the file
    await recorder.resume()
    await held
    closed = await recorder.close()

    windows = emitted + closed
    assert [(w.index, w.window.first_turn, w.window.last_turn) for w in windows] == [(1, 0, 0), (2, 1, 1), (3, 2, 2)]
    # The window spanning the pause is masked; it ends at the re-graded file's value,
    # so the next window's reward is 0.90 - 0.50.
    assert rounded([w.window for w in windows]) == [0.5, None, 0.4]
    assert windows[1].window.value == 0.50
    assert windows[1].last_call_id == "response-2"


@pytest.mark.asyncio
async def test_resume_regrades_an_unchanged_file_and_extends_the_episode_timeout() -> None:
    resources = FakeResources({"a": 0.30})
    llm, recorder, emitted = llm_with_windows(resources, {1: "a"})
    await solve(llm)
    await solve(llm)
    async with asyncio.timeout(60) as episode_timeout:
        recorder.episode_timeout = episode_timeout
        deadline = episode_timeout.when()
        await recorder.suspend()
        await asyncio.sleep(0.05)
        grades = resources.paths.count("/grade_submission")
        await recorder.resume()
        assert resources.paths.count("/grade_submission") == grades + 1
        assert episode_timeout.when() >= deadline + 0.05
    # Suspending without calls in flight, or resuming twice, is harmless.
    await recorder.resume()
    assert not recorder.suspended


@pytest.mark.asyncio
async def test_suspend_all_and_resume_all_reach_only_running_episodes() -> None:
    agent = window_agent("BudgetAgent", FakeResources({"a": 0.5}), {})
    actions: list[tuple[str, str]] = []

    class Recorder:
        def __init__(self, name: str) -> None:
            self.name, self.suspended = name, False

        async def suspend(self) -> None:
            actions.append(("suspend", self.name))
            self.suspended = True

        async def resume(self) -> None:
            actions.append(("resume", self.name))
            self.suspended = False

    agent.episodes["run"] = _Episode({"done": False}, recorder=Recorder("run"))
    agent.episodes["done"] = _Episode({"done": True}, recorder=Recorder("done"))
    agent.episodes["starting"] = _Episode({"done": False})

    assert await agent.suspend_all() == {"suspended": ["run"]}
    assert await agent.resume_all() == {"resumed": ["run"]}
    assert actions == [("suspend", "run"), ("resume", "run")]
    routes = {route.path for route in agent.setup_webserver().routes}
    assert {"/suspend_all", "/resume_all"} <= routes


@pytest.mark.asyncio
async def test_registry_saves_the_cutter_after_every_turn(tmp_path: Path) -> None:
    agent = window_agent(
        "BudgetAgent", FakeResources({"a": 0.5}), {1: "a"}, episode_registry_dir=str(tmp_path / "episodes")
    )
    save = agent.registry.save
    saved_call_ids: list[list[str]] = []

    def recording_save(state: dict) -> None:
        saved_call_ids.append(list(state.get("call_ids", [])))
        save(state)

    agent.registry.save = recording_save
    await asyncio.wait_for(poll(agent, "turns"), 5)
    await asyncio.wait_for(agent.episodes["turns"].task, 5)
    # One save per policy call, before any window of the episode is final.
    for calls in (1, 2, 3):
        assert [f"response-{n}" for n in range(1, calls + 1)] in saved_call_ids
    assert "cutter" in agent.registry.load("turns")


@pytest.mark.asyncio
async def test_unknown_episode_past_window_zero_is_not_restarted() -> None:
    agent = window_agent("BudgetAgent", FakeResources({"a": 0.5}), {})
    with pytest.raises(HTTPException) as error:
        await poll(agent, "lost-episode", after=2)
    assert error.value.status_code == 404
    assert "lost-episode" not in agent.episodes
