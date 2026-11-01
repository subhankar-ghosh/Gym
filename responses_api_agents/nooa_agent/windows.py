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
"""Window rewards for window-level RL.

A window is the policy calls between two changes of the submission file. Its reward is
the change in file value, so an episode's rewards add up to value(final file) - NO_CREDIT.

``Grade``, ``Window``, ``file_value`` and ``WindowCutter`` are a verbatim port of the
reference ``window_reward.py``; keep them in sync. A turn here is one policy call.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

from nemo_gym.openai_utils import NeMoGymResponse
from nemo_gym.server_utils import ServerClient, get_response_json, raise_for_status


LOGGER = logging.getLogger(__name__)

NO_CREDIT = -0.2
MIN_Q = 0.05
MAX_Q = 1.25
CHEAT_PENALTY = -1.5  # below every normal window reward (MAX_Q -> NO_CREDIT is -1.45)
# File hash used when the resources server cannot report one; the window is masked.
HASH_UNAVAILABLE = "<unavailable>"


@dataclass(frozen=True)
class Grade:
    status: str  # "credit", "no_credit" or "infra_error"
    q: float | None = None
    reason: str = ""


@dataclass(frozen=True)
class Window:
    first_turn: int
    last_turn: int
    value: float | None  # value of the file at window end; None if unknown
    reward: float | None  # None means masked (infrastructure failure)
    cheat_attempt: bool = False


def file_value(grade: Grade) -> float | None:
    """Value of one submission file; None if grading failed for infra reasons."""
    if grade.status == "infra_error":
        return None
    if grade.status != "credit" or grade.q is None or not math.isfinite(grade.q):
        return NO_CREDIT
    return NO_CREDIT if grade.q <= MIN_Q else min(grade.q, MAX_Q)


class WindowCutter:
    """Call after_turn() after every agent turn and finish() when the episode ends."""

    def __init__(self) -> None:
        self.file_hash: str | None = None  # None means no file
        self.value: float | None = NO_CREDIT
        self.first_turn = 0
        self.cheat_attempt = False
        self.tainted = False  # a cheat attempt happened earlier in the episode

    def flag_cheat_attempt(self) -> None:
        """Mark the open window: it gets CHEAT_PENALTY, even if the attempt was blocked.

        Later windows are masked, because their files may use what the attempt found.
        """
        self.cheat_attempt = True

    def _close(self, last_turn: int, value: float | None, reward: float | None) -> Window:
        if self.cheat_attempt:
            reward = CHEAT_PENALTY
        elif self.tainted:
            reward = None
        window = Window(self.first_turn, last_turn, value, reward, self.cheat_attempt)
        self.tainted = self.tainted or self.cheat_attempt
        self.value, self.first_turn, self.cheat_attempt = value, last_turn + 1, False
        return window

    def after_turn(self, turn: int, file_hash: str | None, grade: Callable[[], Grade]) -> Window | None:
        """Close a window if the file changed. `grade` is only called then."""
        if file_hash == self.file_hash:
            return None
        value = file_value(grade()) if file_hash is not None else NO_CREDIT
        reward = None if value is None or self.value is None else value - self.value
        self.file_hash = file_hash
        return self._close(turn, value, reward)

    def finish(self, last_turn: int) -> Window | None:
        """Close the turns after the last file change; the file is unchanged, so reward 0."""
        if last_turn < self.first_turn:
            return None
        return self._close(last_turn, self.value, None if self.value is None else 0.0)


@dataclass(slots=True)
class ClosedWindow:
    """A window with the response ids of its first and last policy calls."""

    index: int  # 1-based: window k has reward v_k - v_{k-1}
    window: Window
    first_call_id: str | None
    last_call_id: str | None
    final: bool = False

    @property
    def masked(self) -> bool:
        return self.window.reward is None

    def to_json(self, segment: int = 0) -> dict:
        return {
            "index": self.index,
            "first_call_id": self.first_call_id,
            "last_call_id": self.last_call_id,
            "first_turn": self.window.first_turn,
            "last_turn": self.window.last_turn,
            "value": self.window.value,
            "reward": self.window.reward,
            "masked": self.masked,
            "cheat": self.window.cheat_attempt,
            "final": self.final,
            "segment": segment,
        }


class WindowRecorder:
    """Cut one episode into windows by asking the resources server for the submission hash.

    Call ``before_call()`` before each policy call (the previous turn's tools have run),
    ``record_call()`` with each policy response, and ``close()`` when the episode ends.
    A window is handed to ``on_window`` only once the next policy call succeeded, so the
    episode's last window always comes from ``close()`` and can be marked final.
    Scores stay on this trusted side: nothing here is shown to the policy.
    """

    def __init__(
        self,
        *,
        server_client: ServerClient,
        resources_server_name: str,
        cookies: dict[str, str],
        on_window: Callable[[ClosedWindow], None] | None = None,
    ) -> None:
        self._server_client = server_client
        self._resources_server_name = resources_server_name
        self._cookies = cookies
        self._on_window = on_window
        self.cutter = WindowCutter()
        self.responses: list[NeMoGymResponse] = []
        self.windows: list[ClosedWindow] = []
        self._held: ClosedWindow | None = None

    @property
    def call_ids(self) -> list[str]:
        return [response.id for response in self.responses]

    def record_call(self, response: NeMoGymResponse) -> None:
        self.responses.append(response)
        if self._held is not None and self._on_window is not None:
            self._on_window(self._held)
        self._held = None

    async def before_call(self) -> None:
        if self.responses and (window := await self._check(len(self.responses) - 1)) is not None:
            self._held = window

    async def close(self) -> list[ClosedWindow]:
        """Grade the current file and close the open window(s); the caller emits them."""
        last_turn = len(self.responses) - 1
        closed = [] if self._held is None else [self._held]
        self._held = None
        if last_turn >= 0 and (window := await self._check(last_turn)) is not None:
            closed.append(window)
        if (tail := self.cutter.finish(last_turn)) is not None:
            closed.append(self._add(tail))
        return closed

    async def _check(self, turn: int) -> ClosedWindow | None:
        file_hash, grade = await self._observe()
        window = self.cutter.after_turn(turn, file_hash, lambda: grade)
        return None if window is None else self._add(window)

    def _add(self, window: Window) -> ClosedWindow:
        ids = self.call_ids
        closed = ClosedWindow(
            index=len(self.windows) + 1,
            window=window,
            first_call_id=ids[window.first_turn] if window.first_turn < len(ids) else None,
            last_call_id=ids[window.last_turn] if 0 <= window.last_turn < len(ids) else None,
        )
        self.windows.append(closed)
        return closed

    async def _post(self, url_path: str) -> dict:
        response = await self._server_client.post(
            server_name=self._resources_server_name,
            url_path=url_path,
            json={},
            cookies=self._cookies,
        )
        await raise_for_status(response)
        return await get_response_json(response)

    async def _observe(self) -> tuple[str | None, Grade | None]:
        """Current file hash, plus its grade when it differs from the last window's file.

        ``WindowCutter.after_turn`` only reads the grade when the hash changed to a file.
        """
        try:
            file_hash = (await self._post("/submission_hash"))["hash"]
            if file_hash is None or file_hash == self.cutter.file_hash:
                return file_hash, None
            graded = await self._post("/grade_submission")
            # The graded copy's hash wins: the file may have changed after /submission_hash.
            grade = Grade(graded["status"], graded.get("q"), graded.get("reason", ""))
            return graded["hash"], grade
        except Exception as error:  # noqa: BLE001 -- an infra failure masks the window
            LOGGER.warning("submission hash or grade unavailable: %s: %s", type(error).__name__, error)
            return HASH_UNAVAILABLE, Grade("infra_error", reason=f"{type(error).__name__}: {error}"[:200])
