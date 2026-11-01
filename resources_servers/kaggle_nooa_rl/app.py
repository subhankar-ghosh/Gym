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
"""Kaggle task state for window-level NOOA RL: the submission file and its grade.

Each session has a workspace ``<workspace_root>/<session id>/``; the agent's sandbox writes
``submission/submission.csv`` there. Grading copies the file out and scores the copy against
``<private_root>/<task_id>/`` (answers.csv, meta.json, anchors.json). Scores go only to the
agent server, which never shows them to the policy.
"""

from __future__ import annotations

import asyncio
import hashlib
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from nemo_gym.base_resources_server import (
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)
from nemo_gym.server_utils import SESSION_ID_KEY
from resources_servers.kaggle_nooa_rl.grade import file_value, grade


SUBMISSION = Path("submission") / "submission.csv"


class KaggleNOOARLConfig(BaseResourcesServerConfig):
    workspace_root: str
    private_root: str


class KaggleSeedSessionRequest(BaseSeedSessionRequest):
    model_config = ConfigDict(extra="allow")

    task_id: str


class KaggleVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")


class KaggleVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")


class SubmissionHashResponse(BaseModel):
    hash: str | None  # sha256 of submission.csv; None when there is no file


class GradeSubmissionResponse(SubmissionHashResponse):
    status: str  # "credit", "no_credit" or "infra_error"
    q: float | None = None
    reason: str = ""


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


class KaggleNOOARLResourcesServer(SimpleResourcesServer):
    ray_enabled = False
    config: KaggleNOOARLConfig
    session_id_to_task: dict[str, str] = Field(default_factory=dict)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/submission_hash")(self.submission_hash)
        app.post("/grade_submission")(self.grade_submission)
        return app

    def _workspace(self, request: Request) -> Path:
        return Path(self.config.workspace_root) / request.session[SESSION_ID_KEY]

    async def seed_session(self, request: Request, body: KaggleSeedSessionRequest) -> BaseSeedSessionResponse:
        self.session_id_to_task[request.session[SESSION_ID_KEY]] = body.task_id
        (self._workspace(request) / SUBMISSION).parent.mkdir(parents=True, exist_ok=True)
        return BaseSeedSessionResponse()

    async def submission_hash(self, request: Request) -> SubmissionHashResponse:
        return SubmissionHashResponse(hash=_sha256(self._workspace(request) / SUBMISSION))

    async def grade_submission(self, request: Request) -> GradeSubmissionResponse:
        task_id = self.session_id_to_task.get(request.session[SESSION_ID_KEY])
        if task_id is None:
            return GradeSubmissionResponse(hash=None, status="infra_error", reason="session was not seeded")
        with tempfile.TemporaryDirectory() as tmp:
            # Grade a copy, so later writes by the agent cannot change what was scored.
            copy = Path(tmp) / "submission.csv"
            source = self._workspace(request) / SUBMISSION
            if source.is_file():
                shutil.copyfile(source, copy)
            result = await asyncio.to_thread(grade, copy, Path(self.config.private_root) / task_id)
            return GradeSubmissionResponse(hash=_sha256(copy), **asdict(result))

    async def verify(self, request: Request, body: KaggleVerifyRequest) -> KaggleVerifyResponse:
        """Whole-episode reward: the value of the final file (0.0 on an infra error)."""
        graded = await self.grade_submission(request)
        value = file_value(graded)
        return KaggleVerifyResponse(
            **body.model_dump(), reward=0.0 if value is None else value, grade=graded.model_dump()
        )


if __name__ == "__main__":
    KaggleNOOARLResourcesServer.run_webserver()
