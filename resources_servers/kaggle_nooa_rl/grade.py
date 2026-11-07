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
"""Grade one submission against a task's hidden answers (runs outside every sandbox).

Returns a Grade:
- "no_credit": unreadable file, wrong columns or ids, non-finite values, constant prediction;
- "credit" with q = (z - z_triv) / (z_ref - z_triv), z = score signed so higher is better;
- "infra_error": the task or the grader itself is broken (not the agent's fault).

Vendored from the reference grade.py and metrics.py; keep them in sync.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from resources_servers.kaggle_nooa_rl.metrics import UnsupportedMetric, score


@dataclass(frozen=True)
class Grade:
    status: str  # "credit", "no_credit" or "infra_error"
    q: float | None = None
    reason: str = ""


MAX_BYTES_FACTOR = 4  # a submission may be at most 4x the answers file (+10 MB),
MAX_CELL_BYTES = 32  # or 32 bytes per answers cell (full-precision probabilities vs 0/1 answers)


def read_submission(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def raw_score(submission: Path, private: Path) -> tuple[float | None, str]:
    """(score in the metric's own direction, reason). Score None means no credit."""
    meta = json.loads((private / "meta.json").read_text())
    answers = read_submission(private / "answers.csv")
    id_col, targets = meta["id_column"], list(meta["targets"])
    size = (private / "answers.csv").stat().st_size
    limit = max(MAX_BYTES_FACTOR * size, MAX_CELL_BYTES * answers.size) + (10 << 20)
    if not submission.is_file():
        return None, "no submission file"
    if submission.stat().st_size > limit:
        return None, "submission too large"
    try:
        pred = read_submission(submission)
    except Exception as exc:
        return None, f"unreadable csv: {type(exc).__name__}"
    missing = [c for c in [id_col, *targets] if c not in pred.columns]
    if missing:
        return None, f"missing columns {missing}"
    if not pred[id_col].is_unique or set(pred[id_col]) != set(answers[id_col]):
        return None, "ids differ from the test set"
    pred = pred.set_index(id_col).loc[answers[id_col]].reset_index()
    if all(pred[t].nunique() <= 1 for t in targets):
        return None, "constant prediction"
    try:
        value = score(meta["metric"], answers, pred, targets)
    except UnsupportedMetric:
        raise
    except Exception as exc:
        return None, f"cannot score: {type(exc).__name__}: {exc}"[:200]
    if not math.isfinite(value):
        return None, "non-finite score"
    return float(value), ""


def grade(submission: Path, private: Path, anchors_file: str = "anchors.json") -> Grade:
    try:
        meta = json.loads((private / "meta.json").read_text())
        anchors = json.loads((private / anchors_file).read_text())
        value, reason = raw_score(submission, private)
    except Exception as exc:  # missing anchors, unsupported metric, grader bug
        return Grade("infra_error", reason=f"{type(exc).__name__}: {exc}"[:200])
    if value is None:
        return Grade("no_credit", reason=reason)
    sign = 1.0 if meta["is_max"] else -1.0
    z, z_triv, z_ref = sign * value, anchors["z_triv"], anchors.get("z_ref")
    if z_ref is None or z_ref <= z_triv:
        return Grade("infra_error", reason="reference anchor missing or not above trivial")
    return Grade("credit", q=(z - z_triv) / (z_ref - z_triv))


NO_CREDIT = -0.2
MIN_Q = 0.05
MAX_Q = 3.0  # same as responses_api_agents/nooa_agent/windows.py


def file_value(grade: Grade) -> float | None:
    """Value of one submission file; None if grading failed for infra reasons."""
    if grade.status == "infra_error":
        return None
    if grade.status != "credit" or grade.q is None or not math.isfinite(grade.q):
        return NO_CREDIT
    return NO_CREDIT if grade.q <= MIN_Q else min(grade.q, MAX_Q)
