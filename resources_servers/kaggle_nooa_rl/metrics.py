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
"""Scorers for the canonical metric names in scripts/score_validation_against_leaderboard.py.

score(metric, truth, pred, targets) takes two DataFrames of strings aligned row by row and
returns a float in the metric's own direction (meta.json is_max says which way is better).
Several target columns: label metrics are averaged over columns; log_loss treats the columns
as one probability matrix. Numeric metrics skip rows whose true value is blank.
Unsupported metrics raise UnsupportedMetric.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn import metrics as skm


class UnsupportedMetric(Exception):
    pass


def as_float(column: pd.Series) -> np.ndarray:
    values = pd.to_numeric(column, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("non-finite prediction")
    return values


def as_label(column: pd.Series) -> np.ndarray:
    """Labels as strings, with numeric spellings unified ("1" == "1.0")."""
    numeric = pd.to_numeric(column, errors="coerce")
    if numeric.notna().all():
        return np.array([repr(float(v)) for v in numeric])
    text = column.astype(str).str.strip()
    if set(text.str.lower()) <= {"true", "false"}:  # TRUE/True/true all mean 1.0
        return np.where(text.str.lower() == "true", repr(1.0), repr(0.0))
    return text.to_numpy()


def _binary_pos(truth: np.ndarray) -> str | None:
    values = set(truth)
    for pos in (repr(1.0), "1", "True", "true", "yes", "Yes"):
        if pos in values and len(values) <= 2:
            return pos
    return None


def _f1_like(fn, t: np.ndarray, p: np.ndarray, average: str | None) -> float:
    if average is None:
        pos = _binary_pos(t)
        if pos is not None:
            return fn(t, p, pos_label=pos, average="binary", zero_division=0)
        average = "macro"
    return fn(t, p, average=average, zero_division=0)


def _apk(actual: list[str], predicted: list[str], k: int) -> float:
    predicted = predicted[:k]
    hits, total = 0, 0.0
    for i, item in enumerate(predicted):
        if item in actual and item not in predicted[:i]:
            hits += 1
            total += hits / (i + 1)
    return total / min(len(actual), k) if actual else 0.0


def _ndcg(actual: list[str], predicted: list[str], k: int) -> float:
    gains = [1.0 / math.log2(i + 2) for i, item in enumerate(predicted[:k]) if item in actual]
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(actual), k)))
    return sum(gains) / ideal if ideal else 0.0


def _recall_k(actual: list[str], predicted: list[str], k: int) -> float:
    return len(set(actual) & set(predicted[:k])) / len(set(actual)) if actual else 0.0


def _precision_k(actual: list[str], predicted: list[str], k: int) -> float:
    return len(set(actual) & set(predicted[:k])) / k


def _best_error_k(actual: list[str], predicted: list[str], k: int) -> float:
    return 0.0 if set(actual) & set(predicted[:k]) else 1.0


def _items(value: str) -> list[str]:
    """A ranked list: a JSON list ('["a", "b"]') or space-separated items."""
    value = str(value).strip()
    return [str(x) for x in json.loads(value)] if value.startswith("[") else value.split()


def _rank_metric(fn, t: pd.Series, p: pd.Series, k: int | None = None) -> float:
    actual = [_items(v) for v in t]
    predicted = [_items(v) for v in p]
    k = k or max(1, max(len(x) for x in predicted))
    return float(np.mean([fn(a, b, k) for a, b in zip(actual, predicted)]))


def _jaccard_words(t: pd.Series, p: pd.Series) -> float:
    def one(a: str, b: str) -> float:
        a, b = set(str(a).lower().split()), set(str(b).lower().split())
        return 1.0 if not a and not b else len(a & b) / len(a | b)

    return float(np.mean([one(a, b) for a, b in zip(t, p)]))


def _micro_f1_sets(t: np.ndarray, p: np.ndarray) -> float:
    """Micro F1 over space-separated label sets (Kaggle F-Score Beta (Micro), beta=1)."""
    tp = fp = fn = 0
    for a, b in zip(t, p):
        a, b = set(str(a).split()), set(str(b).split())
        tp, fp, fn = tp + len(a & b), fp + len(b - a), fn + len(a - b)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def _levenshtein(a: str, b: str) -> int:
    """Character edit distance; one numpy pass per character of a."""
    if not a or not b:
        return len(a) + len(b)
    codes = np.array([ord(c) for c in b])
    steps = np.arange(len(b) + 1)
    row = steps
    for char in a:
        new = np.empty_like(row)
        new[0] = row[0] + 1
        new[1:] = np.minimum(row[:-1] + (codes != ord(char)), row[1:] + 1)
        row = np.minimum.accumulate(new - steps) + steps  # insertions
    return int(row[-1])


def _levenshtein_mean(t: pd.Series, p: pd.Series) -> float:
    return float(np.mean([_levenshtein(str(a), str(b)) for a, b in zip(t, p)]))


def _gini(t: np.ndarray, p: np.ndarray) -> float:
    order = np.lexsort((np.arange(len(p)), -p))  # by prediction, descending, ties by row
    cum = np.cumsum(t[order]) / t.sum()
    return cum.sum() / len(t) - (len(t) + 1) / (2 * len(t))


def _capped_binomial_deviance(t: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 0.01, 0.99)
    return float(-np.mean(t * np.log10(p) + (1 - t) * np.log10(1 - p)))


def _rmspe(t: np.ndarray, p: np.ndarray) -> float:
    mask = t != 0
    return math.sqrt(np.mean(((t[mask] - p[mask]) / t[mask]) ** 2)) if mask.any() else 0.0


def _pixels(rle: str) -> np.ndarray:
    runs = np.array(str(rle).split(), dtype=np.int64).reshape(-1, 2)
    return np.concatenate([np.arange(s, s + n) for s, n in runs]) if len(runs) else runs[:, 0]


def _dice(t: pd.Series, p: pd.Series) -> float:
    """Kaggle Dice: mean per-row dice of RLE masks ("start length ..."), empty vs empty = 1.
    A 0/1 value per row (one pixel per row) is scored as one global mask."""
    if t.str.strip().isin(["0", "1"]).all():
        a, b = as_float(t) > 0.5, as_float(p) > 0.5
        return 2 * (a & b).sum() / (a.sum() + b.sum()) if a.any() or b.any() else 1.0
    scores = []
    for x, y in zip(t, p):
        a, b = _pixels(x), _pixels(y)
        both = len(a) + len(b)
        scores.append(2 * len(np.intersect1d(a, b)) / both if both else 1.0)
    return float(np.mean(scores))


_TOKEN = re.compile(r"[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff]|\w+|[^\w\s]")


def _bleu(t: pd.Series, p: pd.Series) -> float:
    """Corpus BLEU-4 in 0..100 (sacreBLEU style: exp smoothing; CJK split per character)."""
    match, total, ref_len, hyp_len = np.zeros(4), np.zeros(4), 0, 0
    for ref, hyp in zip(t, p):
        r, h = _TOKEN.findall(str(ref)), _TOKEN.findall(str(hyp))
        ref_len, hyp_len = ref_len + len(r), hyp_len + len(h)
        for n in range(1, 5):
            grams = Counter(tuple(h[i : i + n]) for i in range(len(h) - n + 1))
            ref_grams = Counter(tuple(r[i : i + n]) for i in range(len(r) - n + 1))
            match[n - 1] += sum((grams & ref_grams).values())
            total[n - 1] += max(len(h) - n + 1, 0)
    if not total.all():
        return 0.0
    smooth, logs = 1.0, []
    for m, n in zip(match, total):
        if m == 0:
            smooth *= 2
            m = 1 / smooth
        logs.append(math.log(m / n))
    penalty = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return 100 * penalty * math.exp(np.mean(logs))


def _answer(value: str) -> str:
    try:
        return repr(float(value))
    except ValueError:
        return str(value).strip().lower()


def _accuracy_multiple(t: pd.Series, p: pd.Series) -> float:
    """Right if the prediction equals the answer or any of its comma-separated options."""

    def right(a: str, b: str) -> bool:
        options = [a, *str(a).strip("[] ").split(",")]
        return _answer(b) in {_answer(o) for o in options}

    return float(np.mean([right(a, b) for a, b in zip(t, p)]))


def _haversine(truth: pd.DataFrame, pred: pd.DataFrame, targets: list[str]) -> float:
    """Mean great-circle distance in km; target columns named lat* and lon*/lng*."""
    lat = next(c for c in targets if c.lower().startswith("lat"))
    lon = next(c for c in targets if c.lower().startswith(("lon", "lng")))
    lat1, lon1 = np.radians(as_float(truth[lat])), np.radians(as_float(truth[lon]))
    lat2, lon2 = np.radians(as_float(pred[lat])), np.radians(as_float(pred[lon]))
    h = np.sin((lat2 - lat1) / 2) ** 2
    h += np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(np.mean(2 * 6371.0 * np.arcsin(np.sqrt(h))))


def _vectors(column: pd.Series) -> np.ndarray:
    return np.array([np.array(str(v).strip("[] ").split(","), dtype=float) for v in column])


def _cosine(truth: pd.DataFrame, pred: pd.DataFrame, targets: list[str]) -> float:
    """Mean row cosine similarity of comma-separated vectors; text targets are not scored."""
    sims = []
    for c in targets:
        try:
            a = _vectors(truth[c])
        except ValueError:
            continue
        b = _vectors(pred[c])
        norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        sims.append(np.mean(np.sum(a * b, 1) / norms))
    return float(np.mean(sims))


def _per_column(fn, truth: pd.DataFrame, pred: pd.DataFrame, targets: list[str]) -> float:
    return float(np.mean([fn(truth[c], pred[c]) for c in targets]))


def _num(fn):
    def scored(t: pd.Series, p: pd.Series) -> float:
        keep = (t.astype(str).str.strip() != "").to_numpy()
        return fn(as_float(t[keep]), as_float(p[keep]))

    return scored


def _lab(fn):
    return lambda t, p: fn(as_label(t), as_label(p))


def _rmsle(t: np.ndarray, p: np.ndarray) -> float:
    if (p < -1).any() or (t < -1).any():
        raise ValueError("rmsle needs values > -1")
    return math.sqrt(skm.mean_squared_log_error(t, p))


def _mape(t: np.ndarray, p: np.ndarray) -> float:
    mask = t != 0
    return float(np.mean(np.abs((t[mask] - p[mask]) / t[mask]))) * 100 if mask.any() else 0.0


def _smape(t: np.ndarray, p: np.ndarray) -> float:
    denom = np.abs(t) + np.abs(p)
    ratio = np.where(denom == 0, 0.0, 2 * np.abs(p - t) / np.where(denom == 0, 1, denom))
    return float(np.mean(ratio)) * 100


def _auc(t: pd.Series, p: pd.Series) -> float:
    labels, scores = as_label(t), as_float(p)
    pos = _binary_pos(labels)
    if pos is None:
        raise UnsupportedMetric("roc_auc needs a binary 0/1 target per column")
    return skm.roc_auc_score(labels == pos, scores)


def _ap(t: pd.Series, p: pd.Series) -> float:
    labels, scores = as_label(t), as_float(p)
    pos = _binary_pos(labels)
    if pos is None:
        raise UnsupportedMetric("average_precision needs a binary target")
    return skm.average_precision_score(labels == pos, scores)


def _corr(method: str):
    def fn(t: pd.Series, p: pd.Series) -> float:
        a, b = pd.Series(as_float(t)), pd.Series(as_float(p))
        if method == "spearman":
            a, b = a.rank(), b.rank()
        value = a.corr(b)
        return 0.0 if not np.isfinite(value) else float(value)

    return fn


def _log_loss(truth: pd.DataFrame, pred: pd.DataFrame, targets: list[str]) -> float:
    probs = np.clip(np.column_stack([as_float(pred[c]) for c in targets]), 1e-15, 1 - 1e-15)
    if len(targets) == 1:  # one column: probability of the positive class
        labels = as_label(truth[targets[0]])
        pos = _binary_pos(labels)
        if pos is None:
            raise UnsupportedMetric("single-column log_loss needs a binary target")
        y = (labels == pos).astype(float)
        p = probs[:, 0]
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    onehot = np.column_stack([as_float(truth[c]) for c in targets])
    probs = probs / probs.sum(axis=1, keepdims=True)
    return float(-np.mean(np.sum(onehot * np.log(probs), axis=1)))


LABEL = {
    "accuracy": _lab(skm.accuracy_score),
    "balanced_accuracy": _lab(skm.balanced_accuracy_score),
    "f1": _lab(lambda t, p: _f1_like(skm.f1_score, t, p, None)),
    "macro_f1": _lab(lambda t, p: _f1_like(skm.f1_score, t, p, "macro")),
    "micro_f1": _lab(lambda t, p: _f1_like(skm.f1_score, t, p, "micro")),
    "weighted_f1": _lab(lambda t, p: _f1_like(skm.f1_score, t, p, "weighted")),
    "precision": _lab(lambda t, p: _f1_like(skm.precision_score, t, p, None)),
    "recall": _lab(lambda t, p: _f1_like(skm.recall_score, t, p, None)),
    "matthews_correlation_coefficient": _lab(skm.matthews_corrcoef),
    "quadratic_weighted_kappa": _lab(lambda t, p: skm.cohen_kappa_score(t, p, weights="quadratic")),
    "rmse": _num(lambda t, p: math.sqrt(skm.mean_squared_error(t, p))),
    "mean_squared_error": _num(skm.mean_squared_error),
    "mean_absolute_error": _num(skm.mean_absolute_error),
    "rmsle": _num(_rmsle),
    "mape": _num(_mape),
    "smape": _num(_smape),
    "r2": _num(skm.r2_score),
    "pearson": _corr("pearson"),
    "correlation": _corr("pearson"),
    "spearman": _corr("spearman"),
    "roc_auc": _auc,
    "average_precision": _ap,
    "map_at_k": lambda t, p: _rank_metric(_apk, t, p),
    "ndcg": lambda t, p: _rank_metric(_ndcg, t, p),
    "jaccard": _jaccard_words,
    "cohen_kappa": _lab(skm.cohen_kappa_score),
    "adjusted_rand": _lab(skm.adjusted_rand_score),
    "fbeta_micro": _lab(_micro_f1_sets),
    "msle": _num(skm.mean_squared_log_error),
    "rmspe": _num(_rmspe),
    "brier": _num(lambda t, p: float(np.mean((p - t) ** 2))),
    "capped_binomial_deviance": _num(_capped_binomial_deviance),
    "normalized_gini": _num(lambda t, p: _gini(t, p) / _gini(t, t)),
    "levenshtein_mean": _levenshtein_mean,
    "dice": _dice,
    "bleu": _bleu,
    "accuracy_multiple_correct": _accuracy_multiple,
    "precision_at_k": lambda t, p: _rank_metric(_precision_k, t, p),
    "recall_at_3": lambda t, p: _rank_metric(_recall_k, t, p, 3),
    "mean_best_error_at_3": lambda t, p: _rank_metric(_best_error_k, t, p, 3),
}
MATRIX = {
    "log_loss": _log_loss,
    "cross_entropy": _log_loss,
    "haversine": _haversine,
    "cosine_similarity": _cosine,
}
SUPPORTED = set(LABEL) | set(MATRIX)


def score(metric: str | None, truth: pd.DataFrame, pred: pd.DataFrame, targets: list[str]) -> float:
    if metric in MATRIX:
        return MATRIX[metric](truth, pred, targets)
    if metric in LABEL:
        return _per_column(LABEL[metric], truth, pred, targets)
    raise UnsupportedMetric(f"no scorer for metric {metric!r}")
