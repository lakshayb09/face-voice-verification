"""Score-file handling and reporting, with local and official results kept apart.

Official labels are hidden and nothing here reads, derives or guesses them.
Scores are matched to pairs by key only, never by row position.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .eer import EERResult, compute_eer

SOURCE_LOCAL = "local_validation"
SOURCE_OFFICIAL = "official"

# The two heard-language conditions that the labelled training speakers can imitate.
LOCAL_CONDITION_KEYS = ("local_standard_english", "local_gender_english")


class ScoreFileError(ValueError):
    """A score file cannot be matched exactly to its pair list."""


def read_score_file(path: Path) -> dict[str, float]:
    """Read `<key> <score>` lines, rejecting duplicates and non-finite scores."""
    scores: dict[str, float] = {}
    with open(path, encoding="utf-8", newline=None) as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 2:
                raise ScoreFileError(f"{path}:{number}: expected '<key> <score>'.")
            key, text = fields
            try:
                score = float(text)
            except ValueError as error:
                raise ScoreFileError(f"{path}:{number}: score {text!r} is not a number.") from error
            if not math.isfinite(score):
                raise ScoreFileError(f"{path}:{number}: score is not finite.")
            if key in scores:
                raise ScoreFileError(f"{path}:{number}: duplicate key {key}.")
            scores[key] = score
    return scores


def align_scores(pair_keys: Sequence[str], scores_by_key: Mapping[str, float]) -> np.ndarray:
    """Return scores in `pair_keys` order, requiring the two key sets to be identical."""
    if len(set(pair_keys)) != len(pair_keys):
        raise ScoreFileError("Pair keys contain duplicates.")
    missing = set(pair_keys) - set(scores_by_key)
    extra = set(scores_by_key) - set(pair_keys)
    if missing or extra:
        raise ScoreFileError(f"Key mismatch: {len(missing)} missing, {len(extra)} unexpected.")
    return np.array([scores_by_key[key] for key in pair_keys], dtype=np.float64)


@dataclass(frozen=True)
class EvaluationReport:
    """Per-condition EERs. `overall_percent` exists only for official results."""

    source: str
    results: Mapping[str, EERResult]
    overall_percent: float | None

    def as_dict(self) -> dict:
        return {
            "source": self.source,
            "overall_percent": self.overall_percent,
            "conditions": {
                key: {
                    "eer_percent": result.eer_percent,
                    "threshold": result.threshold,
                    "n_matching": result.n_matching,
                    "n_non_matching": result.n_non_matching,
                    "score_direction": result.score_direction,
                }
                for key, result in self.results.items()
            },
        }


def _score_conditions(scored: Mapping[str, tuple], score_direction: str) -> dict[str, EERResult]:
    return {
        key: compute_eer(scores, labels, score_direction=score_direction)
        for key, (scores, labels) in scored.items()
    }


def evaluate_local(scored: Mapping[str, tuple], *, score_direction: str) -> EvaluationReport:
    """Report held-out training-speaker results. These are English-only, with no overall score.
    """
    unknown = set(scored) - set(LOCAL_CONDITION_KEYS)
    if unknown:
        raise ValueError(f"Not local conditions: {sorted(unknown)}.")
    return EvaluationReport(SOURCE_LOCAL, _score_conditions(scored, score_direction), None)
