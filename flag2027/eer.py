"""Standalone equal error rate with an explicit score direction.

Officially, a lower distance means a stronger match (docs/ARCHITECTURE.md), so
raw distances are LOWER_IS_MATCH. Negated distances, as used for local validation,
are HIGHER_IS_MATCH and give the same ordering. The direction is a required
argument with no default.

Definitions, with an accepted pair being one on the match side of threshold t:
    FAR(t) = accepted non-matching pairs / all non-matching pairs
    FRR(t) = rejected matching pairs / all matching pairs

The operating points are joined by straight lines, and the EER is where that
curve crosses FAR = FRR. This matches the method in the supplied scorer, which
root-finds on a linearly interpolated ROC curve. Tied scores form a single
operating point, so the result does not depend on row order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HIGHER_IS_MATCH = "higher_is_match"
LOWER_IS_MATCH = "lower_is_match"


@dataclass(frozen=True)
class EERResult:
    """`eer` is a fraction in [0, 1]. `threshold` uses the input score's scale."""

    eer: float
    threshold: float
    far_at_threshold: float
    frr_at_threshold: float
    n_matching: int
    n_non_matching: int
    score_direction: str

    @property
    def eer_percent(self) -> float:
        return 100.0 * self.eer


def compute_eer(scores, labels, *, score_direction: str) -> EERResult:
    """Compute the EER; `labels` holds 1 for a matching pair and 0 otherwise.

    The returned threshold is the first operating point, moving from strict to
    lenient, at which FAR >= FRR. A pair is accepted at it when its score is
    >= threshold (HIGHER_IS_MATCH) or <= threshold (LOWER_IS_MATCH).
    """
    if score_direction not in (HIGHER_IS_MATCH, LOWER_IS_MATCH):
        raise ValueError(f"Unknown score_direction: {score_direction!r}.")
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    if scores.ndim != 1 or labels.ndim != 1 or scores.size != labels.size:
        raise ValueError("scores and labels must be one-dimensional and of equal length.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores contain NaN or Inf.")
    if not np.all((labels == 0) | (labels == 1)):
        raise ValueError("labels must contain only 0 and 1.")
    matching = labels == 1
    n_matching = int(matching.sum())
    n_non_matching = int(matching.size - n_matching)
    if n_matching == 0 or n_non_matching == 0:
        raise ValueError("Both matching and non-matching pairs are required.")

    match_scores = scores if score_direction == HIGHER_IS_MATCH else -scores

    # Walk from the strictest threshold to the most lenient, one distinct score at a time.
    order = np.argsort(-match_scores, kind="stable")
    sorted_scores = match_scores[order]
    sorted_matching = matching[order]
    last_of_each_tie = np.flatnonzero(np.diff(sorted_scores) != 0)
    last_of_each_tie = np.append(last_of_each_tie, sorted_scores.size - 1)

    accepted_matching = np.cumsum(sorted_matching)[last_of_each_tie]
    accepted_non_matching = np.cumsum(~sorted_matching)[last_of_each_tie]
    far = np.concatenate(([0.0], accepted_non_matching / n_non_matching))
    frr = np.concatenate(([1.0], 1.0 - accepted_matching / n_matching))

    # far - frr rises from -1 to +1, so a first non-negative point always exists.
    gap = far - frr
    crossing = int(np.argmax(gap >= 0))
    before = crossing - 1
    weight = -gap[before] / (gap[crossing] - gap[before])
    eer = far[before] + weight * (far[crossing] - far[before])

    threshold = sorted_scores[last_of_each_tie[crossing - 1]]
    if score_direction == LOWER_IS_MATCH:
        threshold = -threshold
    return EERResult(
        eer=float(eer),
        threshold=float(threshold),
        far_at_threshold=float(far[crossing]),
        frr_at_threshold=float(frr[crossing]),
        n_matching=n_matching,
        n_non_matching=n_non_matching,
        score_direction=score_direction,
    )
