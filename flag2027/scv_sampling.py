"""Identity-balanced, gender-aware P x K batch sampling for SCV.

Every batch holds up to P identities with up to K rows each. In the contrastive loss every
other identity in the batch is a negative, so batch composition *is* negative sampling:

* single-gender batch (probability `same_gender_batch_fraction`): all P identities share one
  gender. Every negative is a same-gender negative, so gender cannot separate any pair.
  The gender alternates f, m, f, m, ... across single-gender batches, so both are trained equally.
* mixed batch (otherwise): P/2 identities of each gender (the odd one alternates). For an
  anchor, (P/2 - 1) of its P - 1 negative identities are same-gender.

Identities are drawn from per-gender queues: a shuffled list of the gender's identities that
is consumed in order and refilled with a fresh shuffle when empty. Every identity is therefore
used about equally often, whatever its clip count. An identity never appears twice in a batch.
Rows are drawn without replacement; an identity with fewer than K rows contributes all of them.

Gender codes are used only here, at training time. Nothing in the model sees them.
All randomness comes from the sampler's own numpy Generator, whose state is checkpointed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

MIXED = -1


@dataclass(frozen=True)
class PKBatch:
    rows: np.ndarray   # dataset row indices
    gender: int        # the gender code of a single-gender batch, or MIXED


class GenderBalancedPKSampler:
    def __init__(self, targets, genders, identities_per_batch: int, samples_per_identity: int,
                 same_gender_batch_fraction: float, seed: int, batches_per_epoch: int | None = None):
        targets = np.asarray(targets)
        genders = np.asarray(genders)
        if targets.ndim != 1 or targets.shape != genders.shape or targets.size == 0:
            raise ValueError("targets and genders must be non-empty, one-dimensional and of equal length.")
        if identities_per_batch < 2 or samples_per_identity < 1:
            raise ValueError("Need identities_per_batch >= 2 and samples_per_identity >= 1.")
        if not 0.0 <= same_gender_batch_fraction <= 1.0:
            raise ValueError("same_gender_batch_fraction must be in [0, 1].")
        self.P, self.K = int(identities_per_batch), int(samples_per_identity)
        self.fraction = float(same_gender_batch_fraction)

        self.rows_by_identity: dict[int, np.ndarray] = {}
        self.gender_of: dict[int, int] = {}
        for identity in np.unique(targets):
            rows = np.flatnonzero(targets == identity)
            codes = np.unique(genders[rows])
            if codes.size != 1:
                raise ValueError(f"Identity {identity} has rows with more than one gender code.")
            self.rows_by_identity[int(identity)] = rows
            self.gender_of[int(identity)] = int(codes[0])
        if len(self.rows_by_identity) < 2:
            raise ValueError("At least two identities are needed to form a negative.")
        self.genders = sorted(set(self.gender_of.values()))
        self.identities_by_gender = {
            g: sorted(i for i, gi in self.gender_of.items() if gi == g) for g in self.genders}
        # Genders that can fill a single-gender batch (two or more identities).
        self.single_capable = [g for g in self.genders if len(self.identities_by_gender[g]) >= 2]

        self.batches_per_epoch = (max(1, math.ceil(targets.size / (self.P * self.K)))
                                  if batches_per_epoch is None else int(batches_per_epoch))
        if self.batches_per_epoch < 1:
            raise ValueError("batches_per_epoch must be positive.")
        self.rng = np.random.default_rng(seed)
        self._queues: dict[int, list[int]] = {g: [] for g in self.genders}
        self._next_single = 0   # index into single_capable
        self._next_mixed_extra = 0  # which gender gets the extra identity when P is odd

    # -- drawing ------------------------------------------------------------------------------
    def _take(self, gender: int, n: int, exclude: set[int]) -> list[int]:
        """Take up to n distinct identities of `gender` from its queue, refilling as needed."""
        pool = self.identities_by_gender[gender]
        n = min(n, sum(i not in exclude for i in pool))
        taken: list[int] = []
        queue = self._queues[gender]
        while len(taken) < n:
            # First queued identity not already in this batch. Skipped ones keep their place,
            # so they lead the next batch; a fresh shuffled round is appended when none qualifies.
            index = next((k for k, c in enumerate(queue) if c not in exclude and c not in taken), None)
            if index is None:
                queue.extend(int(i) for i in self.rng.permutation(pool))
                continue
            taken.append(queue.pop(index))
        return taken

    def _rows_for(self, identities: list[int]) -> np.ndarray:
        parts = []
        for identity in identities:
            rows = self.rows_by_identity[identity]
            k = min(self.K, rows.size)
            parts.append(self.rng.choice(rows, size=k, replace=False))
        return np.concatenate(parts)

    def next_batch(self) -> PKBatch:
        single = bool(self.single_capable) and self.rng.random() < self.fraction
        if single or len(self.genders) == 1:
            gender = self.single_capable[self._next_single % len(self.single_capable)]
            self._next_single += 1
            identities = self._take(gender, self.P, set())
            return PKBatch(self._rows_for(identities), gender)
        # Mixed: split P across genders, alternating which gets the odd identity.
        n = len(self.genders)
        shares = [self.P // n] * n
        for extra in range(self.P - sum(shares)):
            shares[(self._next_mixed_extra + extra) % n] += 1
        self._next_mixed_extra = (self._next_mixed_extra + 1) % n
        identities: list[int] = []
        for gender, share in zip(self.genders, shares):
            identities += self._take(gender, share, set(identities))
        if len(identities) < 2:
            raise RuntimeError("A mixed batch could not be given two identities.")
        return PKBatch(self._rows_for(identities), MIXED)

    def epoch(self) -> list[PKBatch]:
        return [self.next_batch() for _ in range(self.batches_per_epoch)]

    # -- state --------------------------------------------------------------------------------
    def state_dict(self) -> dict:
        """Plain, checkpoint-safe state. The numpy bit-generator state is JSON text (it holds 128-bit ints)."""
        return {
            "rng": json.dumps(self.rng.bit_generator.state),
            "queues": {str(g): list(q) for g, q in self._queues.items()},
            "next_single": self._next_single,
            "next_mixed_extra": self._next_mixed_extra,
        }

    def load_state_dict(self, state: dict) -> None:
        self.rng.bit_generator.state = json.loads(state["rng"])
        self._queues = {int(g): [int(i) for i in q] for g, q in state["queues"].items()}
        self._next_single = int(state["next_single"])
        self._next_mixed_extra = int(state["next_mixed_extra"])


def negative_gender_counts(targets, genders, rows) -> tuple[int, int]:
    """(same-gender, total) ordered negative pairs (i, j), y_i != y_j, among `rows` of one batch."""
    t = np.asarray(targets)[rows]
    g = np.asarray(genders)[rows]
    different = t[:, None] != t[None, :]
    same_gender = g[:, None] == g[None, :]
    return int((different & same_gender).sum()), int(different.sum())
