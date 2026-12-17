"""Speaker-disjoint validation among the English training identities.

Local pair labels come from the supplied training identity mapping, never from
official lists. They can only imitate the English conditions. How the organizers
sampled official pairs is not published, so local EERs are for model selection
and are not estimates of leaderboard values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpeakerSplit:
    train_speakers: tuple[str, ...]
    val_speakers: tuple[str, ...]


@dataclass(frozen=True)
class LocalPairs:
    """Rows index into the feature arrays passed to build_local_pairs."""

    voice_rows: np.ndarray
    face_rows: np.ndarray
    labels: np.ndarray


def speaker_disjoint_split(
    speaker_ids: np.ndarray,
    genders: dict[str, str],
    val_fraction: float,
    seed: int,
    min_val_samples: int = 20,
) -> SpeakerSplit:
    """Choose validation speakers separately within each gender.

    Speakers with fewer than `min_val_samples` rows always train: they would
    contribute almost no validation pairs. Same-gender negatives need at least
    two validation speakers per gender, which is enforced.
    """
    speakers, counts = np.unique(speaker_ids, return_counts=True)
    count_by_speaker = {str(s): int(c) for s, c in zip(speakers, counts)}
    missing = sorted(set(count_by_speaker) - set(genders))
    if missing:
        raise ValueError(f"Speakers without gender metadata: {missing}.")

    rng = np.random.default_rng(seed)
    val_speakers: list[str] = []
    for gender in sorted({genders[s] for s in count_by_speaker}):
        group = sorted(s for s in count_by_speaker if genders[s] == gender)
        eligible = [s for s in group if count_by_speaker[s] >= min_val_samples]
        n_val = int(round(val_fraction * len(group)))
        if n_val < 2 or n_val > len(eligible):
            raise ValueError(
                f"Gender {gender!r}: {n_val} validation speakers requested, "
                f"{len(eligible)} eligible; at least 2 are required."
            )
        val_speakers.extend(str(s) for s in rng.permutation(eligible)[:n_val])

    train_speakers = sorted(set(count_by_speaker) - set(val_speakers))
    if not train_speakers:
        raise ValueError("No training speakers remain.")
    return SpeakerSplit(tuple(train_speakers), tuple(sorted(val_speakers)))


def split_rows(speaker_ids: np.ndarray, split: SpeakerSplit) -> tuple[np.ndarray, np.ndarray]:
    """Return (train rows, validation rows), refusing any shared speaker."""
    shared = set(split.train_speakers) & set(split.val_speakers)
    if shared:
        raise ValueError(f"Speaker leakage between train and validation: {sorted(shared)}.")
    train_rows = np.flatnonzero(np.isin(speaker_ids, split.train_speakers))
    val_rows = np.flatnonzero(np.isin(speaker_ids, split.val_speakers))
    if train_rows.size + val_rows.size != speaker_ids.size:
        raise ValueError("Some rows belong to neither side of the split.")
    return train_rows, val_rows


def contiguous_targets(class_index: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    """Map supplied class indices to 0..K-1 for the classifier, returning the mapping.

    A subset of speakers leaves gaps in the supplied indices. The supplied
    indices are not modified, and the mapping is stored with each checkpoint.
    """
    supplied = sorted(int(value) for value in np.unique(class_index))
    mapping = {value: target for target, value in enumerate(supplied)}
    return np.array([mapping[int(value)] for value in class_index], dtype=np.int64), mapping


def build_local_pairs(
    speaker_ids: np.ndarray,
    genders: dict[str, str],
    seed: int,
    same_gender_negatives: bool,
) -> LocalPairs:
    """Build one matching and one non-matching pair for each voice row.

    The matching face is a random row of the same speaker, which can be the
    voice's own row. The non-matching face comes from a different speaker, of the
    same gender when `same_gender_negatives` is set.
    """
    rng = np.random.default_rng(seed)
    rows_by_speaker = {
        str(speaker): np.flatnonzero(speaker_ids == speaker) for speaker in np.unique(speaker_ids)
    }
    speakers = sorted(rows_by_speaker)
    voice_rows, face_rows, labels = [], [], []
    for row, speaker in enumerate(speaker_ids):
        speaker = str(speaker)
        candidates = [
            other for other in speakers
            if other != speaker and (not same_gender_negatives or genders[other] == genders[speaker])
        ]
        if not candidates:
            raise ValueError(f"No negative speaker is available for {speaker}.")
        negative_speaker = candidates[int(rng.integers(len(candidates)))]
        voice_rows += [row, row]
        face_rows += [int(rng.choice(rows_by_speaker[speaker])), int(rng.choice(rows_by_speaker[negative_speaker]))]
        labels += [1, 0]
    return LocalPairs(np.array(voice_rows), np.array(face_rows), np.array(labels))
