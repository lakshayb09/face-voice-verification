"""Readers for the supplied lists and pre-extracted feature CSVs.

Only text lists and feature CSVs are read here. Raw audio and images are never
opened. Pair lists carry no labels, and this module never derives any: a pair
list row exposes only its key and media paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import DatasetPaths
from .protocol import FACE_DIM, VOICE_DIM, Condition


class DataValidationError(ValueError):
    """The supplied files break a requirement that downstream code relies on."""


@dataclass(frozen=True)
class PairRecord:
    """One line of an official pair list. Deliberately has no label field."""

    key: str
    voice_path: str
    face_path: str


@dataclass(frozen=True)
class TrainRecord:
    """One line of train_English.txt."""

    key: str
    flag: str
    voice_path: str
    face_path: str
    speaker_id: str
    class_index: int


@dataclass(frozen=True)
class TrainingSet:
    """Row-aligned training features; `class_index` is the supplied mapping."""

    face: np.ndarray
    voice: np.ndarray
    class_index: np.ndarray
    speaker_ids: np.ndarray
    keys: tuple[str, ...]


@dataclass(frozen=True)
class PairFeatures:
    """Features for an official pair list, in pair-list line order. No labels."""

    condition: Condition
    keys: tuple[str, ...]
    face: np.ndarray
    voice: np.ndarray


def _read_fields(path: Path, n_fields: int) -> list[list[str]]:
    rows = []
    with open(path, encoding="utf-8", newline=None) as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != n_fields:
                raise DataValidationError(
                    f"{path}:{number}: expected {n_fields} fields, found {len(fields)}."
                )
            rows.append(fields)
    return rows


def read_pair_list(path: Path) -> list[PairRecord]:
    """Read `<key> <voice path> <face path>`. A line with more fields is rejected."""
    return [PairRecord(*fields) for fields in _read_fields(path, 3)]


def read_train_list(path: Path) -> list[TrainRecord]:
    """Read `<key> <flag> <voice path> <face path> <speaker id> <class index>`."""
    records = []
    for key, flag, voice, face, speaker, index in _read_fields(path, 6):
        records.append(TrainRecord(key, flag, voice, face, speaker, int(index)))
    return records


def read_gender_metadata(path: Path) -> dict[str, str]:
    """Read `<speaker id>,<f|m>` lines; duplicate or unknown entries are errors."""
    genders: dict[str, str] = {}
    with open(path, encoding="utf-8", newline=None) as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 2 or parts[1] not in ("f", "m"):
                raise DataValidationError(f"{path}:{number}: bad metadata line {line!r}.")
            if parts[0] in genders:
                raise DataValidationError(f"{path}:{number}: duplicate speaker {parts[0]}.")
            genders[parts[0]] = parts[1]
    return genders


def read_feature_csv(path: Path, expected_columns: int) -> np.ndarray:
    """Read a headerless numeric CSV as float64 and check its column count."""
    # A non-numeric cell raises here; a short row becomes NaN, which validation reports.
    frame = pd.read_csv(path, header=None, dtype=np.float64, skip_blank_lines=False)
    if frame.shape[1] != expected_columns:
        raise DataValidationError(
            f"{path}: expected {expected_columns} columns, found {frame.shape[1]}."
        )
    return frame.to_numpy()


def split_label_column(matrix: np.ndarray, path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Separate embedding columns from a final integer class-index column."""
    labels = matrix[:, -1]
    if not np.all(np.isfinite(labels)) or not np.all(labels == np.round(labels)):
        raise DataValidationError(f"{path}: last column is not an integer class index.")
    return matrix[:, :-1], labels.astype(np.int64)


def load_training_set(
    paths: DatasetPaths, face_dim: int = FACE_DIM, voice_dim: int = VOICE_DIM
) -> TrainingSet:
    """Load training features, refusing them unless all three sources agree row by row."""
    records = read_train_list(paths.train_list)
    face, face_labels = split_label_column(
        read_feature_csv(paths.train_faces, face_dim + 1), paths.train_faces)
    voice, voice_labels = split_label_column(
        read_feature_csv(paths.train_voices, voice_dim + 1), paths.train_voices)

    if not len(records) == len(face) == len(voice):
        raise DataValidationError(
            f"Row counts differ: list={len(records)} face={len(face)} voice={len(voice)}."
        )
    list_labels = np.array([record.class_index for record in records], dtype=np.int64)
    for name, labels in (("face", face_labels), ("voice", voice_labels)):
        n_bad = int(np.sum(labels != list_labels))
        if n_bad:
            raise DataValidationError(
                f"{name} CSV class index disagrees with the list on {n_bad} rows."
            )
    return TrainingSet(
        face=face.astype(np.float32),
        voice=voice.astype(np.float32),
        class_index=list_labels,
        speaker_ids=np.array([record.speaker_id for record in records]),
        keys=tuple(record.key for record in records),
    )


def load_pair_features(
    paths: DatasetPaths,
    condition: Condition,
    face_dim: int = FACE_DIM,
    voice_dim: int = VOICE_DIM,
) -> PairFeatures:
    """Load one official list's features, matched to its keys by line number.

    Line-number matching follows the "row i is line i" rule in the supplied
    feature extractors. The row maps that would prove it were not distributed.
    """
    records = read_pair_list(paths.pair_list(condition))
    face = read_feature_csv(paths.pair_faces(condition), face_dim)
    voice = read_feature_csv(paths.pair_voices(condition), voice_dim)
    if not len(records) == len(face) == len(voice):
        raise DataValidationError(
            f"{condition.key}: row counts differ: "
            f"list={len(records)} face={len(face)} voice={len(voice)}."
        )
    return PairFeatures(
        condition=condition,
        keys=tuple(record.key for record in records),
        face=face.astype(np.float32),
        voice=voice.astype(np.float32),
    )
