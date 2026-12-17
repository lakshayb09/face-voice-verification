"""Dataset locations. The root is always supplied; nothing is hardcoded."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .protocol import Condition

DATA_ROOT_ENV = "FLAG2027_DATA_ROOT"


def resolve_data_root(cli_value: str | None = None) -> Path:
    """Return the dataset root from the CLI value or FLAG2027_DATA_ROOT."""
    value = cli_value or os.environ.get(DATA_ROOT_ENV)
    if not value:
        raise ValueError(f"Dataset root not set: pass --data-root or set {DATA_ROOT_ENV}.")
    root = Path(value)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root is not a directory: {root}")
    return root


@dataclass(frozen=True)
class DatasetPaths:
    root: Path

    @property
    def train_list(self) -> Path:
        return self.root / "train_set" / "train_set" / "train_English.txt"

    @property
    def train_media_root(self) -> Path:
        return self.root / "train_set" / "train_set"

    @property
    def train_faces(self) -> Path:
        return self.root / "train_set" / "features" / "faces" / "train_English_faces.csv"

    @property
    def train_voices(self) -> Path:
        return self.root / "train_set" / "features" / "voices" / "train_English_voices.csv"

    @property
    def gender_metadata(self) -> Path:
        return self.root / "meta_file_train_set.csv"

    def pair_list(self, condition: Condition) -> Path:
        return self.root / "dev_set" / condition.track / f"{condition.language}_test.txt"

    def pair_media_root(self, condition: Condition) -> Path:
        return self.root / "dev_set" / condition.track

    def pair_faces(self, condition: Condition) -> Path:
        return (self.root / "dev_set" / condition.track / "features"
                / f"{condition.language}_test_faces.csv")

    def pair_voices(self, condition: Condition) -> Path:
        return (self.root / "dev_set" / condition.track / "features"
                / f"{condition.language}_test_voices.csv")
