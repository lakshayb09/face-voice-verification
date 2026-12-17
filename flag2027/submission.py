"""Strict checks for submission score files. No labels are read or derived here.

The format is one `<key> <score>` line per pair, with one space, LF line endings
and the same order as the official pair list. It is stricter than the challenge
documents require, so that a file passing here cannot fail on a format detail.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .evaluation import ScoreFileError

_NUMBER = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def format_score_lines(keys: Sequence[str], scores: np.ndarray) -> str:
    """Render scores with six decimals, as in the evaluation plan's example."""
    if len(keys) != len(scores):
        raise ScoreFileError(f"{len(keys)} keys but {len(scores)} scores.")
    if not np.all(np.isfinite(scores)):
        raise ScoreFileError("Scores contain NaN or Inf.")
    return "".join(f"{key} {float(score):.6f}\n" for key, score in zip(keys, scores))


def parse_score_bytes(data: bytes, expected_keys: Sequence[str], name: str) -> np.ndarray:
    """Validate raw file bytes against a pair list and return scores in file order."""
    if len(set(expected_keys)) != len(expected_keys):
        raise ScoreFileError(f"{name}: the pair list has duplicate keys.")
    if data.startswith(b"\xef\xbb\xbf"):
        raise ScoreFileError(f"{name}: file starts with a byte order mark.")
    if b"\r" in data:
        raise ScoreFileError(f"{name}: file has CR line endings.")
    if not data.endswith(b"\n"):
        raise ScoreFileError(f"{name}: file is empty or lacks a final newline.")
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as error:
        raise ScoreFileError(f"{name}: file is not ASCII.") from error

    keys: list[str] = []
    scores: list[float] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        fields = line.split(" ")
        if len(fields) != 2 or not fields[0]:
            raise ScoreFileError(f"{name}:{number}: expected '<key> <score>' with one space.")
        if not _NUMBER.fullmatch(fields[1]):
            raise ScoreFileError(f"{name}:{number}: score {fields[1]!r} is not a plain number.")
        score = float(fields[1])
        if not math.isfinite(score):
            raise ScoreFileError(f"{name}:{number}: score is not finite.")
        keys.append(fields[0])
        scores.append(score)

    if len(set(keys)) != len(keys):
        raise ScoreFileError(f"{name}: {len(keys) - len(set(keys))} duplicate keys.")
    missing = set(expected_keys) - set(keys)
    extra = set(keys) - set(expected_keys)
    if missing or extra:
        raise ScoreFileError(f"{name}: {len(missing)} keys missing, {len(extra)} unexpected.")
    if keys != list(expected_keys):
        raise ScoreFileError(f"{name}: keys are not in pair-list order.")
    return np.array(scores, dtype=np.float64)


def score_distribution(scores: np.ndarray) -> dict:
    """Summarise a score file. This describes scores only and measures no accuracy."""
    p1, p25, median, p75, p99 = np.percentile(scores, [1, 25, 50, 75, 99])
    unique = int(np.unique(scores).size)
    return {
        "n": int(scores.size),
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        "min": float(scores.min()),
        "p01": float(p1),
        "p25": float(p25),
        "median": float(median),
        "p75": float(p75),
        "p99": float(p99),
        "max": float(scores.max()),
        "unique_values": unique,
        "rows_tied_with_an_earlier_row": int(scores.size) - unique,
    }
