"""Dataset checks that report problems and statistics without changing any data.

Duplicate statistics are counts over one file. They are never linked back to
rows to guess who is in a pair, because that would be inferring identities.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np

from .data import PairRecord, TrainRecord

ERROR = "error"
WARNING = "warning"

# Largest allowed |norm - 1| for a matrix to be described as L2-normalized.
NORMALIZED_TOLERANCE = 1e-3

# Lowest cosine at which two embeddings of byte-identical files count as the same file.
SAME_FILE_MIN_COSINE = 0.99


@dataclass
class Report:
    """Accumulates findings. Errors mean the data should not be used as it is."""

    issues: list[dict] = field(default_factory=list)

    def add(self, severity: str, check: str, message: str) -> None:
        self.issues.append({"severity": severity, "check": check, "message": message})

    @property
    def n_errors(self) -> int:
        return sum(issue["severity"] == ERROR for issue in self.issues)

    @property
    def n_warnings(self) -> int:
        return sum(issue["severity"] == WARNING for issue in self.issues)


def _row_digests(values: np.ndarray) -> list[bytes]:
    return [hashlib.blake2b(row.tobytes(), digest_size=16).digest() for row in values]


def duplicate_row_stats(values: np.ndarray) -> dict:
    """Count rows that repeat an earlier row exactly."""
    # Adding 0.0 turns -0.0 into +0.0 so that equal values hash equally.
    counts = Counter(_row_digests(values + 0.0))
    return {
        "unique_rows": len(counts),
        "rows_repeating_an_earlier_row": len(values) - len(counts),
        "duplicate_groups": sum(count > 1 for count in counts.values()),
        "largest_duplicate_group": max(counts.values(), default=0),
    }


def cross_identity_duplicate_stats(values: np.ndarray, speaker_ids: np.ndarray) -> dict:
    """Count identical vectors assigned to more than one speaker (training data only)."""
    speakers_by_digest: dict[bytes, set[str]] = {}
    for digest, speaker in zip(_row_digests(values + 0.0), speaker_ids):
        speakers_by_digest.setdefault(digest, set()).add(str(speaker))
    shared = [speakers for speakers in speakers_by_digest.values() if len(speakers) > 1]
    return {
        "vectors_shared_across_speakers": len(shared),
        "speakers_involved": sorted(set().union(*shared)) if shared else [],
    }


def hash_file(path: Path, chunk_size: int = 1 << 20) -> bytes:
    """Hash a file by streaming it, so that media is not held in memory."""
    digest = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.digest()


def _first_occurrence_groups(items: list[bytes]) -> np.ndarray:
    first_seen: dict[bytes, int] = {}
    return np.array([first_seen.setdefault(item, index) for index, item in enumerate(items)])


def row_contract_stats(values: np.ndarray, file_digests: list[bytes]) -> dict:
    """Compare which feature rows are identical with which listed files are identical.

    If row i was extracted from line i, the two groupings match. This uses no
    labels and no model. It is evidence for row order among rows that have
    duplicates, and cannot detect a swap of two rows whose files are all unique.
    """
    if len(values) != len(file_digests):
        raise ValueError("Feature rows and file digests differ in length.")
    feature_groups = _first_occurrence_groups(_row_digests(values + 0.0))
    file_groups = _first_occurrence_groups(file_digests)
    differing = np.flatnonzero(feature_groups != file_groups)

    # Identical files can embed slightly differently (for example with batch
    # padding). Such a row is still aligned, unlike a row from another recording.
    near_identical = 0
    for row in differing:
        first = values[file_groups[row]].astype(np.float64)
        current = values[row].astype(np.float64)
        denominator = np.linalg.norm(first) * np.linalg.norm(current)
        if denominator > 0 and first @ current / denominator >= SAME_FILE_MIN_COSINE:
            near_identical += 1
    return {
        "rows": len(values),
        "rows_where_groupings_differ": int(differing.size),
        "differing_rows_near_identical_to_same_file": near_identical,
        "differing_rows_unexplained": int(differing.size) - near_identical,
        "rows_with_duplicate_feature": int(np.sum(feature_groups != np.arange(len(values)))),
        "rows_with_duplicate_file": int(np.sum(file_groups != np.arange(len(values)))),
    }


def classify_normalization(norms: np.ndarray, tolerance: float = NORMALIZED_TOLERANCE) -> str:
    """Return 'l2_normalized' only if every non-zero row has unit norm."""
    nonzero = norms[norms > 0]
    if nonzero.size == 0:
        return "all_zero"
    return "l2_normalized" if np.all(np.abs(nonzero - 1.0) <= tolerance) else "not_normalized"


def matrix_stats(values: np.ndarray) -> dict:
    """Summarise shape, validity, sparsity, scale and duplication of a matrix."""
    finite_rows = np.all(np.isfinite(values), axis=1)
    usable = values[finite_rows].astype(np.float64)
    norms = np.linalg.norm(usable, axis=1)
    zero_rows = norms == 0
    stats = {
        "n_rows": int(values.shape[0]),
        "dim": int(values.shape[1]),
        "rows_with_nan": int(np.any(np.isnan(values), axis=1).sum()),
        "rows_with_inf": int(np.any(np.isinf(values), axis=1).sum()),
        "zero_vector_rows": int(zero_rows.sum()),
        "normalization": classify_normalization(norms),
        **duplicate_row_stats(values),
    }
    if usable.size:
        dim_std = usable.std(axis=0)
        stats.update(
            norm_min=float(norms.min()),
            norm_median=float(np.median(norms)),
            norm_max=float(norms.max()),
            value_min=float(usable.min()),
            value_max=float(usable.max()),
            fraction_exact_zero=float((usable == 0).mean()),
            mean_of_dimension_means=float(usable.mean(axis=0).mean()),
            mean_dimension_std=float(dim_std.mean()),
            constant_dimensions=int((dim_std == 0).sum()),
        )
    return stats


def check_matrix(report: Report, name: str, stats: dict, expected_dim: int, expected_rows: int) -> None:
    """Turn matrix statistics into findings."""
    if stats["dim"] != expected_dim:
        report.add(ERROR, "dimension", f"{name}: dim {stats['dim']}, expected {expected_dim}.")
    if stats["n_rows"] != expected_rows:
        report.add(ERROR, "row_count", f"{name}: {stats['n_rows']} rows, expected {expected_rows}.")
    if stats["rows_with_nan"]:
        report.add(ERROR, "nan", f"{name}: {stats['rows_with_nan']} rows contain NaN.")
    if stats["rows_with_inf"]:
        report.add(ERROR, "inf", f"{name}: {stats['rows_with_inf']} rows contain Inf.")
    if stats["zero_vector_rows"]:
        report.add(WARNING, "zero_vector",
                   f"{name}: {stats['zero_vector_rows']} zero vectors "
                   "(the extractors write these for media that failed to load).")
    if stats["rows_repeating_an_earlier_row"]:
        report.add(WARNING, "duplicates",
                   f"{name}: {stats['rows_repeating_an_earlier_row']} rows repeat an earlier row.")


def check_unique_keys(report: Report, name: str, keys: list[str]) -> None:
    n_duplicates = len(keys) - len(set(keys))
    if n_duplicates:
        report.add(ERROR, "unique_keys", f"{name}: {n_duplicates} duplicate keys.")


def check_pair_list(report: Report, name: str, records: list[PairRecord]) -> dict:
    """Check keys and that voice, face and line number refer to the same row."""
    check_unique_keys(report, name, [record.key for record in records])
    stem_mismatch = 0
    not_line_numbered = 0
    for line_index, record in enumerate(records):
        voice_stem = PurePosixPath(record.voice_path).stem
        face_stem = PurePosixPath(record.face_path).stem
        stem_mismatch += voice_stem != face_stem
        not_line_numbered += not (voice_stem.isdigit() and int(voice_stem) == line_index)
    if stem_mismatch:
        report.add(ERROR, "pair_paths", f"{name}: {stem_mismatch} lines pair different file numbers.")
    if not_line_numbered:
        report.add(WARNING, "pair_paths",
                   f"{name}: {not_line_numbered} file numbers differ from their line index.")
    return {
        "n_pairs": len(records),
        "unique_keys": len({record.key for record in records}),
        "lines_with_differing_voice_and_face_numbers": stem_mismatch,
        "lines_where_file_number_differs_from_line_index": not_line_numbered,
        "key_lengths": sorted({len(record.key) for record in records}),
    }


def check_media_exist(report: Report, name: str, root: Path, relative_paths: list[str]) -> dict:
    """Check that files exist using filesystem metadata only; contents are not read."""
    missing = [path for path in relative_paths if not (root / path).is_file()]
    if missing:
        report.add(ERROR, "media_exist", f"{name}: {len(missing)} files missing, e.g. {missing[0]}.")
    return {"checked": len(relative_paths), "missing": len(missing)}


_SPEAKER_IN_PATH = re.compile(r"(?:^|/)(id\d+)/")


def check_training_list(
    report: Report,
    records: list[TrainRecord],
    genders: dict[str, str],
    expected_identities: int,
) -> dict:
    """Check the identity mapping and the identity carried by each line's paths."""
    check_unique_keys(report, "train list", [record.key for record in records])

    speaker_to_class: dict[str, set[int]] = {}
    class_to_speaker: dict[int, set[str]] = {}
    path_mismatch = 0
    stem_mismatch = 0
    for record in records:
        speaker_to_class.setdefault(record.speaker_id, set()).add(record.class_index)
        class_to_speaker.setdefault(record.class_index, set()).add(record.speaker_id)
        voice_speaker = _SPEAKER_IN_PATH.search(record.voice_path)
        face_speaker = _SPEAKER_IN_PATH.search(record.face_path)
        if (voice_speaker is None or face_speaker is None
                or voice_speaker.group(1) != record.speaker_id
                or face_speaker.group(1) != record.speaker_id):
            path_mismatch += 1
        stem_mismatch += PurePosixPath(record.voice_path).stem != PurePosixPath(record.face_path).stem

    if path_mismatch:
        report.add(ERROR, "identity_alignment", f"{path_mismatch} lines have a path/speaker mismatch.")
    if stem_mismatch:
        report.add(ERROR, "identity_alignment", f"{stem_mismatch} lines pair different file numbers.")

    bad_speakers = [s for s, classes in speaker_to_class.items() if len(classes) != 1]
    bad_classes = [c for c, speakers in class_to_speaker.items() if len(speakers) != 1]
    if bad_speakers or bad_classes:
        report.add(ERROR, "identity_mapping",
                   f"Mapping is not one-to-one: {len(bad_speakers)} speakers, {len(bad_classes)} classes.")
    if len(speaker_to_class) != expected_identities:
        report.add(ERROR, "identity_count",
                   f"{len(speaker_to_class)} identities, expected {expected_identities}.")

    missing_gender = sorted(set(speaker_to_class) - set(genders))
    extra_gender = sorted(set(genders) - set(speaker_to_class))
    if missing_gender or extra_gender:
        report.add(ERROR, "gender_metadata",
                   f"Metadata differs from the list: missing {missing_gender}, extra {extra_gender}.")

    samples = Counter(record.speaker_id for record in records)
    gender_counts = Counter(genders[s] for s in speaker_to_class if s in genders)
    return {
        "n_rows": len(records),
        "n_identities": len(speaker_to_class),
        "class_index_min": min(class_to_speaker, default=None),
        "class_index_max": max(class_to_speaker, default=None),
        "flag_values": dict(Counter(record.flag for record in records)),
        "gender_identity_counts": dict(gender_counts),
        "samples_per_identity_min": min(samples.values(), default=0),
        "samples_per_identity_max": max(samples.values(), default=0),
        "lines_with_path_speaker_mismatch": path_mismatch,
        "lines_with_differing_voice_and_face_numbers": stem_mismatch,
    }


def check_training_labels(
    report: Report, list_labels: np.ndarray, face_labels: np.ndarray, voice_labels: np.ndarray
) -> dict:
    """Compare the class-index column of both CSVs with the list, row by row."""
    result = {}
    for name, labels in (("face", face_labels), ("voice", voice_labels)):
        if len(labels) != len(list_labels):
            report.add(ERROR, "label_alignment", f"{name} CSV has a different row count from the list.")
            result[f"{name}_rows_disagreeing_with_list"] = None
            continue
        n_bad = int(np.sum(labels != list_labels))
        if n_bad:
            report.add(ERROR, "label_alignment", f"{name} CSV disagrees with the list on {n_bad} rows.")
        result[f"{name}_rows_disagreeing_with_list"] = n_bad
    return result
