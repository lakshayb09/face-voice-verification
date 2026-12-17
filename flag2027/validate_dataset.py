"""Validate the supplied dataset and print a JSON report. Read-only on the dataset.

Usage: python -m flag2027.validate_dataset --data-root D:\\FLAG2027 --report reports/dataset_validation.json

--verify-row-contract additionally hashes every listed media file by streaming it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .data import read_feature_csv, read_gender_metadata, read_pair_list, read_train_list, split_label_column
from .paths import DatasetPaths, resolve_data_root
from .protocol import CONDITIONS, FACE_DIM, NUM_TRAIN_IDENTITIES, VOICE_DIM
from .validation import (
    ERROR,
    WARNING,
    Report,
    check_matrix,
    check_media_exist,
    check_pair_list,
    check_training_labels,
    check_training_list,
    cross_identity_duplicate_stats,
    duplicate_row_stats,
    hash_file,
    matrix_stats,
    row_contract_stats,
)


def _row_contract(report: Report, name: str, values: np.ndarray, root: Path, relative_paths: list[str]) -> dict:
    stats = row_contract_stats(values, [hash_file(root / path) for path in relative_paths])
    if stats["differing_rows_unexplained"]:
        report.add(ERROR, "row_contract",
                   f"{name}: duplicate features and duplicate files differ on "
                   f"{stats['differing_rows_unexplained']} rows.")
    if stats["differing_rows_near_identical_to_same_file"]:
        report.add(WARNING, "row_contract",
                   f"{name}: {stats['differing_rows_near_identical_to_same_file']} rows embed "
                   "byte-identical files slightly differently.")
    return stats


def validate(paths: DatasetPaths, check_media: bool = True, verify_row_contract: bool = False) -> dict:
    report = Report()
    result: dict = {"train": {}, "dev": {}}

    records = read_train_list(paths.train_list)
    genders = read_gender_metadata(paths.gender_metadata)
    train = result["train"]
    train["list"] = check_training_list(report, records, genders, NUM_TRAIN_IDENTITIES)
    speakers, counts = np.unique([record.speaker_id for record in records], return_counts=True)
    train["samples_per_identity"] = {str(s): int(c) for s, c in zip(speakers, counts)}

    face, face_labels = split_label_column(
        read_feature_csv(paths.train_faces, FACE_DIM + 1), paths.train_faces)
    voice, voice_labels = split_label_column(
        read_feature_csv(paths.train_voices, VOICE_DIM + 1), paths.train_voices)
    list_labels = np.array([record.class_index for record in records], dtype=np.int64)
    speaker_ids = np.array([record.speaker_id for record in records])
    train["label_alignment"] = check_training_labels(report, list_labels, face_labels, voice_labels)
    train["face"] = matrix_stats(face)
    train["voice"] = matrix_stats(voice)
    train["face_cross_speaker_duplicates"] = cross_identity_duplicate_stats(face, speaker_ids)
    train["voice_cross_speaker_duplicates"] = cross_identity_duplicate_stats(voice, speaker_ids)
    train["joint_face_voice_duplicates"] = duplicate_row_stats(np.hstack([face, voice]))
    check_matrix(report, "train face", train["face"], FACE_DIM, len(records))
    check_matrix(report, "train voice", train["voice"], VOICE_DIM, len(records))
    if check_media:
        train["media"] = check_media_exist(
            report, "train media", paths.train_media_root,
            [r.voice_path for r in records] + [r.face_path for r in records])
    if verify_row_contract:
        train["row_contract"] = {
            "voice": _row_contract(report, "train voice", voice, paths.train_media_root,
                                   [r.voice_path for r in records]),
            "face": _row_contract(report, "train face", face, paths.train_media_root,
                                  [r.face_path for r in records]),
        }
    del face, voice

    for condition in CONDITIONS:
        pairs = read_pair_list(paths.pair_list(condition))
        face = read_feature_csv(paths.pair_faces(condition), FACE_DIM)
        voice = read_feature_csv(paths.pair_voices(condition), VOICE_DIM)
        entry = {"pair_list": check_pair_list(report, condition.key, pairs)}
        entry["face"] = matrix_stats(face)
        entry["voice"] = matrix_stats(voice)
        check_matrix(report, f"{condition.key} face", entry["face"], FACE_DIM, len(pairs))
        check_matrix(report, f"{condition.key} voice", entry["voice"], VOICE_DIM, len(pairs))
        media_root = paths.pair_media_root(condition)
        if check_media:
            entry["media"] = check_media_exist(
                report, f"{condition.key} media", media_root,
                [p.voice_path for p in pairs] + [p.face_path for p in pairs])
        if verify_row_contract:
            entry["row_contract"] = {
                "voice": _row_contract(report, f"{condition.key} voice", voice, media_root,
                                       [p.voice_path for p in pairs]),
                "face": _row_contract(report, f"{condition.key} face", face, media_root,
                                      [p.face_path for p in pairs]),
            }
        result["dev"][condition.key] = entry
        del face, voice

    result["issues"] = report.issues
    result["n_errors"] = report.n_errors
    result["n_warnings"] = report.n_warnings
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", help="Dataset root; defaults to FLAG2027_DATA_ROOT.")
    parser.add_argument("--report", type=Path, help="Optional path for the JSON report.")
    parser.add_argument("--skip-media", action="store_true", help="Skip media existence checks.")
    parser.add_argument("--verify-row-contract", action="store_true",
                        help="Hash listed media and compare its duplicates with feature duplicates.")
    args = parser.parse_args(argv)

    result = validate(DatasetPaths(resolve_data_root(args.data_root)),
                      not args.skip_media, args.verify_row_contract)
    text = json.dumps(result, indent=2)
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    return 1 if result["n_errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
