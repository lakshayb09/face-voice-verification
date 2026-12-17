"""Write official development score files from an existing checkpoint.

This generates predictions only. Official labels are hidden, so nothing here
measures accuracy. Official submissions use lower_is_match, and the argument stays
explicit: see docs/ARCHITECTURE.md.

    python -m flag2027.score_dev --data-root D:\\FLAG2027 --checkpoint runs/split_seed1_p100/best.pt \\
        --output-dir submissions/NAME --score-direction lower_is_match --direction-confirmation "SOURCE"

An existing output directory is refused, so earlier results cannot be overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .config import TrainConfig, resolve_device
from .data import load_pair_features
from .eer import HIGHER_IS_MATCH, LOWER_IS_MATCH
from .model import FOP, match_scores
from .paths import DatasetPaths, resolve_data_root
from .protocol import CONDITIONS
from .submission import format_score_lines, parse_score_bytes, score_distribution, sha256_file
from .train import _embeddings, _features, _git_output, build_model, load_checkpoint

MANIFEST_FILE = "score_manifest.json"
STATUS_UNCONFIRMED = "UNCONFIRMED"
STATUS_CONFIRMED = "CONFIRMED"
SCORE_DEFINITIONS = {
    HIGHER_IS_MATCH: "negative Euclidean distance between face and voice embeddings",
    LOWER_IS_MATCH: "Euclidean distance between face and voice embeddings",
}


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[FOP, TrainConfig, dict]:
    """Load a checkpoint into a model in evaluation mode."""
    state = load_checkpoint(checkpoint_path, device)
    config = TrainConfig.from_dict(state["config"])
    model = build_model(config, len(state["class_mapping"]), device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, config, state


def score_pairs(model: FOP, face: np.ndarray, voice: np.ndarray, normalization: str, score_direction: str,
                batch_size: int, device: torch.device) -> np.ndarray:
    """Return one score per row. Row i uses the face and voice embeddings of row i."""
    if score_direction not in SCORE_DEFINITIONS:
        raise ValueError(f"Unknown score_direction: {score_direction!r}.")
    model.eval()
    with torch.no_grad():
        face_out, voice_out = _embeddings(
            model, _features(face, normalization), _features(voice, normalization), batch_size, device)
    scores = match_scores(face_out, voice_out)
    if score_direction == LOWER_IS_MATCH:
        scores = -scores
    return scores.numpy().astype(np.float64)


def _code_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def generate(paths: DatasetPaths, checkpoint_path: Path, output_dir: Path, score_direction: str,
             device: torch.device, batch_size: int = 512, direction_confirmation: str | None = None) -> dict:
    """Score all four official lists, then write the files and a manifest."""
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} already exists: choose a new output directory.")
    model, config, state = load_model(checkpoint_path, device)

    # Everything is scored before anything is written, so a failure leaves no partial output.
    rendered = {}
    for condition in CONDITIONS:
        pairs = load_pair_features(paths, condition, config.face_dim, config.voice_dim)
        scores = score_pairs(model, pairs.face, pairs.voice, config.feature_normalization,
                             score_direction, batch_size, device)
        rendered[condition] = (pairs.keys, format_score_lines(pairs.keys, scores))

    conditions = {}
    output_dir.mkdir(parents=True)
    for condition, (keys, text) in rendered.items():
        path = output_dir / condition.submission_path
        path.parent.mkdir(exist_ok=True)
        with open(path, "x", encoding="ascii", newline="\n") as handle:
            handle.write(text)
        written = parse_score_bytes(path.read_bytes(), keys, condition.submission_path)
        conditions[condition.key] = {
            "display_name": condition.display_name,
            "score_file": condition.submission_path,
            "score_file_sha256": sha256_file(path),
            "n_pairs": len(keys),
            "pair_list": str(paths.pair_list(condition)),
            "pair_list_sha256": sha256_file(paths.pair_list(condition)),
            "face_features_sha256": sha256_file(paths.pair_faces(condition)),
            "voice_features_sha256": sha256_file(paths.pair_voices(condition)),
            "score_distribution": score_distribution(written),
        }

    status = _git_output("status", "--porcelain")
    manifest = {
        "score_direction": score_direction,
        "score_direction_status": STATUS_CONFIRMED if direction_confirmation else STATUS_UNCONFIRMED,
        "score_direction_confirmation": direction_confirmation,
        "score_direction_warning": None if direction_confirmation else (
            "UNCONFIRMED: the challenge documents and the supplied scorer disagree. "
            "See docs/ARCHITECTURE.md before relying on this file."),
        "score_definition": SCORE_DEFINITIONS[score_direction],
        "score_format": "<key> <score with 6 decimals>, one space, LF, pair-list order",
        "evaluation": "None. This holds predictions only; official labels are not available.",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_epoch": state["epoch"],
        "model_config": config.to_dict(),
        "batch_size": batch_size,
        "device": str(device),
        "torch_version": torch.__version__,
        "git_commit": _git_output("rev-parse", "HEAD"),
        "git_working_tree_dirty": None if status is None else bool(status),
        "flag2027_code_sha256": _code_digest(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "conditions": conditions,
    }
    with open(output_dir / MANIFEST_FILE, "x", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", help="Dataset root; defaults to FLAG2027_DATA_ROOT.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="An existing checkpoint file, read only.")
    parser.add_argument("--output-dir", type=Path, required=True, help="A new directory; it must not exist.")
    parser.add_argument("--score-direction", required=True, choices=[HIGHER_IS_MATCH, LOWER_IS_MATCH])
    parser.add_argument("--direction-confirmation",
                        help="Source that confirms the direction. Without it, the manifest says UNCONFIRMED.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N.")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")

    manifest = generate(DatasetPaths(resolve_data_root(args.data_root)), args.checkpoint, args.output_dir,
                        args.score_direction, resolve_device(args.device), args.batch_size,
                        args.direction_confirmation)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
