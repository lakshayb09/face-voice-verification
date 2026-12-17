"""Score face-voice pairs with a trained A1 checkpoint.

Row i of the face file is compared with row i of the voice file. The output is the
Euclidean distance between the tanh face and voice embeddings: LOWER = stronger match.

    python inference/predict_pairs.py --checkpoint runs/a1/split1_seed1/best.pt \\
        --faces faces.npy --voices voices.npy --output distances.csv

Inputs are feature files, not images or audio: faces N x 4096 (VGGFace fc7), voices N x 192
(ECAPA-TDNN), as .npy or header-less .csv, unnormalised, exactly as the dataset supplies them.
--synthetic checks the installation with random vectors; its distances mean nothing.

It adds no model code: it calls flag2027.score_dev.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch  # noqa: E402

from flag2027.eer import LOWER_IS_MATCH  # noqa: E402
from flag2027.score_dev import load_model, score_pairs  # noqa: E402


def read_matrix(path: Path, dim: int) -> np.ndarray:
    if path.suffix == ".npy":
        values = np.load(path, allow_pickle=False)
    else:
        values = np.loadtxt(path, delimiter=",", ndmin=2)
    values = np.atleast_2d(values).astype(np.float32)
    if values.shape[1] != dim:
        raise SystemExit(f"{path}: {values.shape[1]} columns, expected {dim}. "
                         "(The training CSVs carry an extra label column; remove it first.)")
    if not np.isfinite(values).all():
        raise SystemExit(f"{path}: contains NaN or Inf.")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--faces", type=Path)
    parser.add_argument("--voices", type=Path)
    parser.add_argument("--synthetic", action="store_true", help="Use random vectors, to test the installation only.")
    parser.add_argument("--threshold", type=float,
                        help="Optional decision threshold; distance below it is Match. The project fixed no "
                             "operating threshold, so you must choose and justify one.")
    parser.add_argument("--output", type=Path, help="CSV to write; printed if omitted.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, config, _ = load_model(args.checkpoint, device)
    if args.synthetic:
        rng = np.random.default_rng(0)
        faces = np.maximum(rng.normal(-2, 2, (4, config.face_dim)), 0).astype(np.float32)
        voices = rng.normal(0, 10, (4, config.voice_dim)).astype(np.float32)
        print("SYNTHETIC random vectors: these distances are meaningless.", file=sys.stderr)
    elif args.faces and args.voices:
        faces, voices = read_matrix(args.faces, config.face_dim), read_matrix(args.voices, config.voice_dim)
    else:
        parser.error("Give --faces and --voices, or --synthetic.")
    if len(faces) != len(voices):
        parser.error(f"{len(faces)} faces but {len(voices)} voices.")

    distances = score_pairs(model, faces, voices, config.feature_normalization, LOWER_IS_MATCH, 512, device)
    handle = open(args.output, "w", newline="", encoding="utf-8") if args.output else sys.stdout
    writer = csv.writer(handle)
    writer.writerow(["row", "distance"] + (["decision"] if args.threshold is not None else []))
    for row, distance in enumerate(distances):
        decision = [] if args.threshold is None else ["Match" if distance < args.threshold else "Non-Match"]
        writer.writerow([row, f"{distance:.6f}", *decision])
    if args.output:
        handle.close()


if __name__ == "__main__":
    main()
