"""Verify a finished training run's saved checkpoint against its own logs. Read-only.

    python -m flag2027.verify_checkpoint --data-root D:\\FLAG2027 --run-dir runs/a3/split1_seed1

A run's reported numbers must come from the epoch stored in `best.pt`, not from the lowest row
of `metrics.jsonl`: the training loop saves `best.pt` only when the mean EER improves by at least
`min_delta_percent`, so the two can differ (they did for two A2 runs). This reloads `best.pt`,
rebuilds the speaker split from the saved configuration, scores the validation pairs again, and
checks the result against the logged row for that epoch. Nothing is written and nothing is trained.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .config import TrainConfig, resolve_device
from .data import TrainingSet, load_training_set, read_gender_metadata
from .paths import DatasetPaths, resolve_data_root
from .protocol import FACE_DIM, VOICE_DIM
from .score_dev import load_model
from .train import BEST_CHECKPOINT, LAST_CHECKPOINT, METRICS_FILE, load_checkpoint, prepare, validate

EER_KEYS = ("local_standard_english_eer_percent", "local_gender_english_eer_percent", "selection_eer_percent")


def _check(checks: list, name: str, passed: bool, detail: str, required: bool = True) -> None:
    checks.append({"name": name, "passed": bool(passed), "required": required, "detail": detail})


def verify_run(training: TrainingSet, genders: dict[str, str], run_dir: Path, *, checkpoint: str = BEST_CHECKPOINT,
               tolerance: float = 1e-4, device: torch.device | None = None) -> dict:
    """Return {"passed", "checks", "reported"}. `passed` needs every required check to pass."""
    device = device or torch.device("cpu")
    run_dir = Path(run_dir)
    checks: list[dict] = []
    reported: dict = {}

    state = load_checkpoint(run_dir / checkpoint, device)
    config = TrainConfig.from_dict(state["config"])
    saved = TrainConfig.from_dict(json.loads((run_dir / "config.json").read_text(encoding="utf-8")))
    _check(checks, "config.json matches the checkpoint's configuration", saved == config, f"model_type={config.model_type}")

    model, _, _ = load_model(run_dir / checkpoint, device)
    finite = all(torch.isfinite(v).all().item() for v in model.state_dict().values() if v.is_floating_point())
    _check(checks, "checkpoint loads strictly and every weight is finite", finite, f"epoch {state['epoch']}")
    if hasattr(model, "is_fitted"):
        _check(checks, "preprocessing buffers are fitted", model.is_fitted, "self-contained checkpoint")

    prepared = prepare(training, genders, config)
    _check(checks, "training speakers equal the saved split", list(prepared.train_speakers) == state["train_speakers"], "")
    _check(checks, "validation speakers equal the saved split", list(prepared.val_speakers) == state["val_speakers"],
           f"{len(prepared.val_speakers)} validation speakers")
    _check(checks, "validation and training speakers are disjoint",
           not set(prepared.val_speakers) & set(prepared.train_speakers), "")
    _check(checks, "class mapping equals the saved one", prepared.class_mapping == state["class_mapping"], "")

    rows = [json.loads(line) for line in (run_dir / METRICS_FILE).read_text(encoding="utf-8").splitlines() if line]
    epochs = [row["epoch"] for row in rows]
    _check(checks, "metrics epochs run 1..N without gaps", epochs == list(range(1, len(epochs) + 1)), f"{len(epochs)} rows")
    at_checkpoint = [row for row in rows if row["epoch"] == state["epoch"]]
    _check(checks, "a metrics row exists for the checkpoint's epoch", len(at_checkpoint) == 1, f"epoch {state['epoch']}")
    if checkpoint == BEST_CHECKPOINT:
        _check(checks, "checkpoint epoch equals its recorded best epoch", state["epoch"] == state["best_epoch"],
               f"epoch {state['epoch']}, best_epoch {state['best_epoch']}")

    if at_checkpoint:
        logged = at_checkpoint[0]
        report = validate(model, prepared, config, device)
        worst = max(abs(report[key] - logged[key]) for key in EER_KEYS)
        _check(checks, f"recomputed validation EERs equal the logged row (tolerance {tolerance:g})", worst <= tolerance,
               f"largest difference {worst:.2e}")
        if checkpoint == BEST_CHECKPOINT:
            _check(checks, "checkpoint's stored best EER equals the logged selection EER",
                   abs(state["best_eer_percent"] - logged["selection_eer_percent"]) <= tolerance,
                   f"{state['best_eer_percent']:.4f} vs {logged['selection_eer_percent']:.4f}")
        reported = {"epoch": state["epoch"], "standard_english": report["local_standard_english_eer_percent"],
                    "gender_english": report["local_gender_english_eer_percent"],
                    "mean": report["selection_eer_percent"]}
        lowest = min(rows, key=lambda row: row["selection_eer_percent"])
        _check(checks, "lowest-EER row is the checkpoint's epoch (informational)", lowest["epoch"] == state["epoch"],
               f"lowest row is epoch {lowest['epoch']} (mean {lowest['selection_eer_percent']:.4f}); report from the "
               f"checkpoint epoch {state['epoch']}", required=False)

    last = run_dir / LAST_CHECKPOINT
    if last.exists():
        last_state = load_checkpoint(last, device)
        _check(checks, "last.pt epoch equals the last metrics row", bool(rows) and last_state["epoch"] == rows[-1]["epoch"],
               f"last.pt epoch {last_state['epoch']}")
    return {"passed": all(c["passed"] for c in checks if c["required"]), "checks": checks, "reported": reported}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", help="Dataset root; defaults to FLAG2027_DATA_ROOT.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", default=BEST_CHECKPOINT)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu", help="cpu by default, so that a verification never needs the GPU.")
    args = parser.parse_args(argv)
    paths = DatasetPaths(resolve_data_root(args.data_root))
    result = verify_run(load_training_set(paths, FACE_DIM, VOICE_DIM), read_gender_metadata(paths.gender_metadata),
                        args.run_dir, checkpoint=args.checkpoint, tolerance=args.tolerance,
                        device=resolve_device(args.device))
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
