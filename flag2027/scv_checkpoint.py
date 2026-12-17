"""Checkpoints for SCV: everything needed to resume bit-for-bit or to score.

A checkpoint is a plain dict that `torch.load(..., weights_only=True)` accepts: tensors,
numbers, strings, lists, tuples and dicts only. Contents:

    format, epoch, config, class_mapping, train_speakers, val_speakers, gender_codes
    model, optimizer, scheduler, sampler          (state dicts)
    rng: python, numpy, torch_cpu, torch_cuda     (global random states)
    val_metrics                                   (this epoch's validation results)
    history                                       (all epochs' metrics so far)
    best: epoch, windowed_selection_eer_percent, selection_window, selection_rule
    since_improved, versions, saved_utc

Writes go through a temporary file and `os.replace`, so an interrupted save leaves the
previous file intact. The trainer refuses to start in a directory that already holds a
checkpoint unless it is resuming, so existing runs cannot be overwritten.
"""

from __future__ import annotations

import datetime as _dt
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

CHECKPOINT_FORMAT = "scv-1"
SELECTION_RULE = ("min over epochs of the trailing mean (selection_window epochs) of the mean local "
                  "validation EER over standard and gender-constrained English, speaker-disjoint")


class CheckpointMismatchError(ValueError):
    """A checkpoint does not belong to this configuration or split."""


def capture_rng_state() -> dict:
    """Python, NumPy (legacy global), torch CPU and all CUDA generator states."""
    version, internal, gauss = random.getstate()
    name, key, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": {"version": int(version), "state": list(internal), "gauss": gauss},
        "numpy": {"name": str(name), "key": torch.from_numpy(key.astype(np.int64)), "pos": int(pos),
                  "has_gauss": int(has_gauss), "cached_gaussian": float(cached)},
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict) -> None:
    py = state["python"]
    random.setstate((py["version"], tuple(py["state"]), py["gauss"]))
    npy = state["numpy"]
    np.random.set_state((npy["name"], npy["key"].cpu().numpy().astype(np.uint32), npy["pos"],
                         npy["has_gauss"], npy["cached_gaussian"]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    cuda = state["torch_cuda"]
    if cuda and torch.cuda.is_available():
        if len(cuda) != torch.cuda.device_count():
            raise CheckpointMismatchError(
                f"Checkpoint has {len(cuda)} CUDA RNG states; this machine has {torch.cuda.device_count()} devices.")
        torch.cuda.set_rng_state_all([s.cpu() for s in cuda])


def _plain(value):
    """Recursively turn numpy scalars (values or keys) into Python ones, for weights_only loading."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {_plain(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_plain(v) for v in value)
    return value


def build_checkpoint(*, model, optimizer, scheduler, sampler, config, data, epoch: int, val_metrics: dict,
                     history: list[dict], best: dict, since_improved: int) -> dict:
    return {
        "format": CHECKPOINT_FORMAT,
        "epoch": int(epoch),
        "config": config.to_dict(),
        "class_mapping": {int(k): int(v) for k, v in data.class_mapping.items()},
        "train_speakers": [str(s) for s in data.train_speakers],
        "val_speakers": [str(s) for s in data.val_speakers],
        "gender_codes": {str(k): int(v) for k, v in data.gender_codes.items()},
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "sampler": sampler.state_dict(),
        "rng": capture_rng_state(),
        "val_metrics": _plain(dict(val_metrics)),
        "history": _plain([dict(h) for h in history]),
        "best": _plain({**best, "selection_rule": SELECTION_RULE}),
        "since_improved": int(since_improved),
        # str(): torch.__version__ is a TorchVersion, which weights_only loading rejects.
        "versions": {"python": sys.version.split()[0], "torch": str(torch.__version__), "numpy": str(np.__version__),
                     "cuda": None if torch.version.cuda is None else str(torch.version.cuda)},
        "saved_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }


def save_checkpoint(path: Path, state: dict) -> None:
    """Atomic write: a temporary sibling file, then os.replace."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> dict:
    state = torch.load(Path(path), map_location=device, weights_only=True)
    if not isinstance(state, dict) or state.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointMismatchError(f"{path} is not an {CHECKPOINT_FORMAT} checkpoint.")
    return state


def check_compatible(state: dict, config, data) -> None:
    """Refuse to resume from a checkpoint of another configuration or speaker split."""
    from .scv_config import SCVConfig

    if SCVConfig.from_dict(state["config"]) != config:
        raise CheckpointMismatchError("The checkpoint was created with a different configuration.")
    if state["train_speakers"] != list(data.train_speakers) or state["val_speakers"] != list(data.val_speakers):
        raise CheckpointMismatchError("The checkpoint was created with a different speaker split.")
    if {int(k): int(v) for k, v in state["class_mapping"].items()} != dict(data.class_mapping):
        raise CheckpointMismatchError("The checkpoint's class mapping differs.")


def restore_training_state(state: dict, *, model, optimizer=None, scheduler=None, sampler=None,
                           restore_rng: bool = True) -> None:
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
    if sampler is not None:
        sampler.load_state_dict(state["sampler"])
    if restore_rng:
        restore_rng_state(state["rng"])
