"""Training loop for SCV-lite. NOT RUN ON FLAG DATA WITHOUT EXPLICIT APPROVAL.

    python -m flag2027.scv_train --data-root D:\\FLAG2027 --output-dir runs/scv_lite/<name> \
        [--config-json path/to/overrides.json] [--device cuda] [--resume]

Reads only the English training list and its features, splits speakers into disjoint train
and validation sets, and selects checkpoints on local validation pairs only. Development and
evaluation lists are never loaded here.

Outputs in --output-dir (which must not already contain last.pt unless --resume):
    config.json, metrics.jsonl, last.pt, best.pt, run_info.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .scv import SCVModel, scv_loss
from .scv_checkpoint import (
    build_checkpoint,
    check_compatible,
    load_checkpoint,
    restore_training_state,
    save_checkpoint,
)
from .scv_config import SCVConfig
from .scv_data import SCVData, validate_scv, windowed_selection
from .scv_sampling import MIXED, GenderBalancedPKSampler, negative_gender_counts

LAST_CHECKPOINT = "last.pt"
BEST_CHECKPOINT = "best.pt"
METRICS_FILE = "metrics.jsonl"
RUN_INFO_FILE = "run_info.json"

# Parameters excluded from weight decay: scale-like or normalisation parameters, biases, proxies.
_NO_DECAY_SUFFIXES = ("bias", "norm.weight", "log_inv_temperature", "prototypes")


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(config: SCVConfig, data: SCVData | None, n_classes: int, device: torch.device) -> SCVModel:
    """Seeded initialisation; preprocessing is fitted on `data.train_*` (training rows only) if given."""
    set_global_seed(config.seed)
    model = SCVModel(config, n_classes)
    if data is not None:
        model.fit_preprocessing(data.train_face, data.train_voice)
    return model.to(device)


def parameter_groups(model: SCVModel, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if name.endswith(_NO_DECAY_SUFFIXES) else decay).append(parameter)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def build_optimizer(model: SCVModel, config: SCVConfig) -> torch.optim.AdamW:
    return torch.optim.AdamW(parameter_groups(model, config.weight_decay), lr=config.learning_rate)


def lr_factor(epoch_index: int, config: SCVConfig) -> float:
    """Multiplier for epoch `epoch_index` (0-based): linear warm-up, then cosine to min_lr_ratio."""
    if epoch_index < config.warmup_epochs:
        return (epoch_index + 1) / (config.warmup_epochs + 1)
    span = max(1, config.max_epochs - config.warmup_epochs)
    progress = min(1.0, (epoch_index - config.warmup_epochs) / span)
    return config.min_lr_ratio + (1 - config.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def build_scheduler(optimizer, config: SCVConfig) -> torch.optim.lr_scheduler.LambdaLR:
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: lr_factor(e, config))


def build_sampler(data: SCVData, config: SCVConfig) -> GenderBalancedPKSampler:
    return GenderBalancedPKSampler(data.train_targets.numpy(), data.train_genders.numpy(),
                                   config.identities_per_batch, config.samples_per_identity,
                                   config.same_gender_batch_fraction, config.sampler_seed)


def train_one_epoch(model: SCVModel, optimizer, sampler: GenderBalancedPKSampler, data: SCVData,
                    config: SCVConfig, device: torch.device) -> dict:
    model.train()
    totals: dict[str, float] = {}
    same_neg = all_neg = single = 0
    batches = sampler.epoch()
    for batch in batches:
        rows = torch.from_numpy(batch.rows)
        targets = data.train_targets[rows].to(device)
        loss, stats = scv_loss(model, data.train_face[rows].to(device), data.train_voice[rows].to(device),
                               targets, config)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        s, a = negative_gender_counts(data.train_targets.numpy(), data.train_genders.numpy(), batch.rows)
        same_neg, all_neg, single = same_neg + s, all_neg + a, single + (batch.gender != MIXED)
        for name, value in stats.items():
            totals[name] = totals.get(name, 0.0) + value
    out = {f"train_{k}": v / len(batches) for k, v in totals.items()}
    out["train_same_gender_negative_fraction"] = same_neg / all_neg if all_neg else 0.0
    out["train_single_gender_batch_fraction"] = single / len(batches)
    out["lr"] = optimizer.param_groups[0]["lr"]
    return out


def run_scv_training(data: SCVData, config: SCVConfig, output_dir: Path, device: torch.device,
                     resume: bool = False, stop_after_epoch: int | None = None) -> dict:
    """Train until max_epochs or early stopping. `stop_after_epoch` ends the process after that
    epoch's checkpoint without changing the schedule (an orderly interruption; resume continues)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = output_dir / LAST_CHECKPOINT, output_dir / BEST_CHECKPOINT
    if not resume and (last_path.exists() or best_path.exists()):
        raise FileExistsError(f"{output_dir} already holds a checkpoint: use a new directory or --resume.")
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = build_model(config, data, len(data.class_mapping), device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    sampler = build_sampler(data, config)
    history: list[dict] = []
    best = {"epoch": 0, "windowed_selection_eer_percent": float("inf"), "selection_window": config.selection_window}
    since_improved, start_epoch = 0, 1

    if resume:
        state = load_checkpoint(last_path, device)
        check_compatible(state, config, data)
        restore_training_state(state, model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler)
        history, best, since_improved = state["history"], dict(state["best"]), state["since_improved"]
        best.pop("selection_rule", None)
        start_epoch = state["epoch"] + 1
    else:
        (output_dir / "config.json").write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")

    stopped_early = since_improved >= config.patience
    for epoch in range(start_epoch, config.max_epochs + 1):
        if stopped_early or (stop_after_epoch is not None and epoch > stop_after_epoch):
            break
        metrics = {"epoch": epoch, **train_one_epoch(model, optimizer, sampler, data, config, device)}
        scheduler.step()
        val = validate_scv(model, data, config, device)
        metrics.update(val)
        windowed = windowed_selection([h["selection_eer_percent"] for h in history] + [val["selection_eer_percent"]],
                                      config.selection_window)
        metrics["windowed_selection_eer_percent"] = windowed
        improved = windowed is not None and windowed < best["windowed_selection_eer_percent"] - config.min_delta_percent
        if improved:
            best = {"epoch": epoch, "windowed_selection_eer_percent": windowed,
                    "selection_window": config.selection_window}
            since_improved = 0
        elif windowed is not None:
            since_improved += 1
        history.append(metrics)
        state = build_checkpoint(model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler,
                                 config=config, data=data, epoch=epoch, val_metrics=val, history=history,
                                 best=best, since_improved=since_improved)
        save_checkpoint(last_path, state)
        if improved:
            save_checkpoint(best_path, state)
        with open(output_dir / METRICS_FILE, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics) + "\n")
        stopped_early = since_improved >= config.patience
        print(f"epoch {epoch}/{config.max_epochs} loss {metrics.get('train_loss', float('nan')):.4f} "
              f"std_en {val['local_standard_english_eer_percent']:.2f} "
              f"gender_en {val['local_gender_english_eer_percent']:.2f} "
              f"win {windowed if windowed is not None else float('nan'):.2f} "
              f"best {best['windowed_selection_eer_percent']:.2f}@{best['epoch']} tau {model.temperature:.3f}",
              file=sys.stderr, flush=True)

    info = {"device": str(device), "torch_version": torch.__version__, "resumed": resume,
            "runtime_seconds": time.perf_counter() - started,
            "cross_split_duplicate_face_rows": data.cross_split_duplicate_face_rows,
            "cross_split_duplicate_voice_rows": data.cross_split_duplicate_voice_rows}
    if device.type == "cuda":
        info["peak_vram_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    (output_dir / RUN_INFO_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return {"last_epoch": history[-1]["epoch"] if history else start_epoch - 1, "best": best,
            "stopped_early": stopped_early}


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - real-data entry point
    from .config import resolve_device
    from .data import load_training_set, read_gender_metadata
    from .paths import DatasetPaths, resolve_data_root
    from .scv_data import prepare_scv_data

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config-json", type=Path, help="JSON object of SCVConfig overrides.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    overrides = json.loads(args.config_json.read_text(encoding="utf-8")) if args.config_json else {}
    config = SCVConfig.from_dict(overrides)
    paths = DatasetPaths(resolve_data_root(args.data_root))
    training = load_training_set(paths, config.face_dim, config.voice_dim)
    data = prepare_scv_data(training, read_gender_metadata(paths.gender_metadata), config)
    print(json.dumps(run_scv_training(data, config, args.output_dir, resolve_device(args.device), args.resume),
                     indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
