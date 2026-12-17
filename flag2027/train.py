"""Train FOP on supplied features with speaker-disjoint validation.

Inspect the setup without training:
    python -m flag2027.train --data-root D:\\FLAG2027 --output-dir runs/baseline --dry-run

This module reads only the training split. It never loads the official
development or evaluation data, so those sets cannot influence model selection.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import TrainConfig, resolve_device
from .cosine_shared import A3Diagnostics, CosineSharedModel, train_one_epoch_cosine
from .cross_modal import CrossFOP
from .data import TrainingSet, load_training_set, read_gender_metadata
from .eer import HIGHER_IS_MATCH
from .evaluation import evaluate_local
from .model import FOP, init_weights, match_scores, orthogonal_projection_loss
from .pairwise import (
    interacting_pairwise_ranking_loss,
    pairwise_ranking_loss,
    same_gender_fraction,
    sample_negatives,
)
from .paths import DatasetPaths, resolve_data_root
from .splits import LocalPairs, build_local_pairs, contiguous_targets, speaker_disjoint_split, split_rows

LAST_CHECKPOINT = "last.pt"
BEST_CHECKPOINT = "best.pt"
METRICS_FILE = "metrics.jsonl"
RUN_INFO_FILE = "run_info.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class Prepared:
    """Everything derived from the data and config, before any training step."""

    train_face: torch.Tensor
    train_voice: torch.Tensor
    train_targets: torch.Tensor
    train_genders: torch.Tensor
    val_face: torch.Tensor
    val_voice: torch.Tensor
    local_pairs: dict[str, LocalPairs]
    class_mapping: dict[int, int]
    train_speakers: tuple[str, ...]
    val_speakers: tuple[str, ...]


def _features(values: np.ndarray, normalization: str) -> torch.Tensor:
    tensor = torch.from_numpy(values)
    return F.normalize(tensor, p=2, dim=1) if normalization == "l2" else tensor


def _train_gender_codes(targets: np.ndarray, speakers: np.ndarray, genders: dict[str, str]) -> torch.Tensor:
    """Return a gender code per row, refusing labels that are not one-to-one with speakers.

    Ranking negatives treat a different label as a different person, so this must hold.
    """
    pairs = set(zip(targets.tolist(), speakers.tolist()))
    if not len(pairs) == len(set(targets.tolist())) == len(set(speakers.tolist())):
        raise ValueError("Training class indices and speakers are not one-to-one.")
    codes = {gender: code for code, gender in enumerate(sorted(set(genders.values())))}
    return torch.tensor([codes[genders[str(speaker)]] for speaker in speakers], dtype=torch.long)


def prepare(training: TrainingSet, genders: dict[str, str], config: TrainConfig) -> Prepared:
    split = speaker_disjoint_split(
        training.speaker_ids, genders, config.val_fraction, config.split_seed,
        config.min_val_samples_per_speaker)
    train_rows, val_rows = split_rows(training.speaker_ids, split)
    targets, mapping = contiguous_targets(training.class_index[train_rows])
    val_speaker_ids = training.speaker_ids[val_rows]
    normalization = config.feature_normalization
    return Prepared(
        train_face=_features(training.face[train_rows], normalization),
        train_voice=_features(training.voice[train_rows], normalization),
        train_targets=torch.from_numpy(targets),
        train_genders=_train_gender_codes(targets, training.speaker_ids[train_rows], genders),
        val_face=_features(training.face[val_rows], normalization),
        val_voice=_features(training.voice[val_rows], normalization),
        local_pairs={
            "local_standard_english": build_local_pairs(
                val_speaker_ids, genders, config.local_pairs_seed, same_gender_negatives=False),
            "local_gender_english": build_local_pairs(
                val_speaker_ids, genders, config.local_pairs_seed + 1, same_gender_negatives=True),
        },
        class_mapping=mapping,
        train_speakers=split.train_speakers,
        val_speakers=split.val_speakers,
    )


def build_model(config: TrainConfig, n_classes: int, device: torch.device,
                prepared: Prepared | None = None) -> FOP | CosineSharedModel:
    """Build the model for `config`.

    `prepared` matters only for model_type "cosine_shared", whose preprocessing is fitted here on
    `prepared.train_face` and `prepared.train_voice`: training rows, after the speaker split.
    Without it the model is built unfitted, which is what loading a checkpoint needs.
    """
    if config.model_type == "cosine_shared":
        # Its layers initialise themselves (they have no biases, which init_weights would expect).
        model = CosineSharedModel(config.face_dim, config.voice_dim, n_classes, config.dim_embed,
                                  config.face_pca_dim, config.voice_pca_dim, config.classifier_scale,
                                  config.input_dropout)
        if prepared is not None:
            model.fit_preprocessing(prepared.train_face, prepared.train_voice)
        return model.to(device)
    if config.model_type == "fop_cross":
        model = CrossFOP(config.face_dim, config.voice_dim, n_classes, config.dim_embed, config.mid_att_dim,
                         config.fusion, config.cross_tokens, config.cross_token_dim, config.cross_heads,
                         config.cross_gamma_init)
    else:
        model = FOP(config.face_dim, config.voice_dim, n_classes, config.dim_embed,
                    config.mid_att_dim, config.fusion)
    # A cross module has initialised itself under its own seed; applying this to it as well would
    # draw from the global stream and shift the dropout masks the original branches see.
    for name, child in model.named_children():
        if name != "cross":
            child.apply(init_weights)
    return model.to(device)


def _embeddings(model: FOP, face: torch.Tensor, voice: torch.Tensor, batch_size: int,
                device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    face_out, voice_out = [], []
    for start in range(0, face.size(0), batch_size):
        _, _, face_batch, voice_batch = model(
            face[start:start + batch_size].to(device), voice[start:start + batch_size].to(device))
        face_out.append(face_batch.cpu())
        voice_out.append(voice_batch.cpu())
    return torch.cat(face_out), torch.cat(voice_out)


@torch.no_grad()
def validate(model: FOP, prepared: Prepared, config: TrainConfig, device: torch.device) -> dict:
    """Return local per-condition EERs and their mean, used only for model selection.

    Each pair goes through the model as itself: its own face row with its own voice
    row. Embedding rows first and re-pairing afterwards would be wrong for any model
    where an embedding depends on its partner.
    """
    model.eval()
    scored = {}
    for key, pairs in prepared.local_pairs.items():
        face, voice = _embeddings(model, prepared.val_face[pairs.face_rows], prepared.val_voice[pairs.voice_rows],
                                  config.eval_batch_size, device)
        scored[key] = (match_scores(face, voice).numpy(), pairs.labels)
    report = evaluate_local(scored, score_direction=HIGHER_IS_MATCH)
    eers = {key: result.eer_percent for key, result in report.results.items()}
    return {**{f"{key}_eer_percent": value for key, value in eers.items()},
            "selection_eer_percent": sum(eers.values()) / len(eers)}


def train_one_epoch(model: FOP, optimizer: torch.optim.Optimizer, prepared: Prepared, config: TrainConfig,
                    device: torch.device, generator: torch.Generator,
                    pair_generator: torch.Generator | None = None) -> dict:
    if isinstance(model, CosineSharedModel):
        return train_one_epoch_cosine(model, optimizer, prepared, config, device, generator, pair_generator)
    model.train()
    permutation = torch.randperm(prepared.train_targets.size(0), generator=generator)
    n_batches = permutation.size(0) // config.batch_size
    if n_batches == 0:
        raise ValueError("batch_size is larger than the training set.")
    use_pair_loss = config.pair_loss_weight > 0.0
    interacting = isinstance(model, CrossFOP)
    if use_pair_loss and pair_generator is None:
        raise ValueError("pair_loss_weight > 0 needs a pair_generator.")
    totals = {"loss": 0.0, "ce_loss": 0.0, "opl_loss": 0.0, "accuracy": 0.0}
    if use_pair_loss:
        totals.update(pair_loss=0.0, pair_active_fraction=0.0, pair_same_gender_fraction=0.0)
    # The incomplete last batch is dropped, as in the baseline.
    for index in range(n_batches):
        rows = permutation[index * config.batch_size:(index + 1) * config.batch_size]
        targets = prepared.train_targets[rows].to(device)
        train_face, train_voice = prepared.train_face[rows].to(device), prepared.train_voice[rows].to(device)
        if interacting:
            # Same computation as model(...), keeping the branch outputs for scoring negative pairs.
            face_branch, voice_branch = model.encode(train_face, train_voice)
            fused, face, voice = model.interact(face_branch, voice_branch)
            logits = model.logits_layer(fused)
        else:
            fused, logits, face, voice = model(train_face, train_voice)
        ce_loss = F.cross_entropy(logits, targets)
        opl_loss = orthogonal_projection_loss(fused, targets)
        loss = ce_loss + config.alpha * opl_loss
        # With a weight of 0 this block does not run, which keeps the baseline bit-identical.
        if use_pair_loss:
            batch_genders = prepared.train_genders[rows]
            negatives = sample_negatives(prepared.train_targets[rows], batch_genders,
                                         config.pair_same_gender_fraction, pair_generator)
            if interacting:
                pair = interacting_pairwise_ranking_loss(face, voice, face_branch, voice_branch,
                                                         model.pair_embeddings, negatives, config.pair_margin)
            else:
                pair = pairwise_ranking_loss(face, voice, negatives, config.pair_margin)
            loss = loss + config.pair_loss_weight * pair.loss
            totals["pair_loss"] += pair.loss.item()
            totals["pair_active_fraction"] += pair.active_fraction
            totals["pair_same_gender_fraction"] += same_gender_fraction(negatives, batch_genders)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        totals["loss"] += loss.item()
        totals["ce_loss"] += ce_loss.item()
        totals["opl_loss"] += opl_loss.item()
        totals["accuracy"] += (logits.argmax(dim=1) == targets).float().mean().item()
    return {f"train_{name}": value / n_batches for name, value in totals.items()}


def save_checkpoint(path: Path, state: dict) -> None:
    """Write through a temporary file so that an interruption leaves the old file intact."""
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: Path, device: torch.device) -> dict:
    return torch.load(path, map_location=device, weights_only=True)


def _checkpoint_state(model, optimizer, generator, pair_generator, config, prepared, epoch, best_eer, best_epoch,
                      since_improved) -> dict:
    return {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config.to_dict(),
        "class_mapping": prepared.class_mapping,
        "train_speakers": list(prepared.train_speakers),
        "val_speakers": list(prepared.val_speakers),
        "best_eer_percent": best_eer,
        "best_epoch": best_epoch,
        "since_improved": since_improved,
        "generator_state": generator.get_state(),
        "pair_generator_state": pair_generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _git_output(*arguments: str) -> str | None:
    try:
        result = subprocess.run(["git", *arguments], cwd=Path(__file__).resolve().parent.parent,
                                capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def write_run_info(output_dir: Path, device: torch.device, **extra) -> None:
    """Record what actually ran. Peak values cover the current process."""
    status = _git_output("status", "--porcelain")
    info = {
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "git_commit": _git_output("rev-parse", "HEAD"),
        "git_working_tree_dirty": None if status is None else bool(status),
        **extra,
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        info.update(
            gpu_name=properties.name,
            gpu_total_vram_mib=properties.total_memory // 2**20,
            peak_vram_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
            peak_vram_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20,
        )
    (output_dir / RUN_INFO_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")


def run_training(prepared: Prepared, config: TrainConfig, output_dir: Path, device: torch.device,
                 resume: bool = False) -> dict:
    """Train until max_epochs or early stopping and return a summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    set_seed(config.seed)
    n_classes = len(prepared.class_mapping)
    model = build_model(config, n_classes, device, prepared)
    diagnostics = A3Diagnostics(prepared, config) if config.model_type == "cosine_shared" else None
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    generator = torch.Generator().manual_seed(config.seed)
    # Separate from `generator`, so the pair loss cannot change which rows form each batch.
    pair_generator = torch.Generator().manual_seed(config.pair_sampling_seed)
    start_epoch, best_eer, best_epoch, since_improved = 1, float("inf"), 0, 0

    last_path = output_dir / LAST_CHECKPOINT
    metrics_path = output_dir / METRICS_FILE
    if resume:
        state = load_checkpoint(last_path, device)
        # Compared as configs, so an older checkpoint without the pair fields still matches a baseline config.
        if TrainConfig.from_dict(state["config"]) != config:
            raise ValueError("The checkpoint was created with a different configuration.")
        if (state["train_speakers"] != list(prepared.train_speakers)
                or state["val_speakers"] != list(prepared.val_speakers)):
            raise ValueError("The checkpoint was created with a different speaker split.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["generator_state"].cpu())
        if "pair_generator_state" in state:
            pair_generator.set_state(state["pair_generator_state"].cpu())
        torch.set_rng_state(state["torch_rng_state"].cpu())
        if state["cuda_rng_state"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng_state"]])
        start_epoch = state["epoch"] + 1
        best_eer, best_epoch = state["best_eer_percent"], state["best_epoch"]
        since_improved = state["since_improved"]
    elif last_path.exists():
        raise FileExistsError(f"{last_path} exists: choose a new output directory or pass --resume.")
    else:
        (output_dir / "config.json").write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")

    write_run_info(output_dir, device, resumed=resume, completed=False)
    stopped_early = since_improved >= config.patience
    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, config.max_epochs + 1):
        if stopped_early:
            break
        last_epoch = epoch
        metrics = {"epoch": epoch, **train_one_epoch(model, optimizer, prepared, config, device, generator,
                                                     pair_generator)}
        metrics.update(validate(model, prepared, config, device))
        if diagnostics is not None:
            metrics.update(diagnostics(model, device))
        improved = metrics["selection_eer_percent"] < best_eer - config.min_delta_percent
        if improved:
            best_eer, best_epoch, since_improved = metrics["selection_eer_percent"], epoch, 0
        else:
            since_improved += 1
        state = _checkpoint_state(model, optimizer, generator, pair_generator, config, prepared,
                                  epoch, best_eer, best_epoch, since_improved)
        save_checkpoint(last_path, state)
        if improved:
            save_checkpoint(output_dir / BEST_CHECKPOINT, state)
        with open(metrics_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics) + "\n")
        stopped_early = since_improved >= config.patience
        print(f"epoch {epoch}/{config.max_epochs} loss {metrics['train_loss']:.4f} "
              f"acc {metrics['train_accuracy']:.4f} "
              f"std_en {metrics['local_standard_english_eer_percent']:.2f} "
              f"gender_en {metrics['local_gender_english_eer_percent']:.2f} "
              f"selection {metrics['selection_eer_percent']:.2f} "
              f"best {best_eer:.2f}@{best_epoch}", file=sys.stderr, flush=True)

    write_run_info(output_dir, device, resumed=resume, completed=True,
                   runtime_seconds=time.perf_counter() - started)
    return {"last_epoch": last_epoch, "best_epoch": best_epoch, "best_selection_eer_percent": best_eer,
            "stopped_early": stopped_early}


def describe_setup(prepared: Prepared, config: TrainConfig, device: torch.device) -> dict:
    """Run one forward pass in eval mode with no optimizer, and describe the setup."""
    set_seed(config.seed)
    model = build_model(config, len(prepared.class_mapping), device, prepared)
    model.eval()
    with torch.no_grad():
        n = min(config.batch_size, prepared.train_targets.size(0))
        fused, logits, face, voice = model(prepared.train_face[:n].to(device), prepared.train_voice[:n].to(device))
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    pair_generator = torch.Generator().manual_seed(config.pair_sampling_seed)
    rows = torch.randperm(prepared.train_targets.size(0), generator=pair_generator)[:n]
    negatives = sample_negatives(prepared.train_targets[rows], prepared.train_genders[rows],
                                 config.pair_same_gender_fraction, pair_generator)
    return {
        "pair_loss": {
            "weight": config.pair_loss_weight,
            "margin": config.pair_margin,
            "sample_batch_usable_rows": negatives.anchors.numel(),
            "sample_batch_same_gender_fraction": same_gender_fraction(negatives, prepared.train_genders[rows]),
        },
        "model_type": config.model_type,
        "device": str(device),
        "train_rows": prepared.train_targets.size(0),
        "val_rows": prepared.val_face.size(0),
        "n_train_speakers": len(prepared.train_speakers),
        "val_speakers": list(prepared.val_speakers),
        "local_pairs": {key: int(pairs.labels.size) for key, pairs in prepared.local_pairs.items()},
        "n_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "output_shapes": {"fused": list(fused.shape), "logits": list(logits.shape),
                          "face": list(face.shape), "voice": list(voice.shape)},
        "peak_gpu_bytes_for_one_forward_batch": peak,
    }


def _add_config_arguments(parser: argparse.ArgumentParser) -> None:
    for field in fields(TrainConfig):
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=type(field.default), default=field.default)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", help="Dataset root; defaults to FLAG2027_DATA_ROOT.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N.")
    parser.add_argument("--resume", action="store_true", help="Continue from last.pt in the output directory.")
    parser.add_argument("--dry-run", action="store_true", help="Prepare data, run one forward pass, then stop.")
    _add_config_arguments(parser)
    args = parser.parse_args(argv)

    config = TrainConfig(**{field.name: getattr(args, field.name) for field in fields(TrainConfig)})
    device = resolve_device(args.device)
    paths = DatasetPaths(resolve_data_root(args.data_root))
    training = load_training_set(paths, config.face_dim, config.voice_dim)
    prepared = prepare(training, read_gender_metadata(paths.gender_metadata), config)
    if args.dry_run:
        print(json.dumps(describe_setup(prepared, config, device), indent=2))
        return 0
    print(json.dumps(run_training(prepared, config, args.output_dir, device, args.resume), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
