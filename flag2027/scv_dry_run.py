"""SCV dry run on SYNTHETIC data only: no FLAG file is opened.

    python -m flag2027.scv_dry_run [--device cuda] [--out report.json]

Builds a synthetic population with the real feature sizes (4096-d face, 192-d voice) and a
planted face-voice link, then checks: data split, model initialisation, parameter counts,
sampler, forward pass, loss, backward pass, optimiser step, a fixed-batch descent check,
checkpoint save/load (temporary directory) and peak GPU memory at several batch sizes.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .data import TrainingSet
from .scv import scv_loss
from .scv_checkpoint import build_checkpoint, capture_rng_state, load_checkpoint, restore_training_state, save_checkpoint
from .scv_config import SCVConfig
from .scv_data import prepare_scv_data, validate_scv
from .scv_sampling import MIXED, negative_gender_counts
from .scv_train import build_model, build_optimizer, build_sampler, build_scheduler


def synthetic_population(n_per_gender=35, rows_per_identity=40, face_dim=4096, voice_dim=192, latent=32, seed=0):
    """Identity latents drive both modalities (with a gender offset), so a cross-modal link exists."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_gender
    gender = np.array(["f"] * n_per_gender + ["m"] * n_per_gender)
    z = rng.normal(size=(n, latent)) + np.where(gender == "m", 1.0, -1.0)[:, None] * 0.5
    a, b = rng.normal(size=(latent, face_dim)) / np.sqrt(latent), rng.normal(size=(latent, voice_dim)) / np.sqrt(latent)
    speakers = [f"id{i:03d}" for i in range(n)]
    ids = np.repeat(np.arange(n), rows_per_identity)
    face = np.maximum(z[ids] @ a + 0.8 * rng.normal(size=(ids.size, face_dim)), 0.0)  # ReLU-like, as VGGFace fc7
    voice = z[ids] @ b + 0.8 * rng.normal(size=(ids.size, voice_dim))
    training = TrainingSet(face=face.astype(np.float32), voice=voice.astype(np.float32),
                           class_index=ids.astype(np.int64), speaker_ids=np.array(speakers)[ids],
                           keys=tuple(str(i) for i in range(ids.size)))
    return training, {s: g for s, g in zip(speakers, gender)}


def _count(module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _peak_mib(fn, device) -> float | None:
    if device.type != "cuda":
        return None
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    fn()
    torch.cuda.synchronize(device)
    return torch.cuda.max_memory_allocated(device) / 2**20


def run(device: torch.device) -> dict:
    report: dict = {"device": str(device), "data": "synthetic only (no FLAG files opened)"}
    config = SCVConfig()
    report["config"] = config.to_dict()
    t0 = time.perf_counter()
    training, genders = synthetic_population()
    data = prepare_scv_data(training, genders, config)
    report["split"] = {
        "train_rows": int(data.train_face.size(0)), "val_rows": int(data.val_face.size(0)),
        "train_speakers": len(data.train_speakers), "val_speakers": len(data.val_speakers),
        "speaker_overlap": sorted(set(data.train_speakers) & set(data.val_speakers)),
        "val_speakers_per_gender": {g: sum(genders[s] == g for s in data.val_speakers) for g in ("f", "m")},
        "local_pairs": {k: int(p.labels.size) for k, p in data.local_pairs.items()},
        "cross_split_duplicate_rows": [data.cross_split_duplicate_face_rows, data.cross_split_duplicate_voice_rows],
    }

    # 1. Initialisation and parameter counts.
    model = build_model(config, data, len(data.class_mapping), device)
    buffers = sum(b.numel() for b in model.buffers())
    report["parameters"] = {
        "face_tower": _count(model.face_tower), "voice_tower": _count(model.voice_tower),
        "prototypes (training only)": model.face_prototypes.numel() + model.voice_prototypes.numel(),
        "temperature": 1 if config.learn_temperature else 0,
        "total_trainable": _count(model),
        "used_at_inference": _count(model.face_tower) + _count(model.voice_tower),
        "fixed_preprocessing_buffer_values": buffers,
        "model_state_mib": sum(t.numel() * t.element_size() for t in model.state_dict().values()) / 2**20,
    }

    # 2. Sampler and one batch.
    sampler = build_sampler(data, config)
    epoch = sampler.epoch()
    s_neg = sum(negative_gender_counts(data.train_targets.numpy(), data.train_genders.numpy(), b.rows)[0] for b in epoch)
    a_neg = sum(negative_gender_counts(data.train_targets.numpy(), data.train_genders.numpy(), b.rows)[1] for b in epoch)
    batch = epoch[0]
    report["sampler"] = {"batches_per_epoch": len(epoch), "first_batch_rows": int(batch.rows.size),
                         "first_batch_identities": int(np.unique(data.train_targets.numpy()[batch.rows]).size),
                         "single_gender_batch_fraction": float(np.mean([b.gender != MIXED for b in epoch])),
                         "same_gender_negative_fraction": s_neg / a_neg}

    # 3. Forward, loss, backward, optimiser step.
    rows = torch.from_numpy(batch.rows)
    face, voice, targets = data.train_face[rows].to(device), data.train_voice[rows].to(device), data.train_targets[rows].to(device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    model.train()
    face_emb, voice_emb = model(face, voice)
    report["forward"] = {"face_embedding_shape": list(face_emb.shape), "voice_embedding_shape": list(voice_emb.shape),
                         "unit_norm_max_error": float(max((face_emb.norm(dim=1) - 1).abs().max(),
                                                          (voice_emb.norm(dim=1) - 1).abs().max()))}
    loss, stats = scv_loss(model, face, voice, targets, config)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters()}
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer.step()
    report["loss_and_step"] = {
        "loss": stats, "expected_initial_con_loss_ln_batch_approx": float(np.log(batch.rows.size)),
        "params_without_grad": [n for n, g in grads.items() if g is None],
        "all_grads_finite": all(bool(torch.isfinite(g).all()) for g in grads.values() if g is not None),
        "params_changed_by_step": sum(not torch.equal(before[n], p.detach()) for n, p in model.named_parameters()),
        "n_params_tensors": len(before),
        "weight_decay_groups": [{"n_tensors": len(g["params"]), "weight_decay": g["weight_decay"]}
                                for g in optimizer.param_groups],
    }

    # 4. Descent check: 30 steps on one fixed synthetic batch must lower the loss.
    losses = []
    for _ in range(30):
        loss, _ = scv_loss(model, face, voice, targets, config)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    report["fixed_batch_descent"] = {"first3_mean": float(np.mean(losses[:3])), "last3_mean": float(np.mean(losses[-3:])),
                                     "decreased": bool(np.mean(losses[-3:]) < np.mean(losses[:3]))}
    report["synthetic_validation_after_31_steps (not meaningful)"] = validate_scv(model, data, config, device)

    # 5. Checkpoint round trip in a temporary directory.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dry_run.pt"
        state = build_checkpoint(model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler, config=config,
                                 data=data, epoch=1, val_metrics={}, history=[], best={"epoch": 0}, since_improved=0)
        save_checkpoint(path, state)
        size = path.stat().st_size
        rng_draw = (random.random(), float(np.random.rand()), torch.rand(1).item())
        loaded = load_checkpoint(path, device)
        model2 = build_model(config, None, len(data.class_mapping), device)
        optimizer2 = build_optimizer(model2, config)
        scheduler2 = build_scheduler(optimizer2, config)
        sampler2 = build_sampler(data, config)
        restore_training_state(loaded, model=model2, optimizer=optimizer2, scheduler=scheduler2, sampler=sampler2)
        rng_again = (random.random(), float(np.random.rand()), torch.rand(1).item())
        model.eval(), model2.eval()
        f, v = data.val_face[:64].to(device), data.val_voice[:64].to(device)
        report["checkpoint"] = {
            "file_mib": size / 2**20,
            "state_dict_identical": all(torch.equal(a, b) for a, b in zip(model.state_dict().values(),
                                                                         model2.state_dict().values())),
            "scores_identical": bool(torch.equal(model.score_pairs(f, v), model2.score_pairs(f, v))),
            "optimizer_steps_restored": int(next(iter(optimizer2.state.values()))["step"]),
            "sampler_continues_identically": [b.rows.tolist() for b in sampler.epoch()[:3]]
                                             == [b.rows.tolist() for b in sampler2.epoch()[:3]],
            "rng_restored": rng_draw == rng_again,
            "temporary_dir_removed_after": True,
        }

    # 6. GPU memory.
    if device.type == "cuda":
        mem = {}
        model.train()
        for p_ids in (16, 32, 64):
            n = p_ids * config.samples_per_identity
            idx = torch.arange(n) % data.train_face.size(0)
            fb, vb, tb = data.train_face[idx].to(device), data.train_voice[idx].to(device), data.train_targets[idx].to(device)

            def step():
                loss, _ = scv_loss(model, fb, vb, tb, config)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            mem[f"train_step_batch_{n}_rows_mib"] = _peak_mib(step, device)
        model.eval()
        with torch.no_grad():
            fe = data.val_face[:config.eval_batch_size].to(device)
            mem[f"eval_embed_{config.eval_batch_size}_faces_mib"] = _peak_mib(lambda: model.embed_face(fe), device)
        props = torch.cuda.get_device_properties(device)
        mem["gpu"] = props.name
        mem["gpu_total_mib"] = props.total_memory // 2**20
        report["gpu_memory"] = mem
    report["host_feature_memory_mib_synthetic"] = (training.face.nbytes + training.voice.nbytes) / 2**20
    report["runtime_seconds"] = time.perf_counter() - t0
    report["state_check"] = {"rng_snapshot_keys": sorted(capture_rng_state())}
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report = run(torch.device(args.device))
    text = json.dumps(report, indent=2, default=float)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
