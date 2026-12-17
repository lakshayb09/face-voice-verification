"""Shared synthetic fixtures for the SCV tests. Tiny, CPU-only, no FLAG data."""

import dataclasses

import numpy as np
import torch

from flag2027.scv_config import SCVConfig
from flag2027.scv_data import prepare_scv_data
from flag2027.scv_train import build_model
from tests.test_training import make_training_set

CPU = torch.device("cpu")


def scv_config(**overrides) -> SCVConfig:
    values = dict(face_dim=16, voice_dim=8, face_pca_dim=6, voice_pca_dim=4, hidden_dim=16, embed_dim=8,
                  identities_per_batch=4, samples_per_identity=3, val_fraction=0.4, min_val_samples_per_speaker=2,
                  max_epochs=4, selection_window=2, warmup_epochs=1, patience=100, eval_batch_size=16,
                  learning_rate=1e-2)
    values.update(overrides)
    return SCVConfig(**values)


def synthetic_training():
    """5 female + 5 male speakers, 12 rows each; faces non-negative like ReLU features."""
    training, genders = make_training_set()
    return dataclasses.replace(training, face=np.abs(training.face)), genders


def prepared(config=None):
    config = config or scv_config()
    training, genders = synthetic_training()
    data = prepare_scv_data(training, genders, config)
    return config, data, build_model(config, data, len(data.class_mapping), CPU)
