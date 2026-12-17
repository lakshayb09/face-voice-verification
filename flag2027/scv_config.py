"""Configuration for SCV-lite, the shared contrastive verifier on the supplied features.

Separate from `config.TrainConfig` on purpose: SCV is additive and must not change the
fields, defaults or validation of the FOP/A1/A2/A3 configuration. See
versions/05_scv_lite/README.md. None of these values has been tuned on FLAG data.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

from .protocol import FACE_DIM, VOICE_DIM


@dataclass(frozen=True)
class SCVConfig:
    # Reproducibility. Each stream has its own seed so one can change without moving the others.
    seed: int = 1                # model initialisation and dropout (global torch stream)
    split_seed: int = 1          # which speakers are held out for validation
    local_pairs_seed: int = 1    # validation pair construction
    sampler_seed: int = 1        # batch composition (identities, rows, gender mode)
    # Speaker-disjoint validation among the English training identities.
    val_fraction: float = 0.2
    min_val_samples_per_speaker: int = 20
    # Inputs and fixed preprocessing (fitted on training rows only).
    face_dim: int = FACE_DIM
    voice_dim: int = VOICE_DIM
    face_pca_dim: int = 256
    voice_pca_dim: int = 128
    whiten: bool = False
    # Projection towers.
    hidden_dim: int = 512
    embed_dim: int = 128
    input_dropout: float = 0.2
    hidden_dropout: float = 0.3
    # Objective.
    contrastive_weight: float = 1.0
    unimodal_weight: float = 0.1
    unimodal_scale: float = 10.0
    temperature_init: float = 0.1
    learn_temperature: bool = True
    temperature_min: float = 0.01
    temperature_max: float = 1.0
    # Batch construction: P identities x K rows; a batch is single-gender with this probability.
    identities_per_batch: int = 16
    samples_per_identity: int = 4
    same_gender_batch_fraction: float = 0.5
    # Optimisation: AdamW (decoupled decay), linear warm-up then cosine decay, stepped per epoch.
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    warmup_epochs: int = 2
    min_lr_ratio: float = 0.05
    max_epochs: int = 60
    patience: int = 15
    # Selection: mean local EER averaged over a trailing window of epochs (1 = single epoch).
    selection_window: int = 5
    min_delta_percent: float = 0.0
    eval_batch_size: int = 1024

    def __post_init__(self) -> None:
        def finite(*names):
            return all(math.isfinite(getattr(self, n)) for n in names)

        if not finite("contrastive_weight", "unimodal_weight", "unimodal_scale", "temperature_init",
                      "temperature_min", "temperature_max", "learning_rate", "weight_decay", "min_lr_ratio",
                      "same_gender_batch_fraction", "val_fraction", "input_dropout", "hidden_dropout",
                      "min_delta_percent"):
            raise ValueError("All float settings must be finite.")
        if self.contrastive_weight < 0 or self.unimodal_weight < 0:
            raise ValueError("Loss weights must not be negative.")
        if self.contrastive_weight == 0 and self.unimodal_weight == 0:
            raise ValueError("At least one loss weight must be positive.")
        if self.unimodal_scale <= 0:
            raise ValueError("unimodal_scale must be positive.")
        if not 0 < self.temperature_min <= self.temperature_init <= self.temperature_max:
            raise ValueError("Need 0 < temperature_min <= temperature_init <= temperature_max.")
        if min(self.face_pca_dim, self.voice_pca_dim, self.hidden_dim, self.embed_dim) < 1:
            raise ValueError("Dimensions must be positive.")
        if self.face_pca_dim > self.face_dim or self.voice_pca_dim > self.voice_dim:
            raise ValueError("A PCA dimension cannot exceed its input dimension.")
        if not (0 <= self.input_dropout < 1 and 0 <= self.hidden_dropout < 1):
            raise ValueError("Dropout rates must be in [0, 1).")
        if self.identities_per_batch < 2:
            raise ValueError("identities_per_batch must be at least 2, or no batch has a negative.")
        if self.samples_per_identity < 1:
            raise ValueError("samples_per_identity must be positive.")
        if not 0 <= self.same_gender_batch_fraction <= 1:
            raise ValueError("same_gender_batch_fraction must be in [0, 1].")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay not negative.")
        if not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be in [0, 1].")
        if self.max_epochs < 1 or self.warmup_epochs < 0 or self.patience < 1:
            raise ValueError("max_epochs and patience must be positive, warmup_epochs not negative.")
        if not 1 <= self.selection_window <= self.max_epochs:
            raise ValueError("selection_window must be between 1 and max_epochs.")
        if self.min_delta_percent < 0:
            raise ValueError("min_delta_percent must not be negative.")
        if not 0 < self.val_fraction < 1:
            raise ValueError("val_fraction must be between 0 and 1.")
        if self.eval_batch_size < 1:
            raise ValueError("eval_batch_size must be positive.")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "SCVConfig":
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown SCV config fields: {sorted(unknown)}.")
        return cls(**values)
