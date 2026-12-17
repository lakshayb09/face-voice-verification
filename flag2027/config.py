"""Training configuration. Defaults reproduce the supplied baseline's settings.

Model and optimizer defaults come from main.py and retrieval_model.py. They are
starting points and have not been tuned on this hardware or dataset.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import torch

from .protocol import FACE_DIM, VOICE_DIM


@dataclass(frozen=True)
class TrainConfig:
    # Reproducibility.
    seed: int = 1
    split_seed: int = 1
    local_pairs_seed: int = 1
    # Speaker-disjoint validation among the training identities.
    val_fraction: float = 0.2
    min_val_samples_per_speaker: int = 20
    # Model.
    face_dim: int = FACE_DIM
    voice_dim: int = VOICE_DIM
    dim_embed: int = 128
    mid_att_dim: int = 128
    fusion: str = "gated"
    feature_normalization: str = "none"
    # Optimization.
    batch_size: int = 128
    eval_batch_size: int = 512
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    alpha: float = 2.0
    max_epochs: int = 200
    patience: int = 20
    min_delta_percent: float = 0.05
    # Experiment A1, direct face-voice ranking loss. A weight of 0 is the baseline.
    pair_loss_weight: float = 0.0
    pair_margin: float = 0.2
    pair_same_gender_fraction: float = 0.5
    pair_sampling_seed: int = 1
    # Experiment A2, bidirectional cross-modal attention. "fop" is the baseline model and
    # ignores the cross_* fields.
    model_type: str = "fop"
    cross_tokens: int = 4
    cross_token_dim: int = 32
    cross_heads: int = 4
    cross_gamma_init: float = 0.1
    # Experiment A3, a shared-space model on PCA-reduced features (model_type "cosine_shared").
    # The fields are ignored by the other model types. `a3_loss` picks L0 (shared classifier only),
    # L1 (+ the A1 pairwise ranking loss, margin `pair_margin`) or L2 (+ MSE alignment).
    # For this model type `pair_loss_weight` must stay 0; the pairwise weight is `a3_pair_weight`.
    a3_loss: str = "L1"
    a3_pair_weight: float = 1.0
    a3_align_weight: float = 1.0
    classifier_scale: float = 10.0
    input_dropout: float = 0.5
    face_pca_dim: int = 256
    voice_pca_dim: int = 128

    def __post_init__(self) -> None:
        if self.fusion not in ("gated", "linear"):
            raise ValueError(f"Unknown fusion: {self.fusion!r}.")
        if self.model_type not in ("fop", "fop_cross", "cosine_shared"):
            raise ValueError(f"Unknown model_type: {self.model_type!r}.")
        if self.a3_loss not in ("L0", "L1", "L2"):
            raise ValueError(f"Unknown a3_loss: {self.a3_loss!r}.")
        if not (math.isfinite(self.a3_pair_weight) and self.a3_pair_weight >= 0.0
                and math.isfinite(self.a3_align_weight) and self.a3_align_weight >= 0.0):
            raise ValueError("a3_pair_weight and a3_align_weight must be finite and not negative.")
        if not (math.isfinite(self.classifier_scale) and self.classifier_scale > 0.0):
            raise ValueError("classifier_scale must be finite and positive.")
        if not 0.0 <= self.input_dropout < 1.0:
            raise ValueError("input_dropout must be in [0, 1).")
        if self.face_pca_dim < 1 or self.voice_pca_dim < 1:
            raise ValueError("face_pca_dim and voice_pca_dim must be positive.")
        if self.model_type == "cosine_shared":
            if self.feature_normalization != "none":
                raise ValueError("model_type 'cosine_shared' does its own preprocessing: "
                                 "feature_normalization must be 'none'.")
            if self.pair_loss_weight != 0.0:
                raise ValueError("For model_type 'cosine_shared' set the pairwise weight with a3_pair_weight; "
                                 "pair_loss_weight must stay 0.")
        if self.model_type == "fop_cross" and self.fusion != "gated":
            raise ValueError("model_type 'fop_cross' needs fusion 'gated'.")
        if self.cross_tokens < 1 or self.cross_token_dim < 1 or self.cross_heads < 1:
            raise ValueError("cross_tokens, cross_token_dim and cross_heads must be positive.")
        if self.cross_token_dim % self.cross_heads != 0:
            raise ValueError("cross_token_dim must be divisible by cross_heads.")
        if not math.isfinite(self.cross_gamma_init):
            raise ValueError("cross_gamma_init must be finite.")
        if self.feature_normalization not in ("none", "l2"):
            raise ValueError(f"Unknown feature_normalization: {self.feature_normalization!r}.")
        if self.batch_size < 2:
            raise ValueError("batch_size must be at least 2 for BatchNorm and the OPL loss.")
        if not 0.0 < self.val_fraction < 1.0:
            raise ValueError("val_fraction must be between 0 and 1.")
        if not (math.isfinite(self.pair_loss_weight) and self.pair_loss_weight >= 0.0):
            raise ValueError("pair_loss_weight must be finite and not negative.")
        if not (math.isfinite(self.pair_margin) and self.pair_margin >= 0.0):
            raise ValueError("pair_margin must be finite and not negative.")
        if not 0.0 <= self.pair_same_gender_fraction <= 1.0:
            raise ValueError("pair_same_gender_fraction must be between 0 and 1.")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "TrainConfig":
        """Build a config. Fields absent from an older checkpoint take their baseline defaults."""
        known = {field.name for field in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown config fields: {sorted(unknown)}.")
        return cls(**values)


def resolve_device(requested: str = "auto") -> torch.device:
    """Return an explicit device. Requesting an unavailable GPU is an error."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA device was requested, but CUDA is not available.")
    return device
