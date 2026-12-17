"""Face-voice network, orthogonal projection loss and matching score.

The METHOD is not ours. It is FOP: Saeed et al., "Fusion and Orthogonal Projection
for Improved Face-Voice Association", ICASSP 2022. The authors' and organisers' code
has no licence, so it is not redistributed here. This file was written for this
repository from the layer specification in docs/ARCHITECTURE.md. Sub-module names
follow the upstream naming so that existing checkpoints load. See NOTICE.md.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F

BRANCH_DROPOUT = 0.5
OPL_IMPOSTOR_WEIGHT = 0.7
_EPS = 1e-6


def _dense_layers(n_in: int, n_out: int, dropout: float) -> nn.Sequential:
    """Linear, batch normalisation, ReLU, dropout."""
    return nn.Sequential(nn.Linear(n_in, n_out), nn.BatchNorm1d(n_out), nn.ReLU(), nn.Dropout(dropout))


class _Branch(nn.Module):
    """Projects one modality onto the unit sphere."""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.fc1 = _dense_layers(n_in, n_out, BRANCH_DROPOUT)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.fc1(features), dim=1)


class _GatedMix(nn.Module):
    """g * tanh(face) + (1 - g) * tanh(voice), with g predicted from both embeddings."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        squeeze = nn.Sequential(OrderedDict(block=_dense_layers(2 * dim, hidden, 0.0)))
        self.attention = nn.Sequential(squeeze, nn.Linear(hidden, dim))

    def forward(self, face: torch.Tensor, voice: torch.Tensor):
        gate = self.attention(torch.cat([face, voice], dim=1)).sigmoid()
        face, voice = face.tanh(), voice.tanh()
        return face * gate + (1.0 - gate) * voice, face, voice


class _ScalarMix(nn.Module):
    """One learned weight per modality; the embeddings pass through unchanged."""

    def __init__(self):
        super().__init__()
        for name in ("weight1", "weight2"):
            self.register_parameter(name, nn.Parameter(torch.rand(1)))

    def forward(self, face: torch.Tensor, voice: torch.Tensor):
        return self.weight1 * face + self.weight2 * voice, face, voice


class FOP(nn.Module):
    """Two branches, a fusion layer and an identity classifier.

    Fusion and the classifier only matter in training. Verification compares the
    returned face and voice embeddings with `match_scores`.
    """

    def __init__(self, face_dim: int, voice_dim: int, n_classes: int, dim_embed: int = 128,
                 mid_att_dim: int = 128, fusion: str = "gated"):
        super().__init__()
        if fusion not in ("gated", "linear"):
            raise ValueError(f"Unknown fusion: {fusion!r}.")
        # Creation order fixes the random initialisation, so keep it.
        self.voice_branch = _Branch(voice_dim, dim_embed)
        self.face_branch = _Branch(face_dim, dim_embed)
        self.fusion_layer = _GatedMix(dim_embed, mid_att_dim) if fusion == "gated" else _ScalarMix()
        self.logits_layer = nn.Linear(dim_embed, n_classes)

    def forward(self, face: torch.Tensor, voice: torch.Tensor):
        """Return (fused features, logits, face embedding, voice embedding)."""
        # The face branch runs first: this order fixes which dropout mask each branch draws.
        face_unit = self.face_branch(face)
        voice_unit = self.voice_branch(voice)
        fused, face_out, voice_out = self.fusion_layer(face_unit, voice_unit)
        return fused, self.logits_layer(fused), face_out, voice_out


def init_weights(module: nn.Module) -> None:
    """Xavier-uniform weights and a bias of 0.01 for plain linear layers."""
    if type(module) is nn.Linear:
        nn.init.xavier_uniform_(module.weight)
        nn.init.constant_(module.bias, 0.01)


def orthogonal_projection_loss(features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """(1 - mean cosine of same-identity pairs) + 0.7 * mean |cosine of other pairs|."""
    unit = F.normalize(features, dim=1)
    cosine = unit @ unit.T
    genuine = labels.unsqueeze(1).eq(labels.unsqueeze(0))
    impostor = (~genuine).to(cosine.dtype)
    genuine = genuine.to(cosine.dtype).fill_diagonal_(0.0)  # A row is not its own partner.

    attraction = (cosine * genuine).sum() / (genuine.sum() + _EPS)
    repulsion = (cosine * impostor).abs().sum() / (impostor.sum() + _EPS)
    return (1.0 - attraction) + OPL_IMPOSTOR_WEIGHT * repulsion


def match_scores(face_embeddings: torch.Tensor, voice_embeddings: torch.Tensor) -> torch.Tensor:
    """Negative Euclidean distance per row: higher means a more likely match."""
    return -torch.linalg.norm(face_embeddings - voice_embeddings, dim=1)
