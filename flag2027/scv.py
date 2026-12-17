"""SCV-lite: a shared contrastive verifier on the supplied face and voice features.

    preprocessing (fixed; fitted on training rows only; stored as buffers)
        face : x -> sqrt(max(x, 0)) - mean -> PCA (face_pca_dim) [-> whiten] -> L2
        voice: x ->                   - mean -> PCA (voice_pca_dim) [-> whiten] -> L2
    towers (trained, one per modality, no weights shared)
        e_m = L2( Linear(hidden->embed)( Dropout(GELU(LayerNorm(Linear(in->hidden)(Dropout(x_m))))) ) )
    score
        s(face, voice) = cos(e_face, e_voice)              higher = more likely the same person
        d(face, voice) = 1 - s                             lower  = more likely (submission direction)

Objective (`scv_loss`), with tau the temperature and y the identity of each batch row:

    L = w_con * L_con + w_uni * L_uni

    L_con: symmetric cross-modal supervised contrastive loss. Similarities S = F V^T / tau.
        face->voice, anchor i:  l_i = - mean_{j: y_j = y_i} log softmax_j(S_i.)
        voice->face uses S^T. Every same-identity cross-modal row is a positive (not only
        the row's own partner); every other identity in the batch is a negative.
        L_con = 1/2 (mean_i l_i^{f->v} + mean_i l_i^{v->f})
    L_uni: per-modality cosine-proxy classification, CE(scale * cos(e_m, P_m)), averaged over
        the two modalities. It keeps identity information in each tower (A3 lost it).

The model has no gender input and no gender buffer. Gender is used only by the batch
sampler (`scv_sampling`) to decide which identities share a batch, i.e. which negatives
the contrastive loss sees. At inference a score depends only on one face and one voice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cosine_shared import fit_preprocessing
from .scv_config import SCVConfig

NORMALIZE_EPS = 1e-6
# Floor on the per-component standard deviation used for whitening.
WHITEN_EPS = 1e-6


class Tower(nn.Module):
    """Two-layer projection head: Dropout -> Linear -> LayerNorm -> GELU -> Dropout -> Linear -> L2."""

    def __init__(self, in_dim: int, hidden_dim: int, embed_dim: int, input_dropout: float, hidden_dropout: float):
        super().__init__()
        self.input_dropout = nn.Dropout(input_dropout)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.hidden_dropout = nn.Dropout(hidden_dropout)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        for layer in (self.fc1, self.fc2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(self.input_dropout(x))
        x = self.hidden_dropout(F.gelu(self.norm(x)))
        return F.normalize(self.fc2(x), dim=1, eps=NORMALIZE_EPS)


class SCVModel(nn.Module):
    def __init__(self, config: SCVConfig, n_classes: int):
        super().__init__()
        if n_classes < 2:
            raise ValueError("At least two training identities are needed.")
        c = config
        self.whiten = bool(c.whiten)
        self.temperature_min, self.temperature_max = float(c.temperature_min), float(c.temperature_max)
        # Fixed preprocessing, as buffers so no optimiser touches it and checkpoints carry it.
        self.register_buffer("face_mean", torch.zeros(c.face_dim))
        self.register_buffer("face_components", torch.zeros(c.face_dim, c.face_pca_dim))
        self.register_buffer("face_scale", torch.ones(c.face_pca_dim))
        self.register_buffer("voice_mean", torch.zeros(c.voice_dim))
        self.register_buffer("voice_components", torch.zeros(c.voice_dim, c.voice_pca_dim))
        self.register_buffer("voice_scale", torch.ones(c.voice_pca_dim))
        self.register_buffer("preprocessing_fitted", torch.zeros((), dtype=torch.int64))
        # Trained parts.
        self.face_tower = Tower(c.face_pca_dim, c.hidden_dim, c.embed_dim, c.input_dropout, c.hidden_dropout)
        self.voice_tower = Tower(c.voice_pca_dim, c.hidden_dim, c.embed_dim, c.input_dropout, c.hidden_dropout)
        log_inv_t = torch.tensor(math.log(1.0 / c.temperature_init))
        if c.learn_temperature:
            self.log_inv_temperature = nn.Parameter(log_inv_t)
        else:
            self.register_buffer("log_inv_temperature", log_inv_t)
        # Training-only proxies for the unimodal regulariser; never used for scoring.
        self.face_prototypes = nn.Parameter(torch.empty(n_classes, c.embed_dim))
        self.voice_prototypes = nn.Parameter(torch.empty(n_classes, c.embed_dim))
        nn.init.normal_(self.face_prototypes)
        nn.init.normal_(self.voice_prototypes)
        self.unimodal_scale = float(c.unimodal_scale)

    # -- preprocessing ------------------------------------------------------------------------
    @property
    def is_fitted(self) -> bool:
        return bool(self.preprocessing_fitted.item())

    def fit_preprocessing(self, face_rows: torch.Tensor, voice_rows: torch.Tensor) -> None:
        """Fit means, PCA bases and (optionally) whitening on these rows: pass training rows only."""
        fit = fit_preprocessing(face_rows, voice_rows, self.face_components.size(1), self.voice_components.size(1))
        for name, value in (("face_mean", fit.face_mean), ("face_components", fit.face_components),
                            ("voice_mean", fit.voice_mean), ("voice_components", fit.voice_components)):
            buffer = getattr(self, name)
            if buffer.shape != value.shape:
                raise ValueError(f"{name}: expected {tuple(buffer.shape)}, got {tuple(value.shape)}.")
            buffer.copy_(value.to(buffer.dtype))
        if self.whiten:
            face_proj = (torch.sqrt(face_rows.double().clamp_min(0.0)) - fit.face_mean) @ fit.face_components
            voice_proj = (voice_rows.double() - fit.voice_mean) @ fit.voice_components
            self.face_scale.copy_(face_proj.std(dim=0).clamp_min(WHITEN_EPS).to(self.face_scale.dtype))
            self.voice_scale.copy_(voice_proj.std(dim=0).clamp_min(WHITEN_EPS).to(self.voice_scale.dtype))
        self.preprocessing_fitted.fill_(1)

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Preprocessing is not fitted: call fit_preprocessing on training rows "
                               "or load a checkpoint.")

    @staticmethod
    def _check_input(x: torch.Tensor, dim: int, name: str) -> None:
        if x.dim() != 2 or x.size(1) != dim:
            raise ValueError(f"{name} features must have shape [N, {dim}], got {tuple(x.shape)}.")
        if not torch.isfinite(x).all():
            raise ValueError(f"{name} features contain NaN or Inf; a missing modality must be masked, "
                             "not passed as non-finite values.")

    def preprocess_face(self, face: torch.Tensor) -> torch.Tensor:
        self._require_fitted()
        self._check_input(face, self.face_mean.numel(), "Face")
        x = (torch.sqrt(face.float().clamp_min(0.0)) - self.face_mean) @ self.face_components / self.face_scale
        return F.normalize(x, dim=1, eps=NORMALIZE_EPS)

    def preprocess_voice(self, voice: torch.Tensor) -> torch.Tensor:
        self._require_fitted()
        self._check_input(voice, self.voice_mean.numel(), "Voice")
        x = (voice.float() - self.voice_mean) @ self.voice_components / self.voice_scale
        return F.normalize(x, dim=1, eps=NORMALIZE_EPS)

    # -- embeddings and scores ----------------------------------------------------------------
    def embed_face(self, face: torch.Tensor) -> torch.Tensor:
        return self.face_tower(self.preprocess_face(face))

    def embed_voice(self, voice: torch.Tensor) -> torch.Tensor:
        return self.voice_tower(self.preprocess_voice(voice))

    def forward(self, face: torch.Tensor, voice: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (face embeddings, voice embeddings). The towers are independent of each other."""
        return self.embed_face(face), self.embed_voice(voice)

    @property
    def logit_scale(self) -> torch.Tensor:
        """1 / tau, with tau kept inside [temperature_min, temperature_max]."""
        low, high = math.log(1.0 / self.temperature_max), math.log(1.0 / self.temperature_min)
        return self.log_inv_temperature.clamp(low, high).exp()

    @property
    def temperature(self) -> float:
        return float(1.0 / self.logit_scale.item())

    @torch.no_grad()
    def score_pairs(self, face: torch.Tensor, voice: torch.Tensor) -> torch.Tensor:
        """Cosine similarity for row-aligned (face, voice) pairs. Higher means a likelier match."""
        if face.size(0) != voice.size(0):
            raise ValueError("face and voice must have the same number of rows.")
        return cosine_scores(*self(face, voice))


def cosine_scores(face_embeddings: torch.Tensor, voice_embeddings: torch.Tensor) -> torch.Tensor:
    """Row-wise cosine similarity, in [-1, 1]. Direction: HIGHER_IS_MATCH."""
    if face_embeddings.shape != voice_embeddings.shape or face_embeddings.dim() != 2:
        raise ValueError("Embeddings must be two-dimensional and of equal shape.")
    return F.cosine_similarity(face_embeddings, voice_embeddings, dim=1, eps=NORMALIZE_EPS)


def cosine_distance(face_embeddings: torch.Tensor, voice_embeddings: torch.Tensor) -> torch.Tensor:
    """1 - cosine, in [0, 2]. Direction: LOWER_IS_MATCH, the official submission direction."""
    return 1.0 - cosine_scores(face_embeddings, voice_embeddings)


# ---------------------------------------------------------------------------------------------
# Loss


@dataclass(frozen=True)
class ContrastiveResult:
    loss: torch.Tensor
    n_face_anchors: int     # usable face->voice anchors
    n_voice_anchors: int    # usable voice->face anchors


def _directional_supcon(similarity: torch.Tensor, positives: torch.Tensor, anchor_present: torch.Tensor,
                        candidate_present: torch.Tensor) -> tuple[torch.Tensor | None, int]:
    """Mean SupCon loss over usable anchors (rows), or None when there are none.

    An anchor is usable when it is present and has at least one present positive and at least
    one present negative among the candidates (columns). Without a negative the softmax is
    constant and the anchor carries no learning signal, so it is left out rather than averaged in.
    """
    columns = candidate_present.nonzero(as_tuple=True)[0]
    rows = anchor_present.nonzero(as_tuple=True)[0]
    if rows.numel() == 0 or columns.numel() == 0:
        return None, 0
    sim = similarity[rows][:, columns]
    pos = positives[rows][:, columns]
    usable = pos.any(dim=1) & (~pos).any(dim=1)
    if not usable.any():
        return None, 0
    sim, pos = sim[usable], pos[usable].float()
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    per_anchor = -(log_prob * pos).sum(dim=1) / pos.sum(dim=1)
    return per_anchor.mean(), int(usable.sum())


def symmetric_contrastive_loss(face: torch.Tensor, voice: torch.Tensor, targets: torch.Tensor,
                               logit_scale: torch.Tensor | float, face_present: torch.Tensor | None = None,
                               voice_present: torch.Tensor | None = None) -> ContrastiveResult:
    """Symmetric cross-modal supervised contrastive loss (see module docstring).

    `face` and `voice` are [B, d] unit vectors; row i of each belongs to identity `targets[i]`.
    `face_present` / `voice_present` mark rows whose modality exists ([B] bool, default all).
    A missing face cannot be an anchor in face->voice nor a candidate in voice->face, and
    likewise for voices. With no usable anchor in either direction the loss is a zero that is
    still connected to the graph. With one usable direction only that direction is averaged.
    """
    if face.dim() != 2 or face.shape != voice.shape:
        raise ValueError("face and voice must be [B, d] tensors of equal shape.")
    if targets.dim() != 1 or targets.size(0) != face.size(0):
        raise ValueError("targets must be [B].")
    b = face.size(0)
    device = face.device
    face_present = torch.ones(b, dtype=torch.bool, device=device) if face_present is None else face_present.to(device)
    voice_present = torch.ones(b, dtype=torch.bool, device=device) if voice_present is None else voice_present.to(device)
    targets = targets.to(device)
    similarity = logit_scale * face @ voice.T          # [faces, voices]
    positives = targets.unsqueeze(1) == targets.unsqueeze(0)
    f2v, n_f = _directional_supcon(similarity, positives, face_present, voice_present)
    v2f, n_v = _directional_supcon(similarity.T, positives.T, voice_present, face_present)
    parts = [part for part in (f2v, v2f) if part is not None]
    if not parts:
        zero = 0.0 * (face.sum() + voice.sum()) * (logit_scale if torch.is_tensor(logit_scale) else 1.0)
        return ContrastiveResult(zero, 0, 0)
    return ContrastiveResult(torch.stack(parts).mean(), n_f, n_v)


def unimodal_proxy_loss(embeddings: torch.Tensor, prototypes: torch.Tensor, targets: torch.Tensor,
                        scale: float) -> torch.Tensor:
    """Cross-entropy of scale * cos(embedding, prototype_c) for one modality."""
    logits = scale * F.normalize(embeddings, dim=1, eps=NORMALIZE_EPS) @ F.normalize(
        prototypes, dim=1, eps=NORMALIZE_EPS).T
    return F.cross_entropy(logits, targets)


def scv_loss(model: SCVModel, face: torch.Tensor, voice: torch.Tensor, targets: torch.Tensor, config: SCVConfig,
             face_present: torch.Tensor | None = None,
             voice_present: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
    """Full SCV objective on one batch; returns (loss, float statistics).

    Rows whose modality is missing may hold any finite placeholder: they are excluded through
    the masks and never reach a loss term.
    """
    face_emb, voice_emb = model(face, voice)
    stats: dict[str, float] = {}
    loss = face_emb.new_zeros(())
    if config.contrastive_weight > 0:
        con = symmetric_contrastive_loss(face_emb, voice_emb, targets, model.logit_scale, face_present, voice_present)
        loss = loss + config.contrastive_weight * con.loss
        stats.update(con_loss=con.loss.item(), con_face_anchors=con.n_face_anchors,
                     con_voice_anchors=con.n_voice_anchors)
    if config.unimodal_weight > 0:
        fp = torch.ones_like(targets, dtype=torch.bool) if face_present is None else face_present.to(targets.device)
        vp = torch.ones_like(targets, dtype=torch.bool) if voice_present is None else voice_present.to(targets.device)
        terms = []
        if fp.any():
            terms.append(unimodal_proxy_loss(face_emb[fp], model.face_prototypes, targets[fp], model.unimodal_scale))
        if vp.any():
            terms.append(unimodal_proxy_loss(voice_emb[vp], model.voice_prototypes, targets[vp], model.unimodal_scale))
        if terms:
            uni = torch.stack(terms).mean()
            loss = loss + config.unimodal_weight * uni
            stats["uni_loss"] = uni.item()
    with torch.no_grad():
        both = torch.ones_like(targets, dtype=torch.bool)
        if face_present is not None:
            both &= face_present.to(targets.device)
        if voice_present is not None:
            both &= voice_present.to(targets.device)
        if both.any():
            cos = face_emb[both] @ voice_emb[both].T
            same = targets[both].unsqueeze(1) == targets[both].unsqueeze(0)
            stats["batch_pos_cos"] = cos[same].mean().item()
            if (~same).any():
                stats["batch_neg_cos"] = cos[~same].mean().item()
    stats["temperature"] = model.temperature
    stats["loss"] = loss.item()
    return loss, stats
