"""Experiment A3: a low-capacity shared-space model on PCA-reduced features.

FOP embeds the supplied features with wide ReLU branches and scores the two branch
outputs. A3 replaces that with the smallest model that can still be trained:

    preprocessing (fixed, fitted on training rows only, stored as buffers)
        face : x -> sqrt(max(x, 0)) -> subtract training mean -> PCA to 256 -> L2 normalise
        voice: x ->                    subtract training mean -> PCA to 128 -> L2 normalise
    embedding (trained, bias-free)
        e_m = normalise( W_m . dropout(x_m) ),  W_face: 256 -> 128,  W_voice: 128 -> 128
    classifier (trained, shared by both modalities, bias-free, cosine, fixed scale)
        logits_m = s * e_m . normalise(prototypes)^T,  s = 10

Scoring is unchanged: the negative Euclidean distance between the two embeddings,
which on unit vectors ranks exactly like cosine similarity.

Losses (see `a3_loss`). With CE_m the cross-entropy of modality m's logits:

    L0 = 1/2 (CE_face + CE_voice)
    L1 = L0 + w_pair  * L_pair        (the A1 ranking loss, margin 0.2)
    L2 = L1 + w_align * L_align       L_align = mean_i ||e_face,i - e_voice,i||^2

Preprocessing buffers live in the model's state dict, so a checkpoint is
self-contained and `score_dev`, `submission` and `package_submission` need nothing
else. See versions/04_a3_cosine_shared/README.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .eer import HIGHER_IS_MATCH, compute_eer
from .model import match_scores
from .pairwise import NegativeSample, pairwise_ranking_loss, same_gender_fraction, sample_negatives
from .splits import build_local_pairs

# Smallest norm used when normalising, so an all-zero row stays finite.
NORMALIZE_EPS = 1e-6
A3_LOSS_VARIANTS = ("L0", "L1", "L2")


@dataclass(frozen=True)
class PreprocessingFit:
    """Means and PCA bases, in float64, as fitted on a set of training rows."""

    face_mean: torch.Tensor        # [face_dim], mean of the square-rooted face features
    face_components: torch.Tensor  # [face_dim, face_pca_dim]
    voice_mean: torch.Tensor       # [voice_dim]
    voice_components: torch.Tensor # [voice_dim, voice_pca_dim]


def _pca(rows: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the column mean and the top-k principal directions of `rows` ([n, d], float64).

    Directions are unwhitened and have unit norm. Each one's sign is fixed so that its
    largest-magnitude entry is positive, which makes the fit reproducible.
    """
    n, d = rows.shape
    if k < 1 or k > min(n - 1, d):
        raise ValueError(f"Cannot fit {k} components from {n} rows of dimension {d}.")
    if not torch.isfinite(rows).all():
        raise ValueError("PCA input contains non-finite values.")
    mean = rows.mean(dim=0)
    _, _, vh = torch.linalg.svd(rows - mean, full_matrices=False)
    components = vh[:k].T.contiguous()
    pivot = components.abs().argmax(dim=0)
    signs = torch.sign(components[pivot, torch.arange(k)])
    signs[signs == 0] = 1.0
    return mean, components * signs


def fit_preprocessing(face_rows: torch.Tensor, voice_rows: torch.Tensor, face_pca_dim: int,
                      voice_pca_dim: int) -> PreprocessingFit:
    """Fit both preprocessing stages independently, using only the rows passed in.

    The caller passes training rows after the speaker split. Nothing else is read, so
    validation, development and evaluation data cannot reach the fit.
    """
    if face_rows.dim() != 2 or voice_rows.dim() != 2 or face_rows.size(0) != voice_rows.size(0):
        raise ValueError("Face and voice rows must be 2-D with the same number of rows.")
    face = torch.sqrt(face_rows.double().clamp_min(0.0))
    face_mean, face_components = _pca(face, face_pca_dim)
    voice_mean, voice_components = _pca(voice_rows.double(), voice_pca_dim)
    return PreprocessingFit(face_mean, face_components, voice_mean, voice_components)


class CosineSharedModel(nn.Module):
    """The A3 model. `forward` returns (fused, logits, face_out, voice_out) like FOP.

    `face_out` and `voice_out` are the scored embeddings. `fused` and `logits` exist so
    the existing training, validation and scoring code keeps working: `fused` is the
    normalised sum of the two embeddings and `logits` its cosine-classifier output.
    The A3 losses do not use them.
    """

    def __init__(self, face_dim: int, voice_dim: int, n_classes: int, embed_dim: int = 128,
                 face_pca_dim: int = 256, voice_pca_dim: int = 128, classifier_scale: float = 10.0,
                 input_dropout: float = 0.5):
        super().__init__()
        if classifier_scale <= 0 or not 0.0 <= input_dropout < 1.0:
            raise ValueError("classifier_scale must be positive and input_dropout in [0, 1).")
        self.face_pca_dim, self.voice_pca_dim = face_pca_dim, voice_pca_dim
        self.classifier_scale, self.input_dropout = float(classifier_scale), float(input_dropout)
        # Preprocessing: buffers, not parameters, so no optimiser touches them.
        self.register_buffer("face_mean", torch.zeros(face_dim))
        self.register_buffer("face_components", torch.zeros(face_dim, face_pca_dim))
        self.register_buffer("voice_mean", torch.zeros(voice_dim))
        self.register_buffer("voice_components", torch.zeros(voice_dim, voice_pca_dim))
        self.register_buffer("preprocessing_fitted", torch.zeros((), dtype=torch.int64))
        # Trained parts, all bias-free.
        self.face_proj = nn.Linear(face_pca_dim, embed_dim, bias=False)
        self.voice_proj = nn.Linear(voice_pca_dim, embed_dim, bias=False)
        self.prototypes = nn.Parameter(torch.empty(n_classes, embed_dim))
        nn.init.xavier_uniform_(self.face_proj.weight)
        nn.init.xavier_uniform_(self.voice_proj.weight)
        nn.init.normal_(self.prototypes)

    @property
    def is_fitted(self) -> bool:
        return bool(self.preprocessing_fitted.item())

    def fit_preprocessing(self, face_rows: torch.Tensor, voice_rows: torch.Tensor) -> None:
        """Fit the preprocessing on these training rows and store it in the buffers."""
        fit = fit_preprocessing(face_rows, voice_rows, self.face_pca_dim, self.voice_pca_dim)
        for name, value in (("face_mean", fit.face_mean), ("face_components", fit.face_components),
                            ("voice_mean", fit.voice_mean), ("voice_components", fit.voice_components)):
            buffer = getattr(self, name)
            if buffer.shape != value.shape:
                raise ValueError(f"{name}: expected {tuple(buffer.shape)}, got {tuple(value.shape)}.")
            buffer.copy_(value.to(buffer.dtype))
        self.preprocessing_fitted.fill_(1)

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("The preprocessing has not been fitted: call fit_preprocessing with training "
                               "rows, or load a checkpoint.")

    def preprocess_face(self, face: torch.Tensor) -> torch.Tensor:
        """[B, face_dim] raw features to [B, face_pca_dim] unit vectors."""
        self._require_fitted()
        x = torch.sqrt(face.to(self.face_mean.dtype).clamp_min(0.0)) - self.face_mean
        return F.normalize(x @ self.face_components, dim=1, eps=NORMALIZE_EPS)

    def preprocess_voice(self, voice: torch.Tensor) -> torch.Tensor:
        """[B, voice_dim] raw features to [B, voice_pca_dim] unit vectors."""
        self._require_fitted()
        x = voice.to(self.voice_mean.dtype) - self.voice_mean
        return F.normalize(x @ self.voice_components, dim=1, eps=NORMALIZE_EPS)

    def embed_face(self, face: torch.Tensor) -> torch.Tensor:
        x = F.dropout(self.preprocess_face(face), p=self.input_dropout, training=self.training)
        return F.normalize(self.face_proj(x), dim=1, eps=NORMALIZE_EPS)

    def embed_voice(self, voice: torch.Tensor) -> torch.Tensor:
        x = F.dropout(self.preprocess_voice(voice), p=self.input_dropout, training=self.training)
        return F.normalize(self.voice_proj(x), dim=1, eps=NORMALIZE_EPS)

    def class_logits(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Cosine logits against the shared prototypes: s * cos(e, w_c). Same for both modalities."""
        e = F.normalize(embeddings, dim=1, eps=NORMALIZE_EPS)
        w = F.normalize(self.prototypes, dim=1, eps=NORMALIZE_EPS)
        return self.classifier_scale * e @ w.T

    def forward(self, face: torch.Tensor, voice: torch.Tensor):
        face_out, voice_out = self.embed_face(face), self.embed_voice(voice)
        fused = F.normalize(face_out + voice_out, dim=1, eps=NORMALIZE_EPS)
        return fused, self.class_logits(fused), face_out, voice_out


def a3_loss(model: CosineSharedModel, face: torch.Tensor, voice: torch.Tensor, targets: torch.Tensor, *,
            variant: str, pair_weight: float, align_weight: float, margin: float,
            negatives: NegativeSample | None = None) -> tuple[torch.Tensor, dict]:
    """Compute the A3 objective on one batch and return (loss, float statistics).

    Row i of `face` and `voice` is one matching pair of identity `targets[i]`. The
    pairwise term uses the same embeddings as the classifier, so scoring and training
    share one definition of distance.
    """
    if variant not in A3_LOSS_VARIANTS:
        raise ValueError(f"Unknown A3 loss variant: {variant!r}.")
    face_out, voice_out = model.embed_face(face), model.embed_voice(voice)
    face_logits, voice_logits = model.class_logits(face_out), model.class_logits(voice_out)
    face_ce, voice_ce = F.cross_entropy(face_logits, targets), F.cross_entropy(voice_logits, targets)
    classification = 0.5 * (face_ce + voice_ce)
    loss = classification
    stats = {"cls_loss": classification.item(), "face_ce": face_ce.item(), "voice_ce": voice_ce.item(),
             "face_accuracy": (face_logits.argmax(dim=1) == targets).float().mean().item(),
             "voice_accuracy": (voice_logits.argmax(dim=1) == targets).float().mean().item()}
    if variant in ("L1", "L2"):
        if negatives is None:
            raise ValueError(f"Variant {variant} needs sampled negatives.")
        pair = pairwise_ranking_loss(face_out, voice_out, negatives, margin)
        loss = loss + pair_weight * pair.loss
        stats.update(pair_loss=pair.loss.item(), pair_active_fraction=pair.active_fraction)
    if variant == "L2":
        align = (face_out - voice_out).pow(2).sum(dim=1).mean()
        loss = loss + align_weight * align
        stats["align_loss"] = align.item()
    return loss, stats


def train_one_epoch_cosine(model: CosineSharedModel, optimizer: torch.optim.Optimizer, prepared, config,
                           device: torch.device, generator: torch.Generator,
                           pair_generator: torch.Generator | None = None) -> dict:
    """One epoch of A3 training. Batches are formed exactly as for FOP (same generator, same drop rule)."""
    model.train()
    permutation = torch.randperm(prepared.train_targets.size(0), generator=generator)
    n_batches = permutation.size(0) // config.batch_size
    if n_batches == 0:
        raise ValueError("batch_size is larger than the training set.")
    variant = config.a3_loss
    use_pair = variant in ("L1", "L2")
    if use_pair and pair_generator is None:
        raise ValueError(f"Variant {variant} needs a pair_generator.")
    totals: dict[str, float] = {}
    for index in range(n_batches):
        rows = permutation[index * config.batch_size:(index + 1) * config.batch_size]
        targets = prepared.train_targets[rows].to(device)
        negatives, batch_genders = None, prepared.train_genders[rows]
        if use_pair:
            negatives = sample_negatives(prepared.train_targets[rows], batch_genders,
                                         config.pair_same_gender_fraction, pair_generator)
        loss, stats = a3_loss(model, prepared.train_face[rows].to(device), prepared.train_voice[rows].to(device),
                              targets, variant=variant, pair_weight=config.a3_pair_weight,
                              align_weight=config.a3_align_weight, margin=config.pair_margin, negatives=negatives)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        stats["loss"] = loss.item()
        stats["accuracy"] = 0.5 * (stats["face_accuracy"] + stats["voice_accuracy"])
        if use_pair:
            stats["pair_same_gender_fraction"] = same_gender_fraction(negatives, batch_genders)
        for name, value in stats.items():
            totals[name] = totals.get(name, 0.0) + value
    return {f"train_{name}": value / n_batches for name, value in totals.items()}


# ---------------------------------------------------------------------------------------------
# Diagnostics: collapse and overfitting indicators, computed from embeddings, never used to select.

def effective_rank(embeddings: torch.Tensor) -> float:
    """Participation ratio of the covariance spectrum: (sum of eigenvalues)^2 / sum of squares.

    1 means every embedding varies along one direction, and d means all d directions are used
    equally. Returns 0 for embeddings that do not vary at all.
    """
    x = embeddings.double()
    x = x - x.mean(dim=0, keepdim=True)
    eigenvalues = torch.linalg.svdvals(x).pow(2)
    total = eigenvalues.sum()
    if total <= 0:
        return 0.0
    return float(total.pow(2) / eigenvalues.pow(2).sum())


def mean_pairwise_cosine(embeddings: torch.Tensor) -> float:
    """Mean cosine over all pairs i != j of unit vectors, from ||sum||^2 without an n x n matrix."""
    e = F.normalize(embeddings.double(), dim=1, eps=NORMALIZE_EPS)
    n = e.size(0)
    return float((e.sum(dim=0).pow(2).sum() - n) / (n * (n - 1)))


def _dprime(positive: np.ndarray, negative: np.ndarray) -> float:
    spread = math.sqrt((positive.var() + negative.var()) / 2.0)
    return float((positive.mean() - negative.mean()) / spread) if spread > 0 else float("nan")


class A3Diagnostics:
    """Per-epoch indicators of embedding collapse, modality collapse and overfitting.

    Built once per run. Calling it puts the model in eval mode and returns floats keyed
    `diag_*`. None of them takes part in training or in checkpoint selection.
    """

    def __init__(self, prepared, config, max_train_rows: int = 2500):
        n = prepared.train_targets.size(0)
        stride = max(1, math.ceil(n / max_train_rows))
        self.prepared, self.config = prepared, config
        self.rows = torch.arange(0, n, stride)
        targets = prepared.train_targets[self.rows].numpy()
        codes = prepared.train_genders[self.rows].numpy()
        # Identities of the training subset, and pairs built like the validation pairs.
        self.pairs = build_local_pairs(targets, {str(int(t)): str(int(c)) for t, c in zip(targets, codes)},
                                       config.local_pairs_seed, same_gender_negatives=False)

    @torch.no_grad()
    def __call__(self, model: CosineSharedModel, device: torch.device) -> dict:
        p, batch = self.prepared, self.config.eval_batch_size
        model.eval()

        def embed(face, voice):
            f, v = [], []
            for start in range(0, face.size(0), batch):
                _, _, fb, vb = model(face[start:start + batch].to(device), voice[start:start + batch].to(device))
                f.append(fb.cpu()), v.append(vb.cpu())
            return torch.cat(f), torch.cat(v)

        out: dict[str, float] = {}
        # Modality-specific classification on training rows, in eval mode (no dropout).
        tf, tv = embed(p.train_face[self.rows], p.train_voice[self.rows])
        y = p.train_targets[self.rows]
        for name, e in (("face", tf), ("voice", tv)):
            logits = model.class_logits(e.to(device)).cpu()
            out[f"diag_train_{name}_accuracy"] = (logits.argmax(dim=1) == y).float().mean().item()
            out[f"diag_train_{name}_ce"] = F.cross_entropy(logits, y).item()
        # Cross-modal EER on training-speaker pairs: the memorisation probe to set against validation.
        scores = match_scores(tf[self.pairs.face_rows], tv[self.pairs.voice_rows]).numpy()
        out["diag_train_pairs_eer_percent"] = compute_eer(
            scores, self.pairs.labels, score_direction=HIGHER_IS_MATCH).eer_percent
        # Embedding geometry on validation speakers.
        vf, vv = embed(p.val_face, p.val_voice)
        for name, e in (("face", vf), ("voice", vv)):
            out[f"diag_val_{name}_effective_rank"] = effective_rank(e)
            out[f"diag_val_{name}_dim_std"] = e.std(dim=0).mean().item()
            out[f"diag_val_{name}_mean_pairwise_cos"] = mean_pairwise_cosine(e)
        out["diag_val_modality_gap"] = (vf.mean(dim=0) - vv.mean(dim=0)).norm().item()
        # Positive against negative cross-modal similarity on each validation list.
        for key, pairs in p.local_pairs.items():
            short = key.removeprefix("local_")
            f, v = vf[pairs.face_rows], vv[pairs.voice_rows]
            cosine = F.cosine_similarity(f, v).numpy()
            distance = (f - v).norm(dim=1).numpy()
            labels = np.asarray(pairs.labels).astype(bool)
            out[f"diag_{short}_pos_cos"], out[f"diag_{short}_neg_cos"] = float(cosine[labels].mean()), float(cosine[~labels].mean())
            out[f"diag_{short}_pos_distance"], out[f"diag_{short}_neg_distance"] = float(distance[labels].mean()), float(distance[~labels].mean())
            out[f"diag_{short}_dprime"] = _dprime(-distance[labels], -distance[~labels])
        return out
