"""Experiment A1: a ranking loss that directly compares face-voice pairs.

For each usable batch row i, with j and k drawn from other identities:

    L_pair = 1/2 * mean[ max(0, m + d(f_i, v_i) - d(f_i, v_j))
                       + max(0, m + d(f_i, v_i) - d(f_k, v_i)) ]

d is the Euclidean distance that `match_scores` uses for scoring, on the same
embeddings, so training and scoring cannot drift apart.

Negatives come from the current batch. FOP embeds each modality independently of
its partner, so no extra forward pass is needed, and BatchNorm and dropout see
exactly what the baseline shows them. See docs/ARCHITECTURE.md.

Sampling uses only the caller's generator, never the global random state, so
turning this loss on changes neither batch order nor dropout masks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F

from .model import match_scores

# Attempts at giving each row a negative no other row has taken, before allowing reuse.
_REUSE_FREE_ROUNDS = 3


@dataclass(frozen=True)
class NegativeSample:
    """Batch row indices, all the same length. Row i of the sample is (anchor, j, k)."""

    anchors: torch.Tensor
    voice_negatives: torch.Tensor
    face_negatives: torch.Tensor


class PairLoss(NamedTuple):
    loss: torch.Tensor
    active_fraction: float


def _uniform_choice(allowed: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Pick one allowed column per row, uniformly. Rows with none return an arbitrary column."""
    scores = torch.rand(allowed.shape, generator=generator)
    return scores.masked_fill(~allowed, -1.0).argmax(dim=1)


def _stratified_candidates(different: torch.Tensor, same_gender: torch.Tensor, fraction: float,
                           generator: torch.Generator) -> torch.Tensor:
    """Limit each row to same-gender rows with probability `fraction`, else cross-gender rows.

    A row whose chosen group is empty uses the other group, so a negative is only
    missing when the batch holds no other identity at all.
    """
    wants_same = (torch.rand(different.size(0), generator=generator) < fraction).unsqueeze(1)
    same, cross = different & same_gender, different & ~same_gender
    wanted = torch.where(wants_same, same, cross)
    fallback = torch.where(wants_same, cross, same)
    return torch.where(wanted.any(dim=1, keepdim=True), wanted, fallback)


def _draw_rows(candidates: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Choose one candidate per row, preferring columns no other row has. -1 means no candidate."""
    n = candidates.size(0)
    chosen = torch.full((n,), -1, dtype=torch.long)
    unused = torch.ones(n, dtype=torch.bool)
    for _ in range(_REUSE_FREE_ROUNDS):
        allowed = candidates & unused.unsqueeze(0) & (chosen < 0).unsqueeze(1)
        rows = allowed.any(dim=1).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            break
        picks = _uniform_choice(allowed, generator)[rows]
        # Rows wanting the same column: whichever row is stored here keeps it.
        winner = torch.full((n,), -1, dtype=torch.long)
        winner[picks] = rows
        kept = winner[picks] == rows
        chosen[rows[kept]] = picks[kept]
        unused[picks[kept]] = False
    remaining = (chosen < 0) & candidates.any(dim=1)
    if remaining.any():
        chosen[remaining] = _uniform_choice(candidates, generator)[remaining]
    return chosen


def sample_negatives(targets: torch.Tensor, genders: torch.Tensor, same_gender_fraction: float,
                     generator: torch.Generator) -> NegativeSample:
    """Sample one mismatched voice row and one mismatched face row per batch row.

    `targets` holds one identity per row and `genders` one gender code per row, both
    on CPU. Negatives always come from another identity, which also rules out self
    pairs. Where the batch allows it, j differs from k and is not reused by other
    rows. Rows with no other identity in the batch are left out.
    """
    if targets.dim() != 1 or targets.shape != genders.shape:
        raise ValueError("targets and genders must be one-dimensional and of equal length.")
    if not 0.0 <= same_gender_fraction <= 1.0:
        raise ValueError("same_gender_fraction must be between 0 and 1.")
    different = targets.unsqueeze(1) != targets.unsqueeze(0)
    same_gender = genders.unsqueeze(1) == genders.unsqueeze(0)
    usable = different.any(dim=1)

    voice_negatives = _draw_rows(
        _stratified_candidates(different, same_gender, same_gender_fraction, generator), generator)

    face_candidates = _stratified_candidates(different, same_gender, same_gender_fraction, generator)
    rows = usable.nonzero(as_tuple=True)[0]
    without_j = face_candidates.clone()
    without_j[rows, voice_negatives[rows]] = False
    face_candidates = torch.where(without_j.any(dim=1, keepdim=True), without_j, face_candidates)
    face_negatives = _draw_rows(face_candidates, generator)

    return NegativeSample(rows, voice_negatives[rows], face_negatives[rows])


def same_gender_fraction(negatives: NegativeSample, genders: torch.Tensor) -> float:
    """Return the share of all sampled negatives, of either modality, matching the anchor's gender."""
    if negatives.anchors.numel() == 0:
        return 0.0
    anchor = genders[negatives.anchors]
    matches = (genders[negatives.voice_negatives] == anchor).sum() + (genders[negatives.face_negatives] == anchor).sum()
    return matches.item() / (2 * anchor.numel())


def pairwise_ranking_loss(face: torch.Tensor, voice: torch.Tensor, negatives: NegativeSample,
                          margin: float) -> PairLoss:
    """Compute L_pair and the share of hinge terms that are active.

    `face` and `voice` are the embeddings used for scoring, row-aligned so that
    (face[i], voice[i]) is a matching pair. A batch with no usable row gives a loss
    of zero that is still connected to the graph.
    """
    anchors = negatives.anchors.to(face.device)
    if anchors.numel() == 0:
        return PairLoss(0.0 * (face.sum() + voice.sum()), 0.0)
    voice_negatives = negatives.voice_negatives.to(face.device)
    face_negatives = negatives.face_negatives.to(face.device)

    # match_scores returns -d, so "- d(negative)" is "+ match_scores(negative)".
    positive_distance = -match_scores(face[anchors], voice[anchors])
    wrong_voice = F.relu(margin + positive_distance + match_scores(face[anchors], voice[voice_negatives]))
    wrong_face = F.relu(margin + positive_distance + match_scores(face[face_negatives], voice[anchors]))

    active = ((wrong_voice > 0).float().mean() + (wrong_face > 0).float().mean()) / 2.0
    return PairLoss(0.5 * (wrong_voice + wrong_face).mean(), active.item())


def interacting_pairwise_ranking_loss(face: torch.Tensor, voice: torch.Tensor, face_branch: torch.Tensor,
                                      voice_branch: torch.Tensor, pair_embeddings, negatives: NegativeSample,
                                      margin: float) -> PairLoss:
    """L_pair for a model whose embeddings depend on both members of a pair (experiment A2).

    `face` and `voice` are the scored embeddings of the real, matching rows. For a
    negative pair the two branch outputs are first sent through `pair_embeddings`,
    which applies the cross-modal interaction, and only then compared. Comparing
    embeddings that were made with their own partners would score pairs the model
    never sees at inference.
    """
    anchors = negatives.anchors.to(face.device)
    if anchors.numel() == 0:
        return PairLoss(0.0 * (face.sum() + voice.sum()), 0.0)
    voice_negatives = negatives.voice_negatives.to(face.device)
    face_negatives = negatives.face_negatives.to(face.device)

    positive_distance = -match_scores(face[anchors], voice[anchors])
    # (face i, voice j) and (face k, voice i), each through the interaction as a pair.
    wrong_voice_pair = pair_embeddings(face_branch[anchors], voice_branch[voice_negatives])
    wrong_face_pair = pair_embeddings(face_branch[face_negatives], voice_branch[anchors])
    wrong_voice = F.relu(margin + positive_distance + match_scores(*wrong_voice_pair))
    wrong_face = F.relu(margin + positive_distance + match_scores(*wrong_face_pair))

    active = ((wrong_voice > 0).float().mean() + (wrong_face > 0).float().mean()) / 2.0
    return PairLoss(0.5 * (wrong_voice + wrong_face).mean(), active.item())
