"""Speaker-disjoint data preparation and local validation for SCV.

Reuses the established split (`splits.speaker_disjoint_split`, stratified by gender) and the
established local pairs (`splits.build_local_pairs`), so SCV's local EERs are computed on
exactly the pairs the FOP/A1/A2/A3 runs used for the same seeds. Only the English training
list is read; official development and evaluation lists never reach selection.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

from .data import TrainingSet
from .eer import HIGHER_IS_MATCH, compute_eer
from .scv import SCVModel, cosine_scores
from .scv_config import SCVConfig
from .splits import LocalPairs, build_local_pairs, contiguous_targets, speaker_disjoint_split, split_rows


class SpeakerLeakageError(ValueError):
    """An identity appears on both sides of the train/validation split."""


@dataclass
class SCVData:
    train_face: torch.Tensor
    train_voice: torch.Tensor
    train_targets: torch.Tensor      # contiguous 0..C-1
    train_genders: torch.Tensor      # gender codes; used by the sampler only
    train_speaker_ids: np.ndarray
    val_face: torch.Tensor
    val_voice: torch.Tensor
    val_speaker_ids: np.ndarray
    local_pairs: dict[str, LocalPairs]
    class_mapping: dict[int, int]
    train_speakers: tuple[str, ...]
    val_speakers: tuple[str, ...]
    gender_codes: dict[str, int]
    # Rows whose exact face or voice vector also occurs on the other side of the split.
    cross_split_duplicate_face_rows: int
    cross_split_duplicate_voice_rows: int


def assert_speaker_disjoint(train_speakers, val_speakers, train_row_speakers=None, val_row_speakers=None) -> None:
    """Raise SpeakerLeakageError if any identity is on both sides, by list or by row."""
    shared = set(map(str, train_speakers)) & set(map(str, val_speakers))
    if shared:
        raise SpeakerLeakageError(f"Speakers in both train and validation: {sorted(shared)}.")
    if train_row_speakers is not None and val_row_speakers is not None:
        shared = set(map(str, np.unique(train_row_speakers))) & set(map(str, np.unique(val_row_speakers)))
        if shared:
            raise SpeakerLeakageError(f"Rows of these speakers are on both sides: {sorted(shared)}.")
        if not set(map(str, np.unique(train_row_speakers))) <= set(map(str, train_speakers)):
            raise SpeakerLeakageError("A training row belongs to a speaker outside the training list.")
        if not set(map(str, np.unique(val_row_speakers))) <= set(map(str, val_speakers)):
            raise SpeakerLeakageError("A validation row belongs to a speaker outside the validation list.")


def _digests(values: np.ndarray) -> list[bytes]:
    return [hashlib.blake2b((row + 0.0).tobytes(), digest_size=16).digest() for row in values]


def _cross_duplicates(train: np.ndarray, val: np.ndarray) -> int:
    seen = set(_digests(train))
    return sum(d in seen for d in _digests(val))


def prepare_scv_data(training: TrainingSet, genders: dict[str, str], config: SCVConfig) -> SCVData:
    split = speaker_disjoint_split(training.speaker_ids, genders, config.val_fraction, config.split_seed,
                                   config.min_val_samples_per_speaker)
    train_rows, val_rows = split_rows(training.speaker_ids, split)
    train_ids, val_ids = training.speaker_ids[train_rows], training.speaker_ids[val_rows]
    assert_speaker_disjoint(split.train_speakers, split.val_speakers, train_ids, val_ids)

    targets, mapping = contiguous_targets(training.class_index[train_rows])
    # Each contiguous target must be exactly one speaker, or a "negative" could be the same person.
    if not len(set(zip(targets.tolist(), train_ids.tolist()))) == len(set(targets.tolist())) == len(set(train_ids.tolist())):
        raise ValueError("Training class indices and speakers are not one-to-one.")
    # Plain str keys: numpy strings would make checkpoints unloadable with weights_only=True.
    codes = {str(g): k for k, g in enumerate(sorted({str(v) for v in genders.values()}))}
    train_genders = torch.tensor([codes[str(genders[str(s)])] for s in train_ids], dtype=torch.long)
    return SCVData(
        train_face=torch.from_numpy(training.face[train_rows]),
        train_voice=torch.from_numpy(training.voice[train_rows]),
        train_targets=torch.from_numpy(targets),
        train_genders=train_genders,
        train_speaker_ids=train_ids,
        val_face=torch.from_numpy(training.face[val_rows]),
        val_voice=torch.from_numpy(training.voice[val_rows]),
        val_speaker_ids=val_ids,
        local_pairs={
            "local_standard_english": build_local_pairs(val_ids, genders, config.local_pairs_seed,
                                                        same_gender_negatives=False),
            "local_gender_english": build_local_pairs(val_ids, genders, config.local_pairs_seed + 1,
                                                      same_gender_negatives=True),
        },
        class_mapping=mapping,
        train_speakers=split.train_speakers,
        val_speakers=split.val_speakers,
        gender_codes=codes,
        cross_split_duplicate_face_rows=_cross_duplicates(training.face[train_rows], training.face[val_rows]),
        cross_split_duplicate_voice_rows=_cross_duplicates(training.voice[train_rows], training.voice[val_rows]),
    )


@torch.no_grad()
def embed_rows(model: SCVModel, face: torch.Tensor, voice: torch.Tensor, batch_size: int,
               device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Embed each modality on its own. Valid for SCV because the towers do not interact."""
    model.eval()
    f = [model.embed_face(face[s:s + batch_size].to(device)).cpu() for s in range(0, face.size(0), batch_size)]
    v = [model.embed_voice(voice[s:s + batch_size].to(device)).cpu() for s in range(0, voice.size(0), batch_size)]
    return torch.cat(f), torch.cat(v)


def _dprime(positive: np.ndarray, negative: np.ndarray) -> float:
    spread = np.sqrt((positive.var() + negative.var()) / 2.0)
    return float((positive.mean() - negative.mean()) / spread) if spread > 0 else float("nan")


@torch.no_grad()
def validate_scv(model: SCVModel, data: SCVData, config: SCVConfig, device: torch.device) -> dict:
    """Local EERs on validation speakers (cosine, HIGHER_IS_MATCH) and their mean for selection."""
    face_emb, voice_emb = embed_rows(model, data.val_face, data.val_voice, config.eval_batch_size, device)
    out: dict[str, float] = {}
    eers = []
    for key, pairs in data.local_pairs.items():
        scores = cosine_scores(face_emb[pairs.face_rows], voice_emb[pairs.voice_rows]).numpy()
        labels = np.asarray(pairs.labels)
        eer = compute_eer(scores, labels, score_direction=HIGHER_IS_MATCH).eer_percent
        out[f"{key}_eer_percent"] = eer
        out[f"{key}_dprime"] = _dprime(scores[labels == 1], scores[labels == 0])
        eers.append(eer)
    out["selection_eer_percent"] = float(np.mean(eers))
    return out


def windowed_selection(values: list[float], window: int) -> float | None:
    """Mean of the last `window` values, or None until `window` values exist.

    Partial windows are not eligible: early epochs would otherwise be judged on fewer, noisier
    values than later ones.
    """
    if window < 1:
        raise ValueError("window must be at least 1.")
    if len(values) < window:
        return None
    return float(np.mean(values[-window:]))
