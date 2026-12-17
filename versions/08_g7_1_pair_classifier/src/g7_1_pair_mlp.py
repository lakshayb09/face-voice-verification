"""G7.1: direct face-voice pair-verification MLP (VGGFace 4096-d + ECAPA 192-d), splits 1-4, seed 1.

Lives outside the FLAG repo and imports it read-only (run with python -B; sys.dont_write_bytecode is also set).
Reused unchanged from the repo: load_training_set(), read_gender_metadata(), prepare() (split + local trials),
speaker_disjoint_split()/split_rows(), set_seed(), evaluate_local() and compute_eer().

Subcommands
  verify            one-time data checks: raw-file SHA-256 vs the dedup manifest, hash => identical embedding rows,
                    per-split leakage checks and A1-control equivalence for splits 1-4. Writes data_verification.json.
  train --split S   train one split into a NEW directory (refuses an existing one). --max-epochs/--out for smoke tests.
  verify-run DIR    reload best.pt, re-score the exact trials, compare with the logged best (tol 1e-4).
  smoke-compare A B compare two smoke runs (metrics, pair hashes, weights) and write the result.
  evaluate          per-split breakdowns for the 4 runs and comparison with the audited references.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # required for deterministic cuBLAS

REPO = Path(r"<PROJECT_ROOT>")
DATA_ROOT = Path(r"D:\FLAG2027")
RAW_ROOT = DATA_ROOT / "train_set" / "train_set"
WORK = Path(r"D:\FLAG2027_work")
G7 = WORK / "runs" / "g7_1_pair_mlp"
MANIFEST = WORK / "manifests" / "train_dedup_v1" / "train_full_manifest.csv"
A1_CONTROL = REPO / "runs" / "a1_pair"
G6_EVAL = WORK / "runs" / "g6_a1_resnet293_seed1" / "g6_evaluation.json"
G6B_EVAL = WORK / "runs" / "g6b_seed_replication" / "g6b_evaluation.json"
SPLITS = (1, 2, 3, 4)

sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from flag2027.config import TrainConfig  # noqa: E402
from flag2027.data import load_training_set, read_gender_metadata, read_train_list  # noqa: E402
from flag2027.eer import HIGHER_IS_MATCH, compute_eer  # noqa: E402
from flag2027.evaluation import evaluate_local  # noqa: E402
from flag2027.paths import DatasetPaths  # noqa: E402
from flag2027.splits import speaker_disjoint_split, split_rows  # noqa: E402
from flag2027.train import prepare, set_seed  # noqa: E402

# ---------------------------------------------------------------- audited references (second audit, 2026-11-09)
AUDIT_VAL_SPEAKERS = {
    1: "id002 id007 id010 id020 id025 id033 id034 id044 id047 id053 id055 id062 id066 id068".split(),
    2: "id009 id014 id020 id024 id029 id031 id039 id041 id044 id047 id050 id060 id063 id066".split(),
    3: "id003 id007 id009 id010 id012 id022 id029 id035 id047 id053 id063 id064 id066 id070".split(),
    4: "id001 id002 id003 id010 id020 id021 id026 id028 id031 id036 id048 id057 id060 id062".split(),
}
AUDIT_TRIAL_COUNTS = {1: 1545, 2: 1391, 3: 1369, 4: 1560}  # genuine = impostor, each condition
# HISTORICAL: reference values and preset acceptance thresholds as fixed when G7.1 was run (2026-11). Kept so the record of
# that experiment stays accurate. They are not the results reported for this project; see docs/RESULTS.md.
REF_A1_S1 = {1: 27.06, 2: 33.64, 3: 29.29, 4: 27.05}
REF_A3_S1 = {1: 29.71, 2: 34.65, 3: 26.19, 4: 29.01}
REF_FUSION = {1: 26.44, 2: 31.42, 3: 25.49, 4: 26.92}
REF_A1_3SEED = {1: 28.50, 2: 31.67, 3: 27.19, 4: 28.23}
CRIT = {"sel_max": 27.90, "gen_max": 32.84, "excl_split2_max": 27.47, "wins_min": 3}


# ---------------------------------------------------------------- fixed configuration (approved, not tuned)
@dataclass(frozen=True)
class G7Config:
    split_seed: int
    seed: int = 1
    pair_sampling_seed: int = 1
    local_pairs_seed: int = 1
    train_pair_eval_seed: int = 1_000_001  # fixed held-in pair list for the memorisation diagnostic only
    val_fraction: float = 0.2
    min_val_samples_per_speaker: int = 20
    face_dim: int = 4096
    voice_dim: int = 192
    proj_dim: int = 128
    hidden_dim: int = 128
    face_input_dropout: float = 0.5
    interaction_dropout: float = 0.3
    optimizer: str = "AdamW"
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    batch_size: int = 256
    max_epochs: int = 300
    patience: int = 30
    min_delta_percent: float = 0.05
    same_gender_impostor_fraction: float = 0.5
    score: str = "raw_logit_higher_is_match"


def repo_config(c: G7Config) -> TrainConfig:
    """The repo TrainConfig used only for prepare(): split + trials. Model fields are irrelevant to prepare()."""
    return TrainConfig(seed=c.seed, split_seed=c.split_seed, local_pairs_seed=c.local_pairs_seed,
                       val_fraction=c.val_fraction, min_val_samples_per_speaker=c.min_val_samples_per_speaker)


# ---------------------------------------------------------------- model
class PairMLP(nn.Module):
    def __init__(self, c: G7Config):
        super().__init__()
        self.face = nn.Sequential(nn.Dropout(c.face_input_dropout), nn.Linear(c.face_dim, c.proj_dim),
                                  nn.LayerNorm(c.proj_dim), nn.GELU())
        self.voice = nn.Sequential(nn.Linear(c.voice_dim, c.proj_dim), nn.LayerNorm(c.proj_dim), nn.GELU())
        self.head = nn.Sequential(nn.Linear(4 * c.proj_dim, c.hidden_dim), nn.GELU(),
                                  nn.Dropout(c.interaction_dropout), nn.Linear(c.hidden_dim, 1))

    def forward(self, face, voice):
        f = self.face(F.normalize(face, dim=1))
        v = self.voice(F.normalize(voice, dim=1))
        h = torch.cat([f, v, (f - v).abs(), f * v], dim=1)
        return self.head(h).squeeze(1)  # raw logit; sigmoid only inside BCEWithLogitsLoss


# ---------------------------------------------------------------- helpers
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def arr_sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def eer(scores, labels):
    return float(compute_eer(scores, labels, score_direction=HIGHER_IS_MATCH).eer_percent)


def dprime(p, n):
    return float((p.mean() - n.mean()) / np.sqrt(0.5 * (p.var() + n.var())))


def write_new(path: Path, text: str):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.write_text(text, encoding="utf-8")


def deterministic_setup(seed):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    set_seed(seed)


# ---------------------------------------------------------------- data
def load_all():
    paths = DatasetPaths(DATA_ROOT)
    training = load_training_set(paths)  # repo loader: row-validated against the list
    genders = read_gender_metadata(paths.gender_metadata)
    records = read_train_list(paths.train_list)
    man = list(csv.DictReader(open(MANIFEST, newline="", encoding="utf-8")))
    if len(man) != len(records):
        raise RuntimeError("manifest row count differs from the training list")
    for i, (m, r) in enumerate(zip(man, records)):
        if (int(m["line_no"]) != i or m["key"] != r.key or m["speaker_id"] != r.speaker_id
                or m["face_path"] != r.face_path or m["voice_path"] != r.voice_path
                or int(m["class_index"]) != r.class_index):
            raise RuntimeError(f"manifest row {i} disagrees with the training list")
    face_hash = np.array([m["face_sha256"] for m in man])
    voice_hash = np.array([m["voice_sha256"] for m in man])
    if not (np.isfinite(training.face).all() and np.isfinite(training.voice).all()):
        raise RuntimeError("non-finite feature values")
    return training, genders, face_hash, voice_hash, records


def hash_consistency(training, face_hash, voice_hash):
    """Identical file hash => identical embedding row, and no hash shared across identities."""
    out = {}
    for name, hashes, feats in (("face", face_hash, training.face), ("voice", voice_hash, training.voice)):
        bad_rows = bad_ids = 0
        first = {}
        for i, h in enumerate(hashes):
            if h in first:
                j = first[h]
                bad_rows += int(not np.array_equal(feats[i], feats[j]))
                bad_ids += int(training.speaker_ids[i] != training.speaker_ids[j])
            else:
                first[h] = i
        out[name] = {"unique_files": len(first), "rows": len(hashes), "hash_dup_with_different_embedding": bad_rows,
                     "hash_dup_across_identities": bad_ids,
                     "unique_embedding_rows": int(len(np.unique(feats, axis=0)))}
        if bad_rows or bad_ids:
            raise RuntimeError(f"{name}: hash/embedding inconsistency {out[name]}")
    return out


def split_rows_for(training, genders, c: G7Config):
    split = speaker_disjoint_split(training.speaker_ids, genders, c.val_fraction, c.split_seed,
                                   c.min_val_samples_per_speaker)
    train_rows, val_rows = split_rows(training.speaker_ids, split)
    return split, train_rows, val_rows


def check_split(training, genders, face_hash, voice_hash, c: G7Config):
    """Leakage, audit and A1-control equivalence checks for one split. Returns (prepared, train_rows, report)."""
    s = c.split_seed
    prepared = prepare(training, genders, repo_config(c))
    split, train_rows, val_rows = split_rows_for(training, genders, c)
    rep = {"split": s}
    assert list(prepared.val_speakers) == AUDIT_VAL_SPEAKERS[s], "val speakers differ from audit"
    assert len(prepared.train_speakers) == 56 and len(prepared.val_speakers) == 14
    assert not set(prepared.train_speakers) & set(prepared.val_speakers)
    assert torch.equal(prepared.train_face, torch.from_numpy(training.face[train_rows]))
    assert torch.equal(prepared.train_voice, torch.from_numpy(training.voice[train_rows]))
    assert torch.equal(prepared.val_face, torch.from_numpy(training.face[val_rows]))
    assert torch.equal(prepared.val_voice, torch.from_numpy(training.voice[val_rows]))
    # cross-split duplicate leakage: no file hash and no embedding row shared by train and validation rows
    for name, hashes, feats in (("face", face_hash, training.face), ("voice", voice_hash, training.voice)):
        shared = set(hashes[train_rows]) & set(hashes[val_rows])
        assert not shared, f"{name} file shared across the split boundary"
        tr = {feats[i].tobytes() for i in train_rows}
        assert not any(feats[i].tobytes() in tr for i in val_rows), f"{name} embedding shared across the boundary"
    rep["leakage"] = "none (file hashes and embedding rows disjoint)"
    # trials: audit counts
    for key, p in prepared.local_pairs.items():
        n_pos = int((p.labels == 1).sum()); n_neg = int((p.labels == 0).sum())
        assert n_pos == n_neg == AUDIT_TRIAL_COUNTS[s], f"{key} counts {n_pos}/{n_neg}"
        rep[f"{key}_n_genuine"] = n_pos; rep[f"{key}_n_impostor"] = n_neg
    # A1 control equivalence: its saved config through the same repo prepare(), and its checkpoint's split
    cdir = A1_CONTROL / f"split{s}_seed1_w1_m0.2_lr1e-4"
    ccfg = TrainConfig.from_dict(json.loads((cdir / "config.json").read_text()))
    cprep = prepare(training, genders, ccfg)
    state = torch.load(cdir / "best.pt", map_location="cpu", weights_only=False)
    assert state["val_speakers"] == list(prepared.val_speakers) == list(cprep.val_speakers)
    assert state["train_speakers"] == list(prepared.train_speakers)
    assert torch.equal(prepared.val_face, cprep.val_face) and torch.equal(prepared.val_voice, cprep.val_voice)
    for key in ("local_standard_english", "local_gender_english"):
        a, b = prepared.local_pairs[key], cprep.local_pairs[key]
        for f in ("voice_rows", "face_rows", "labels"):
            assert np.array_equal(getattr(a, f), getattr(b, f)), f"{key}.{f} differs from A1 control"
        rep[f"{key}_sha256"] = arr_sha(a.voice_rows, a.face_rows, a.labels)
    rep["a1_control_dir"] = str(cdir)
    rep["a1_control_equivalent"] = True
    rep["val_tensors_sha256"] = arr_sha(prepared.val_face, prepared.val_voice)
    return prepared, train_rows, rep


# ---------------------------------------------------------------- pair construction
class PairSampler:
    """Voice-anchored balanced pairs over unique files of the 56 training identities."""

    def __init__(self, training, genders, face_hash, voice_hash, train_rows, val_speakers, c: G7Config):
        self.c = c
        spk = training.speaker_ids
        self.val_speakers = set(val_speakers)
        # representative row = first training row with that hash (rows ascending => deterministic)
        self.voice_anchor_rows = []
        seen_v = set()
        faces_by_spk: dict[str, list[int]] = {}
        seen_f = set()
        for r in train_rows:
            r = int(r)
            if voice_hash[r] not in seen_v:
                seen_v.add(voice_hash[r]); self.voice_anchor_rows.append(r)
            if face_hash[r] not in seen_f:
                seen_f.add(face_hash[r]); faces_by_spk.setdefault(str(spk[r]), []).append(r)
        self.voice_anchor_rows = np.array(self.voice_anchor_rows, dtype=np.int64)
        self.speakers = sorted(faces_by_spk)
        assert len(self.speakers) == 56 and not set(self.speakers) & self.val_speakers
        self.faces_by_spk = {k: np.array(v, dtype=np.int64) for k, v in faces_by_spk.items()}
        self.spk = spk; self.genders = genders; self.face_hash = face_hash; self.voice_hash = voice_hash
        self.same_gender_others = {s: [o for o in self.speakers if o != s and genders[o] == genders[s]]
                                   for s in self.speakers}
        self.any_others = {s: [o for o in self.speakers if o != s] for s in self.speakers}
        anchors_per = {}
        for r in self.voice_anchor_rows:
            anchors_per[str(spk[r])] = anchors_per.get(str(spk[r]), 0) + 1
        self.anchors_per_identity = dict(sorted(anchors_per.items()))
        self.unique_faces_per_identity = {k: int(len(v)) for k, v in sorted(self.faces_by_spk.items())}

    def _pick(self, n, gen):
        return int(torch.randint(n, (1,), generator=gen).item())

    def sample(self, gen: torch.Generator):
        n = len(self.voice_anchor_rows)
        same_mask = np.zeros(n, dtype=bool)
        same_mask[torch.randperm(n, generator=gen).numpy()[: n // 2]] = True  # exactly half same-gender impostors
        v_rows, f_rows, labels, kinds = [], [], [], []
        for a, vr in enumerate(self.voice_anchor_rows):
            s = str(self.spk[vr])
            own = self.faces_by_spk[s]
            g_face = int(own[self._pick(len(own), gen)])
            pool = self.same_gender_others[s] if same_mask[a] else self.any_others[s]
            o = pool[self._pick(len(pool), gen)]
            of = self.faces_by_spk[o]
            i_face = int(of[self._pick(len(of), gen)])
            v_rows += [int(vr), int(vr)]; f_rows += [g_face, i_face]; labels += [1, 0]
            kinds += [0, 1 if same_mask[a] else 2]
        v_rows = np.array(v_rows); f_rows = np.array(f_rows); labels = np.array(labels, dtype=np.float32)
        order = torch.randperm(len(labels), generator=gen).numpy()
        v_rows, f_rows, labels, kinds = v_rows[order], f_rows[order], labels[order], np.array(kinds)[order]
        self.check(v_rows, f_rows, labels)
        imp = labels == 0
        sg = np.array([self.genders[str(self.spk[f])] == self.genders[str(self.spk[v])] for v, f in zip(v_rows, f_rows)])
        stats = {"n_pairs": int(len(labels)), "n_genuine": int((labels == 1).sum()), "n_impostor": int(imp.sum()),
                 "impostor_same_gender_fraction": float(sg[imp].mean()),
                 "impostor_from_same_gender_policy": int((kinds == 1).sum()),
                 "genuine_same_row": int(((labels == 1) & (v_rows == f_rows)).sum()),
                 "pair_list_sha256": arr_sha(v_rows.astype(np.int64), f_rows.astype(np.int64), labels)}
        return v_rows, f_rows, labels, stats

    def check(self, v_rows, f_rows, labels):
        spk = self.spk
        assert not {str(spk[r]) for r in np.r_[v_rows, f_rows]} & self.val_speakers, "validation speaker in training pairs"
        same = spk[v_rows] == spk[f_rows]
        assert np.array_equal(same, labels == 1), "pair label disagrees with identity"
        keys = set(zip(self.face_hash[f_rows], self.voice_hash[v_rows]))
        assert len(keys) == len(labels), "duplicate (face hash, voice hash) pair within the epoch"
        assert (labels == 1).sum() == (labels == 0).sum()


# ---------------------------------------------------------------- scoring
@torch.no_grad()
def logits(model, face, voice, device, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(face), bs):
        out.append(model(face[i:i + bs].to(device), voice[i:i + bs].to(device)).float().cpu())
    return torch.cat(out).numpy().astype(np.float64)


def score_trials(model, prepared, device):
    scored = {}
    for key, p in prepared.local_pairs.items():
        sc = logits(model, prepared.val_face[p.face_rows], prepared.val_voice[p.voice_rows], device)
        if not np.isfinite(sc).all():
            raise RuntimeError("non-finite logits")
        scored[key] = (sc, p.labels)
    return scored


def selection_metrics(model, prepared, device):
    scored = score_trials(model, prepared, device)
    rep = evaluate_local(scored, score_direction=HIGHER_IS_MATCH)  # repo evaluator, unchanged
    e = {k: r.eer_percent for k, r in rep.results.items()}
    return {**{f"{k}_eer_percent": v for k, v in e.items()},
            "selection_eer_percent": sum(e.values()) / len(e)}, scored


def breakdown(model, prepared, device, genders, val_speaker_ids, extra_pairs=None):
    """Same breakdown definitions as G6/G6B (face_cmp.py lineage), on raw logits."""
    out, scored = selection_metrics(model, prepared, device)
    g = np.array([genders[str(x)] for x in val_speaker_ids])
    for key, p in prepared.local_pairs.items():
        sc, y = scored[key]; pos = y == 1
        same_g = g[p.face_rows] == g[p.voice_rows]
        out[f"{key}_n_genuine"] = int(pos.sum()); out[f"{key}_n_impostor"] = int((~pos).sum())
        out[f"{key}_n_impostor_same_gender"] = int(((~pos) & same_g).sum())
        out[f"{key}_dprime"] = dprime(sc[pos], sc[~pos])
        out[f"{key}_n_tied_scores"] = int(len(sc) - len(np.unique(sc)))
        if key == "local_standard_english":
            for name, neg in (("same_gender_neg", (~pos) & same_g), ("cross_gender_neg", (~pos) & ~same_g)):
                m = pos | neg
                out[f"{key}_{name}_eer_percent"] = eer(sc[m], y[m]); out[f"{key}_{name}_n_neg"] = int(neg.sum())
                out[f"{key}_{name}_dprime"] = dprime(sc[pos], sc[neg])
        for sex in ("f", "m"):
            m = g[p.voice_rows] == sex
            out[f"{key}_voice_{sex}_eer_percent"] = eer(sc[m], y[m])
    return out


# ---------------------------------------------------------------- training
def run_dir(s):
    return G7 / f"split{s}_seed1"


def train_split(c: G7Config, out: Path, device):
    out.mkdir(parents=True, exist_ok=False)  # refuses an existing directory
    t0 = time.perf_counter()
    log = open(out / "train.log", "w", encoding="utf-8")

    def say(msg):
        print(msg, flush=True); log.write(msg + "\n"); log.flush()

    deterministic_setup(c.seed)
    training, genders, face_hash, voice_hash, _ = load_all()
    prepared, train_rows, split_rep = check_split(training, genders, face_hash, voice_hash, c)
    sampler = PairSampler(training, genders, face_hash, voice_hash, train_rows, prepared.val_speakers, c)
    write_new(out / "config.json", json.dumps(asdict(c), indent=2))
    write_new(out / "split_verification.json", json.dumps(split_rep, indent=2))
    feats_face = torch.from_numpy(training.face); feats_voice = torch.from_numpy(training.voice)
    face_dev = feats_face.to(device); voice_dev = feats_voice.to(device)
    # fixed held-in pair list for the memorisation diagnostic (own generator; never touches training RNG)
    diag_gen = torch.Generator().manual_seed(c.train_pair_eval_seed)
    dv, df, dl, dstats = sampler.sample(diag_gen)
    pair_stats = {"anchors_per_identity": sampler.anchors_per_identity,
                  "unique_faces_per_identity": sampler.unique_faces_per_identity,
                  "n_unique_train_voices": int(len(sampler.voice_anchor_rows)),
                  "n_unique_train_faces": int(sum(sampler.unique_faces_per_identity.values())),
                  "n_train_rows": int(len(train_rows)), "train_pair_diagnostic_list": dstats}
    write_new(out / "pair_stats.json", json.dumps(pair_stats, indent=2))

    set_seed(c.seed)
    model = PairMLP(c).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=c.learning_rate, weight_decay=c.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(c.pair_sampling_seed)
    say(f"G7.1 split {c.split_seed} seed {c.seed}: params {n_params}, anchors {len(sampler.voice_anchor_rows)}, "
        f"device {device}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best, best_epoch, since = float("inf"), 0, 0
    mfile = open(out / "metrics.jsonl", "w", encoding="utf-8")
    hfile = open(out / "pair_hashes.jsonl", "w", encoding="utf-8")
    epoch = 0
    for epoch in range(1, c.max_epochs + 1):
        te = time.perf_counter()
        v, f, y, st = sampler.sample(gen)
        hfile.write(json.dumps({"epoch": epoch, **st}) + "\n"); hfile.flush()
        model.train()
        vi = torch.from_numpy(v).to(device); fi = torch.from_numpy(f).to(device); yt = torch.from_numpy(y).to(device)
        tot = 0.0
        for i in range(0, len(y), c.batch_size):
            logit = model(face_dev[fi[i:i + c.batch_size]], voice_dev[vi[i:i + c.batch_size]])
            loss = loss_fn(logit, yt[i:i + c.batch_size])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += float(loss.item()) * len(logit)
        m, _ = selection_metrics(model, prepared, device)
        tr = logits(model, feats_face[df], feats_voice[dv], device)
        m.update(epoch=epoch, train_loss=tot / len(y), train_pair_eer_percent=eer(tr, dl),
                 pair_list_sha256=st["pair_list_sha256"], epoch_seconds=time.perf_counter() - te)
        improved = m["selection_eer_percent"] < best - c.min_delta_percent
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch,
                 "config": asdict(c), "val_speakers": list(prepared.val_speakers),
                 "train_speakers": list(prepared.train_speakers), "metrics": m}
        if improved:
            best, best_epoch, since = m["selection_eer_percent"], epoch, 0
            state.update(best_eer_percent=best, best_epoch=best_epoch)
            torch.save(state, out / "best.pt")
        else:
            since += 1
        state.update(best_eer_percent=best, best_epoch=best_epoch)
        torch.save(state, out / "last.pt")
        mfile.write(json.dumps({k: m[k] for k in sorted(m)}) + "\n"); mfile.flush()
        say(f"epoch {epoch:3d} loss {m['train_loss']:.4f} std {m['local_standard_english_eer_percent']:.2f} "
            f"gen {m['local_gender_english_eer_percent']:.2f} sel {m['selection_eer_percent']:.2f} "
            f"trainpair {m['train_pair_eer_percent']:.2f} best {best:.2f}@{best_epoch}")
        if since >= c.patience:
            break
    mfile.close(); hfile.close()
    info = {"device": str(device), "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "n_parameters": n_params, "last_epoch": epoch, "best_epoch": best_epoch,
            "best_selection_eer_percent": best, "stopped_early": since >= c.patience,
            "runtime_seconds": time.perf_counter() - t0,
            "peak_vram_allocated_mib": (torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else None,
            "repo_git_head": (REPO / ".git" / "HEAD").read_text().strip(), "script_sha256": sha_file(__file__)}
    write_new(out / "run_info.json", json.dumps(info, indent=2))
    say(f"DONE best {best:.4f}@{best_epoch} last {epoch}")
    log.close()
    return info


def verify_run(out: Path, device):
    training, genders, face_hash, voice_hash, _ = load_all()
    state = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    c = G7Config(**state["config"])
    prepared, _, _ = check_split(training, genders, face_hash, voice_hash, c)
    assert state["val_speakers"] == list(prepared.val_speakers)
    model = PairMLP(c).to(device); model.load_state_dict(state["model"])
    m, _ = selection_metrics(model, prepared, device)
    rows = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines() if l.strip()]
    logged = next(r for r in rows if r["epoch"] == state["epoch"])["selection_eer_percent"]
    last = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    res = {"checkpoint_epoch": state["epoch"], "best_epoch": state["best_epoch"], "recomputed_selection": m["selection_eer_percent"],
           "logged_selection": logged, "abs_diff": abs(m["selection_eer_percent"] - logged),
           "passed": abs(m["selection_eer_percent"] - logged) <= 1e-4,
           "lowest_logged_row": min(rows, key=lambda r: r["selection_eer_percent"])["epoch"],
           "last_pt_epoch_equals_last_row": last["epoch"] == rows[-1]["epoch"],
           "metrics_epochs_contiguous": [r["epoch"] for r in rows] == list(range(1, len(rows) + 1))}
    res["passed"] = res["passed"] and res["last_pt_epoch_equals_last_row"] and res["metrics_epochs_contiguous"]
    return res


# ---------------------------------------------------------------- commands
def cmd_verify(_):
    training, genders, face_hash, voice_hash, records = load_all()
    t = time.perf_counter()
    bad = []
    for i, r in enumerate(records):  # recompute every raw file hash: dedup must rest on file identity
        if sha_file(RAW_ROOT / r.face_path) != face_hash[i]:
            bad.append(("face", i))
        if sha_file(RAW_ROOT / r.voice_path) != voice_hash[i]:
            bad.append(("voice", i))
    if bad:
        raise SystemExit(f"raw file hash mismatches: {bad[:10]} ({len(bad)})")
    out = {"raw_files_rehashed": 2 * len(records), "raw_hash_mismatches": 0, "rehash_seconds": time.perf_counter() - t,
           "manifest": str(MANIFEST), "manifest_sha256": sha_file(MANIFEST),
           "inputs_sha256": {str(p): sha_file(p) for p in (DatasetPaths(DATA_ROOT).train_faces, DatasetPaths(DATA_ROOT).train_voices,
                                                           DatasetPaths(DATA_ROOT).train_list, DatasetPaths(DATA_ROOT).gender_metadata)},
           "rows": len(records), "identities": int(len(np.unique(training.speaker_ids))),
           "face_dim": int(training.face.shape[1]), "voice_dim": int(training.voice.shape[1]),
           "all_finite": True, "hash_consistency": hash_consistency(training, face_hash, voice_hash), "splits": {}}
    for s in SPLITS:
        c = G7Config(split_seed=s)
        _, train_rows, rep = check_split(training, genders, face_hash, voice_hash, c)
        sampler = PairSampler(training, genders, face_hash, voice_hash, train_rows, AUDIT_VAL_SPEAKERS[s], c)
        _, _, _, st = sampler.sample(torch.Generator().manual_seed(c.pair_sampling_seed))
        rep.update(n_train_rows=int(len(train_rows)), n_unique_train_voices=int(len(sampler.voice_anchor_rows)),
                   n_unique_train_faces=int(sum(sampler.unique_faces_per_identity.values())),
                   anchors_per_identity_min=min(sampler.anchors_per_identity.values()),
                   anchors_per_identity_max=max(sampler.anchors_per_identity.values()), epoch1_pairs=st)
        out["splits"][s] = rep
        print(s, json.dumps({k: rep[k] for k in ("n_train_rows", "n_unique_train_voices", "n_unique_train_faces")}), flush=True)
    m = PairMLP(G7Config(split_seed=1))
    out["n_parameters"] = sum(p.numel() for p in m.parameters())
    out["architecture"] = str(m)
    write_new(G7 / "data_verification.json", json.dumps(out, indent=2))
    print("verify PASS", out["n_parameters"])
    return 0


def cmd_train(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c = G7Config(split_seed=a.split, max_epochs=a.max_epochs or 300)
    out = Path(a.out) if a.out else run_dir(a.split)
    info = train_split(c, out, device)
    res = verify_run(out, device)
    write_new(out / "verify.json", json.dumps(res, indent=2))
    print(json.dumps({"best": info["best_selection_eer_percent"], "verify": res["passed"]}))
    return 0 if res["passed"] else 1


def cmd_smoke_compare(a):
    A, B = Path(a.a), Path(a.b)
    ra = [json.loads(l) for l in (A / "metrics.jsonl").read_text().splitlines()]
    rb = [json.loads(l) for l in (B / "metrics.jsonl").read_text().splitlines()]
    strip = lambda r: {k: v for k, v in r.items() if k != "epoch_seconds"}  # noqa: E731
    ha = (A / "pair_hashes.jsonl").read_text(); hb = (B / "pair_hashes.jsonl").read_text()
    weights_equal = {}
    for ck in ("best.pt", "last.pt"):
        sa = torch.load(A / ck, map_location="cpu", weights_only=False)["model"]
        sb = torch.load(B / ck, map_location="cpu", weights_only=False)["model"]
        weights_equal[ck] = all(torch.equal(sa[k], sb[k]) for k in sa)
    va = json.loads((A / "verify.json").read_text()); vb = json.loads((B / "verify.json").read_text())
    res = {"metrics_identical_excluding_wallclock": [strip(r) for r in ra] == [strip(r) for r in rb],
           "pair_hashes_identical": ha == hb, "weights_bitwise_identical": weights_equal,
           "epochs": len(ra), "run_a_metrics": [strip(r) for r in ra], "run_b_selection": [r["selection_eer_percent"] for r in rb],
           "pair_hashes": [json.loads(l)["pair_list_sha256"] for l in ha.splitlines()],
           "verify_a": va, "verify_b": vb,
           "config_a_sha256": sha_file(A / "config.json"), "config_b_sha256": sha_file(B / "config.json")}
    res["passed"] = (res["metrics_identical_excluding_wallclock"] and res["pair_hashes_identical"]
                     and all(weights_equal.values()) and va["passed"] and vb["passed"])
    write_new(Path(a.result), json.dumps(res, indent=2))
    print("SMOKE", "PASS" if res["passed"] else "FAIL", json.dumps({k: res[k] for k in
          ("metrics_identical_excluding_wallclock", "pair_hashes_identical", "weights_bitwise_identical")}))
    return 0 if res["passed"] else 1


def a1_dprime_refs():
    g6 = json.loads(G6_EVAL.read_text())["control"]
    g6b = json.loads(G6B_EVAL.read_text())["runs"]
    key = "local_standard_english_same_gender_neg_dprime"
    per = {}
    for s in SPLITS:
        vals = [g6[str(s)][key], g6b[f"ecapa_split{s}_seed2"][key], g6b[f"ecapa_split{s}_seed3"][key]]
        per[s] = {"seed1": vals[0], "seed2": vals[1], "seed3": vals[2], "mean3": float(np.mean(vals))}
    return per


def cmd_evaluate(_):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training, genders, face_hash, voice_hash, _ = load_all()
    res = {}
    for s in SPLITS:
        d = run_dir(s)
        state = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
        c = G7Config(**state["config"])
        prepared, _, _ = check_split(training, genders, face_hash, voice_hash, c)
        model = PairMLP(c).to(device); model.load_state_dict(state["model"])
        val = np.isin(training.speaker_ids, prepared.val_speakers)
        r = breakdown(model, prepared, device, genders, training.speaker_ids[val])
        rows = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l.strip()]
        br = next(x for x in rows if x["epoch"] == state["epoch"])
        if abs(br["selection_eer_percent"] - r["selection_eer_percent"]) > 1e-4:
            raise SystemExit(f"split {s}: re-evaluation differs from the logged best")
        r.update(best_epoch=state["epoch"], last_epoch=rows[-1]["epoch"], train_pair_eer_at_best=br["train_pair_eer_percent"],
                 train_loss_at_best=br["train_loss"], train_pair_eer_last=rows[-1]["train_pair_eer_percent"],
                 min_logged_selection=min(x["selection_eer_percent"] for x in rows),
                 run_info=json.loads((d / "run_info.json").read_text()))
        res[s] = r
        print(s, round(r["selection_eer_percent"], 3), flush=True)
    dref = a1_dprime_refs()
    sel = np.array([res[s]["selection_eer_percent"] for s in SPLITS])
    gen = np.array([res[s]["local_gender_english_eer_percent"] for s in SPLITS])
    sgd = np.array([res[s]["local_standard_english_same_gender_neg_dprime"] for s in SPLITS])
    a13 = np.array([REF_A1_3SEED[s] for s in SPLITS])
    d_mean3 = float(np.mean([dref[s]["mean3"] for s in SPLITS])); d_s1 = float(np.mean([dref[s]["seed1"] for s in SPLITS]))
    excl = float(np.mean([res[s]["selection_eer_percent"] for s in (1, 3, 4)]))
    wins = int((sel < a13).sum())
    crit = {
        "c1_mean_selection_le_27.90": {"value": float(sel.mean()), "pass": bool(sel.mean() <= CRIT["sel_max"])},
        "c2_beats_3seed_A1_on_ge_3_of_4": {"wins": wins, "per_split_delta": (sel - a13).tolist(), "pass": wins >= CRIT["wins_min"]},
        "c3_mean_gender_constrained_le_32.84": {"value": float(gen.mean()), "pass": bool(gen.mean() <= CRIT["gen_max"])},
        "c4_same_gender_dprime_ge_A1_3seed_mean": {"value": float(sgd.mean()), "ref_A1_3seed": d_mean3, "ref_A1_seed1": d_s1,
                                                   "pass": bool(sgd.mean() >= d_mean3)},
        "c5_excl_split2_mean_le_27.47": {"value": excl, "pass": bool(excl <= CRIT["excl_split2_max"])},
    }
    crit["all_pass"] = all(v["pass"] for v in crit.values() if isinstance(v, dict))
    comp = {"g7_1": {s: float(res[s]["selection_eer_percent"]) for s in SPLITS},
            "A1_seed1": REF_A1_S1, "A3_seed1": REF_A3_S1, "A1A3_fusion": REF_FUSION, "A1_3seed": REF_A1_3SEED,
            # HISTORICAL reference means, same note as REF_A1_S1 above
            "means": {"g7_1": float(sel.mean()), "g7_1_sd": float(sel.std(ddof=1)), "A1_seed1": 29.26, "A3_seed1": 29.89,
                      "A1A3_fusion": 27.57, "A1_3seed": 28.90},
            "delta_vs_A1_3seed": (sel - a13).tolist(),
            "delta_vs_A1_seed1": (sel - np.array([REF_A1_S1[s] for s in SPLITS])).tolist(),
            "delta_vs_fusion": (sel - np.array([REF_FUSION[s] for s in SPLITS])).tolist(),
            "beats_fusion_mean": bool(sel.mean() < 27.57),
            "a1_same_gender_dprime": dref}
    out = {"label": "LOCAL English-only held-out-identity validation; not official leaderboard performance",
           "per_split": res, "comparison": comp, "criteria": crit}
    write_new(G7 / "g7_1_evaluation.json", json.dumps(out, indent=2, default=float))
    print(json.dumps({"comparison": {k: comp[k] for k in ("g7_1", "means", "delta_vs_A1_3seed")}, "criteria": crit}, indent=1, default=float))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    t = sub.add_parser("train"); t.add_argument("--split", type=int, choices=SPLITS, required=True)
    t.add_argument("--max-epochs", type=int); t.add_argument("--out")
    sc = sub.add_parser("smoke-compare"); sc.add_argument("a"); sc.add_argument("b"); sc.add_argument("result")
    sub.add_parser("evaluate")
    a = ap.parse_args()
    return {"verify": cmd_verify, "train": cmd_train, "smoke-compare": cmd_smoke_compare, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
