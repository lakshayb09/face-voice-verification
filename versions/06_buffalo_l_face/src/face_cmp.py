"""Controlled face-feature comparison: VGGFace (supplied) vs buffalo_l, same ECAPA voices.

Lives outside the FLAG repo and imports it read-only (no repo file is changed; bytecode
writing is disabled). The repo's own prepare(), run_training(), validate() and EER code
are used unchanged; only the face matrix and the row set differ.

Subcommands
  dry-run   prepare data for one (arm, row-set, split, seed) and run the repo's describe_setup
            (one eval-mode forward pass, no optimizer step).  NOT training.
  train     run_training() into a NEW directory under --runs-root (refuses existing last.pt).
  evaluate  load best.pt (or last.pt) and report repo EERs + gender breakdowns.
  face-probe  raw-feature face-to-face verification on validation speakers (no model).

Row sets
  all        all 6485 list rows (VGGFace only; reproduces historical runs)
  common     6482 rows: all rows except the 3 whose image yields no buffalo_l face
  face_dedup 6038 rows: face-SHA-256 dedup manifest representatives, minus the same 3 rows
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import replace, fields
from pathlib import Path

sys.dont_write_bytecode = True

REPO = Path(r"<PROJECT_ROOT>")
DATA_ROOT = Path(r"D:\FLAG2027")
WORK = Path(r"D:\FLAG2027_work")
BUFFALO = WORK / "features" / "buffalo_l_pad25_v1" / "train_English"
MANIFEST = WORK / "manifests" / "train_dedup_v1"
RUNS_ROOT = WORK / "runs" / "face_cmp_v1"

sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from flag2027.config import TrainConfig, resolve_device  # noqa: E402
from flag2027.data import TrainingSet, load_training_set, read_gender_metadata  # noqa: E402
from flag2027.eer import HIGHER_IS_MATCH, compute_eer  # noqa: E402
from flag2027.model import match_scores  # noqa: E402
from flag2027.paths import DatasetPaths  # noqa: E402
from flag2027.train import (BEST_CHECKPOINT, LAST_CHECKPOINT, _embeddings, build_model,  # noqa: E402
                            describe_setup, load_checkpoint, prepare, run_training, validate)

# Phase-1 best configuration (runs/a1_pair/split*_seed1_w1_m0.2_lr1e-4); only face_dim differs by arm.
BASE_CONFIG = dict(learning_rate=1e-4, pair_loss_weight=1.0, pair_margin=0.2, max_epochs=800, patience=100)
FACE_DIMS = {"vgg": 4096, "buffalo": 512}
ROW_SETS = ["all", "common", "experiment", "face_dedup"]


def sha256_file(p, bufsize=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(bufsize), b""):
            h.update(b)
    return h.hexdigest()


def load_arm(arm: str, row_set: str) -> tuple[TrainingSet, dict]:
    paths = DatasetPaths(DATA_ROOT)
    base = load_training_set(paths)  # VGGFace + ECAPA, row-validated against the list by the repo
    audit = json.loads((MANIFEST / "audit_summary.json").read_text())
    for name, p in (("train_English.txt", paths.train_list), ("train_English_faces.csv", paths.train_faces),
                    ("train_English_voices.csv", paths.train_voices),
                    ("buffalo_index.csv", BUFFALO / "index.csv")):
        if sha256_file(p) != audit["inputs_sha256"][name]:
            raise RuntimeError(f"{name} changed since the duplicate audit")
    for name, h in audit["outputs_sha256"].items():
        if sha256_file(MANIFEST / name) != h:
            raise RuntimeError(f"manifest {name} changed since the audit")

    man = list(csv.DictReader(open(MANIFEST / "train_full_manifest.csv", newline="")))
    if [m["key"] for m in man] != list(base.keys):
        raise RuntimeError("manifest keys are not the training list in order")

    if row_set == "all":
        if arm != "vgg":
            raise ValueError("row set 'all' exists only for the vgg arm (3 rows have no buffalo_l face)")
        rows = np.arange(len(man))
    elif row_set == "common":
        rows = np.array([i for i, m in enumerate(man) if m["buffalo_status"] == "ok"])
    elif row_set == "experiment":
        # common rows minus exact (face file, voice file) repeats; the earliest line is kept.
        seen, keep = {}, []
        for i, m in enumerate(man):
            if m["buffalo_status"] != "ok":
                continue
            pair = (m["face_sha256"], m["voice_sha256"])
            if pair in seen:
                j = seen[pair]
                # genuinely identical pair: same speaker, same class, identical feature rows
                if (man[j]["speaker_id"] != m["speaker_id"] or man[j]["class_index"] != m["class_index"]
                        or not np.array_equal(base.face[j], base.face[i])
                        or not np.array_equal(base.voice[j], base.voice[i])):
                    raise RuntimeError(f"line {i} repeats line {j}'s files but differs in label or features")
                continue
            seen[pair] = i
            keep.append(i)
        rows = np.array(keep)
    elif row_set == "face_dedup":
        rows = np.array([i for i, m in enumerate(man) if m["buffalo_status"] == "ok" and m["is_representative"] == "True"])
    else:
        raise ValueError(row_set)

    if arm == "vgg":
        face = base.face[rows]
    elif arm == "buffalo":
        E = np.load(BUFFALO / "embeddings.npy")
        bidx = {r["rel_path"]: r for r in csv.DictReader(open(BUFFALO / "index.csv", newline=""))}
        face_rows = []
        for i in rows:
            rel = man[i]["face_path"].split("faces/English/", 1)[1]
            b = bidx[rel]
            if b["status"] != "ok" or b["sha256"] != man[i]["face_sha256"] or int(b["emb_row"]) != int(man[i]["buffalo_emb_row"]):
                raise RuntimeError(f"buffalo mapping mismatch at line {i}")
            face_rows.append(int(b["emb_row"]))
        face = E[np.array(face_rows)].astype(np.float32)
    else:
        raise ValueError(arm)

    ts = TrainingSet(face=np.ascontiguousarray(face), voice=np.ascontiguousarray(base.voice[rows]),
                     class_index=base.class_index[rows], speaker_ids=base.speaker_ids[rows],
                     keys=tuple(base.keys[i] for i in rows))
    prov = {"arm": arm, "row_set": row_set, "n_rows": int(len(rows)), "face_dim": int(face.shape[1]),
            "rows_sha256": hashlib.sha256(np.asarray(rows, dtype=np.int64).tobytes()).hexdigest(),
            "face_matrix_sha256": hashlib.sha256(np.ascontiguousarray(face, dtype=np.float32).tobytes()).hexdigest(),
            "voice_matrix_sha256": hashlib.sha256(np.ascontiguousarray(base.voice[rows]).tobytes()).hexdigest(),
            "audit_inputs_sha256": audit["inputs_sha256"]}
    return ts, prov


def make_config(arm: str, split_seed: int, seed: int, **overrides) -> TrainConfig:
    return TrainConfig(**{**BASE_CONFIG, "face_dim": FACE_DIMS[arm], "split_seed": split_seed, "seed": seed, **overrides})


def run_dir(arm, row_set, split_seed, seed, runs_root=RUNS_ROOT):
    return Path(runs_root) / f"{arm}_{row_set}_split{split_seed}_seed{seed}"


# ------------------------------------------------------------------ evaluation breakdowns
def _eer(scores, labels):
    return float(compute_eer(scores, labels, score_direction=HIGHER_IS_MATCH).eer_percent)


def _dprime(pos, neg):
    return float((pos.mean() - neg.mean()) / np.sqrt(0.5 * (pos.var() + neg.var())))


@torch.no_grad()
def breakdown(model, prepared, config, device, genders, val_speaker_ids):
    out = dict(validate(model, prepared, config, device))  # repo numbers, unchanged
    g = np.array([genders[str(s)] for s in val_speaker_ids])
    for key, pairs in prepared.local_pairs.items():
        face, voice = _embeddings(model, prepared.val_face[pairs.face_rows], prepared.val_voice[pairs.voice_rows],
                                  config.eval_batch_size, device)
        s = match_scores(face, voice).numpy()
        y = pairs.labels
        same_g = g[pairs.face_rows] == g[pairs.voice_rows]
        pos = y == 1
        if key == "local_standard_english":
            for name, neg_mask in (("same_gender_neg", (~pos) & same_g), ("cross_gender_neg", (~pos) & ~same_g)):
                m = pos | neg_mask
                out[f"{key}_{name}_eer_percent"] = _eer(s[m], y[m])
                out[f"{key}_{name}_n_neg"] = int(neg_mask.sum())
                out[f"{key}_{name}_dprime"] = _dprime(s[pos], s[neg_mask])
        for sex in ("f", "m"):  # pairs whose voice speaker is f / m
            m = g[pairs.voice_rows] == sex
            out[f"{key}_voice_{sex}_eer_percent"] = _eer(s[m], y[m])
    return out


def cmd_evaluate(args):
    d = Path(args.run_dir)
    state = load_checkpoint(d / (LAST_CHECKPOINT if args.last else BEST_CHECKPOINT), torch.device("cpu"))
    config = TrainConfig.from_dict(state["config"])
    arm = "buffalo" if config.face_dim == 512 else "vgg"
    training, prov = load_arm(arm, args.row_set)
    genders = read_gender_metadata(DatasetPaths(DATA_ROOT).gender_metadata)
    prepared = prepare(training, genders, config)
    if state["val_speakers"] != list(prepared.val_speakers):
        raise RuntimeError("checkpoint split differs from this row set's split")
    device = resolve_device(args.device)
    model = build_model(config, len(prepared.class_mapping), device)
    model.load_state_dict(state["model"])
    val_rows = np.isin(training.speaker_ids, prepared.val_speakers)
    res = breakdown(model, prepared, config, device, genders, training.speaker_ids[val_rows])
    res.update(epoch=state["epoch"], best_epoch=state["best_epoch"], logged_best_selection=state["best_eer_percent"],
               provenance=prov)
    mp = d / "metrics.jsonl"
    if mp.exists():
        ms = [json.loads(l) for l in mp.read_text().splitlines() if l.strip()]
        by_ep = {m["epoch"]: m for m in ms}
        win = [by_ep[e] for e in range(state["best_epoch"] - 2, state["best_epoch"] + 3) if e in by_ep]
        for k in ("selection_eer_percent", "local_standard_english_eer_percent", "local_gender_english_eer_percent"):
            res[f"smoothed5_{k}"] = float(np.mean([m[k] for m in win]))
            res[f"last_epoch_{k}"] = ms[-1][k]
        res["last_epoch"] = ms[-1]["epoch"]
        res["n_epochs_logged"] = len(ms)
    print(json.dumps(res, indent=2))


def _dist(x):
    q = np.percentile(x, [1, 5, 25, 50, 75, 95, 99])
    return {"n": int(x.size), "mean": float(x.mean()), "std": float(x.std()),
            "p01": q[0], "p05": q[1], "p25": q[2], "p50": q[3], "p75": q[4], "p95": q[5], "p99": q[6]}


def cmd_face_probe(args):
    """Raw face-to-face verification (no model) on each split's held-out speakers.

    Rows: the experiment row set, restricted to validation speakers. Each unique face file is
    used once (identical files would give trivial cos=1 genuine pairs). Score = cosine of raw
    features. Labels = supplied training identities. No threshold is selected or used later.
    """
    genders = read_gender_metadata(DatasetPaths(DATA_ROOT).gender_metadata)
    man = list(csv.DictReader(open(MANIFEST / "train_full_manifest.csv", newline="")))
    sha_by_key = {m["key"]: m["face_sha256"] for m in man}
    arms = {arm: load_arm(arm, args.row_set) for arm in ("vgg", "buffalo")}
    if arms["vgg"][0].keys != arms["buffalo"][0].keys:
        raise RuntimeError("arms differ in rows/order")
    res = {"row_set": args.row_set, "splits": {}}
    edges = np.linspace(-1, 1, 41)
    for s in args.split_seeds:
        res["splits"][s] = {}
        for arm, (training, prov) in arms.items():
            prepared = prepare(training, genders, make_config(arm, s, 1))
            val_idx = np.flatnonzero(np.isin(training.speaker_ids, prepared.val_speakers))
            first = {}
            for i in val_idx:
                first.setdefault(sha_by_key[training.keys[i]], i)
            idx = np.array(sorted(first.values()))
            X = training.face[idx].astype(np.float64)
            X /= np.linalg.norm(X, axis=1, keepdims=True)
            spk = training.speaker_ids[idx]
            sx = np.array([genders[str(v)] for v in spk])
            iu = np.triu_indices(len(X), 1)
            S = (X @ X.T)[iu]
            y = (spk[:, None] == spk[None, :])[iu].astype(int)
            sg = (sx[:, None] == sx[None, :])[iu]
            gen, imp, imp_sg, imp_cg = S[y == 1], S[y == 0], S[(y == 0) & sg], S[(y == 0) & ~sg]
            res["splits"][s][arm] = {
                "val_speakers": list(prepared.val_speakers), "val_rows": int(len(val_idx)),
                "unique_faces": int(len(idx)),
                "eer_percent": _eer(S, y),
                "same_gender_eer_percent": _eer(S[sg], y[sg]),
                "cross_gender_impostor_eer_percent": _eer(S[(y == 1) | ~sg], y[(y == 1) | ~sg]),
                "dprime": _dprime(gen, imp), "dprime_same_gender": _dprime(gen, imp_sg),
                "dprime_cross_gender": _dprime(gen, imp_cg),
                "genuine": _dist(gen), "impostor": _dist(imp),
                "impostor_same_gender": _dist(imp_sg), "impostor_cross_gender": _dist(imp_cg),
                "hist_edges": edges.tolist(),
                "hist_genuine": np.histogram(gen, edges)[0].tolist(),
                "hist_impostor": np.histogram(imp, edges)[0].tolist(),
            }
        if res["splits"][s]["vgg"]["val_speakers"] != res["splits"][s]["buffalo"]["val_speakers"]:
            raise RuntimeError(f"split {s}: arms have different validation speakers")
    agg = {}
    for arm in ("vgg", "buffalo"):
        agg[arm] = {k: float(np.mean([res["splits"][s][arm][k] for s in args.split_seeds]))
                    for k in ("eer_percent", "same_gender_eer_percent", "cross_gender_impostor_eer_percent",
                              "dprime", "dprime_same_gender", "dprime_cross_gender")}
    res["aggregate_mean_over_splits"] = agg
    print(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("dry-run", "train"):
        p = sub.add_parser(name)
        p.add_argument("--arm", choices=list(FACE_DIMS), required=True)
        p.add_argument("--row-set", choices=ROW_SETS, default="experiment")
        p.add_argument("--split-seed", type=int, required=True)
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--device", default="cuda")
        p.add_argument("--runs-root", default=str(RUNS_ROOT))
    p = sub.add_parser("evaluate")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--row-set", choices=ROW_SETS, required=True)
    p.add_argument("--last", action="store_true")
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("face-probe")
    p.add_argument("--split-seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--row-set", choices=ROW_SETS, default="experiment")
    args = ap.parse_args()

    if args.cmd == "evaluate":
        return cmd_evaluate(args)
    if args.cmd == "face-probe":
        return cmd_face_probe(args)

    training, prov = load_arm(args.arm, args.row_set)
    config = make_config(args.arm, args.split_seed, args.seed)
    genders = read_gender_metadata(DatasetPaths(DATA_ROOT).gender_metadata)
    prepared = prepare(training, genders, config)
    device = resolve_device(args.device)
    if args.cmd == "dry-run":
        info = describe_setup(prepared, config, device)
        info["provenance"] = prov
        info["config"] = config.to_dict()
        print(json.dumps(info, indent=2))
        return
    out = run_dir(args.arm, args.row_set, args.split_seed, args.seed, args.runs_root)
    if (out / LAST_CHECKPOINT).exists():
        raise SystemExit(f"{out} already has {LAST_CHECKPOINT}; refusing (no overwrite, no implicit resume)")
    out.mkdir(parents=True, exist_ok=True)
    (out / "face_cmp_provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps(run_training(prepared, config, out, device), indent=2))


if __name__ == "__main__":
    main()
