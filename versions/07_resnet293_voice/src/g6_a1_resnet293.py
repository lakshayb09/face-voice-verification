"""G6: A1 (FOP + pairwise ranking loss, lr 1e-4) with WeSpeaker ResNet293-LM voice features replacing ECAPA.

Lives outside the FLAG repo and imports it read-only (bytecode writing disabled; no repo file is changed).
The repo's own load_training_set(), prepare(), run_training(), validate() and EER code are used unchanged.
Only the voice matrix differs from the control: each training-list row's ECAPA row is replaced by the
ResNet293-LM embedding of the SAME audio file (mapping verified row by row: key, speaker, relative path, SHA-256).

Config = the control's saved config.json (runs/a1_pair/split{s}_seed1_w1_m0.2_lr1e-4/config.json) with exactly one
field changed: voice_dim 192 -> 256. Anything else differing aborts the run.

Subcommands
  verify    mapping + config + prepared-tensor equivalence checks for splits 1-4 (no training)
  train     --split s : run_training() into a NEW directory (refuses an existing directory unless --resume)
  evaluate  evaluate best.pt of G6 and of the ECAPA control with identical breakdown code (read-only on control)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(r"<PROJECT_ROOT>")
DATA_ROOT = Path(r"D:\FLAG2027")
WORK = Path(r"D:\FLAG2027_work")
RESNET = WORK / "features" / "resnet293_lm_v1"
G6 = WORK / "runs" / "g6_a1_resnet293_seed1"
CONTROL = REPO / "runs" / "a1_pair"
G5_RESULTS = WORK / "runs" / "g5_emergency_voice_comparison" / "g5_results.json"
SPLITS = (1, 2, 3, 4)

sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from flag2027.config import TrainConfig, resolve_device  # noqa: E402
from flag2027.data import TrainingSet, load_training_set, read_gender_metadata  # noqa: E402
from flag2027.eer import HIGHER_IS_MATCH, compute_eer  # noqa: E402
from flag2027.model import match_scores  # noqa: E402
from flag2027.paths import DatasetPaths  # noqa: E402
from flag2027.train import BEST_CHECKPOINT, _embeddings, build_model, load_checkpoint, prepare, run_training, validate  # noqa: E402


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def arr_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def control_dir(s):
    return CONTROL / f"split{s}_seed1_w1_m0.2_lr1e-4"


def run_dir(s):
    return G6 / f"a1_resnet293_split{s}_seed1_lr1e-4"


def load_sets():
    """Return (ecapa TrainingSet, resnet TrainingSet, provenance). Aborts on any mapping inconsistency."""
    paths = DatasetPaths(DATA_ROOT)
    base = load_training_set(paths)  # VGGFace + ECAPA, row-validated against the list by the repo
    g5 = json.loads(G5_RESULTS.read_text())["inputs_sha256"]
    for f in ("embeddings.npy", "index.csv", "pair_map.csv"):
        if sha_file(RESNET / f) != g5[str(RESNET / f)]:
            raise RuntimeError(f"{f} changed since G5")
    pm = sorted((r for r in csv.DictReader(open(RESNET / "pair_map.csv", newline="", encoding="utf-8"))
                 if r["split"] == "train"), key=lambda r: int(r["row_index"]))
    idx = {int(r["audio_id"]): r for r in csv.DictReader(open(RESNET / "index.csv", newline="", encoding="utf-8"))}
    from flag2027.data import read_train_list
    recs = read_train_list(paths.train_list)
    if len(pm) != len(base.keys) or [int(r["row_index"]) for r in pm] != list(range(len(base.keys))):
        raise RuntimeError("pair_map train rows are not the training list in order")
    rows = []
    for i, (r, rec) in enumerate(zip(pm, recs)):
        ix = idx[int(r["audio_id"])]
        if (r["key"] != base.keys[i] or r["speaker_id"] != str(base.speaker_ids[i]) or r["status"] != "ok"
                or r["voice_rel_path"].replace("\\", "/") != rec.voice_path.replace("\\", "/")
                or ix["status"] != "ok" or ix["sha256"] != r["voice_sha256"] or int(ix["emb_row"]) != int(r["emb_row"])):
            raise RuntimeError(f"ResNet mapping mismatch at training row {i}")
        rows.append(int(r["emb_row"]))
    E = np.load(RESNET / "embeddings.npy")
    if E.dtype != np.float32 or E.shape[1] != 256 or not np.isfinite(E).all():
        raise RuntimeError(f"unexpected ResNet embeddings {E.dtype} {E.shape}")
    voice = np.ascontiguousarray(E[np.array(rows)])
    res = TrainingSet(face=base.face, voice=voice, class_index=base.class_index, speaker_ids=base.speaker_ids,
                      keys=base.keys)
    # Same audio file -> identical ECAPA row AND identical ResNet row (consistency of both features per file)
    by_sha = {}
    for i, r in enumerate(pm):
        by_sha.setdefault(r["voice_sha256"], []).append(i)
    groups = [g for g in by_sha.values() if len(g) > 1]
    prov = {"n_rows": len(rows), "voice_dim": int(voice.shape[1]), "face_dim": int(base.face.shape[1]),
            "unique_audio_files": len(by_sha), "repeated_file_groups": len(groups),
            "repeated_groups_identical_ecapa": sum(all(np.array_equal(base.voice[g[0]], base.voice[j]) for j in g) for g in groups),
            "repeated_groups_identical_resnet": sum(all(np.array_equal(voice[g[0]], voice[j]) for j in g) for g in groups),
            "face_matrix_sha256": arr_sha(base.face), "ecapa_voice_matrix_sha256": arr_sha(base.voice),
            "resnet_voice_matrix_sha256": arr_sha(voice), "emb_rows_sha256": arr_sha(np.array(rows, dtype=np.int64)),
            "resnet_inputs_sha256": {f: g5[str(RESNET / f)] for f in ("embeddings.npy", "index.csv", "pair_map.csv")}}
    return base, res, prov


def make_config(s):
    ctrl = json.loads((control_dir(s) / "config.json").read_text())
    cfg = TrainConfig.from_dict({**ctrl, "voice_dim": 256})
    diff = {k: (ctrl.get(k), v) for k, v in asdict(cfg).items() if ctrl.get(k) != v}
    if set(diff) != {"voice_dim"} or set(ctrl) != set(asdict(cfg)):
        raise RuntimeError(f"config differs from control beyond voice_dim: {diff}")
    return cfg, ctrl, diff


def check_equivalence(base, res, genders, s):
    ctrl_cfg = TrainConfig.from_dict(json.loads((control_dir(s) / "config.json").read_text()))
    cfg, _, _ = make_config(s)
    pa, pb = prepare(base, genders, ctrl_cfg), prepare(res, genders, cfg)
    out = {"train_speakers_equal": pa.train_speakers == pb.train_speakers,
           "val_speakers_equal": pa.val_speakers == pb.val_speakers,
           "class_mapping_equal": pa.class_mapping == pb.class_mapping}
    for name in ("train_face", "val_face", "train_targets", "train_genders"):
        out[f"{name}_equal"] = bool(torch.equal(getattr(pa, name), getattr(pb, name)))
    for k in pa.local_pairs:
        a, b = pa.local_pairs[k], pb.local_pairs[k]
        out[f"{k}_trials_equal"] = bool(np.array_equal(a.voice_rows, b.voice_rows) and np.array_equal(a.face_rows, b.face_rows)
                                        and np.array_equal(a.labels, b.labels))
        out[f"{k}_n_genuine"] = int((b.labels == 1).sum()); out[f"{k}_n_impostor"] = int((b.labels == 0).sum())
    out["voice_shapes"] = [list(pa.train_voice.shape), list(pb.train_voice.shape)]
    ctrl_state = load_checkpoint(control_dir(s) / BEST_CHECKPOINT, torch.device("cpu"))
    out["control_checkpoint_speakers_equal"] = (ctrl_state["val_speakers"] == list(pb.val_speakers)
                                                and ctrl_state["train_speakers"] == list(pb.train_speakers))
    ok = all(v for k, v in out.items() if k.endswith("_equal"))
    return ok, out, pb, cfg


def cmd_verify(_):
    base, res, prov = load_sets()
    genders = read_gender_metadata(DatasetPaths(DATA_ROOT).gender_metadata)
    rep = {"provenance": prov, "splits": {}}
    allok = prov["repeated_groups_identical_resnet"] == prov["repeated_file_groups"]
    for s in SPLITS:
        ok, out, _, cfg = check_equivalence(base, res, genders, s)
        _, ctrl, diff = make_config(s)
        out["config_diff_vs_control"] = {k: list(v) for k, v in diff.items()}
        out["config"] = asdict(cfg)
        rep["splits"][s] = out
        allok &= ok
        print(s, "OK" if ok else "FAIL", {k: v for k, v in out.items() if k != "config"}, flush=True)
    rep["all_passed"] = bool(allok)
    (G6 / "g6_verify.json").write_text(json.dumps(rep, indent=2, default=str))
    print("ALL PASSED" if allok else "VERIFY FAILED")
    return 0 if allok else 1


def cmd_train(a):
    s = a.split
    d = run_dir(s)
    if d.exists() and not a.resume:
        raise SystemExit(f"{d} exists; refusing to overwrite")
    base, res, prov = load_sets()
    genders = read_gender_metadata(DatasetPaths(DATA_ROOT).gender_metadata)
    ok, out, prepared, cfg = check_equivalence(base, res, genders, s)
    if not ok:
        raise SystemExit(f"equivalence check failed: {out}")
    d.mkdir(parents=True, exist_ok=True)
    (d / "g6_provenance.json").write_text(json.dumps({"provenance": prov, "equivalence": out,
                                                      "command": sys.argv, "voice_feature": "resnet293_lm_v1"},
                                                     indent=2, default=str))
    device = resolve_device("auto")
    if device.type != "cuda":
        raise SystemExit("CUDA not available; control ran on CUDA; stopping")
    t = time.perf_counter()
    result = run_training(prepared, cfg, d, device, a.resume)
    print(json.dumps(result, indent=2))
    (d / "g6_wall_seconds.txt").write_text(f"{time.perf_counter() - t:.1f}\n")
    return 0


def _eer(s, y):
    return float(compute_eer(s, y, score_direction=HIGHER_IS_MATCH).eer_percent)


def _dprime(p, n):
    return float((p.mean() - n.mean()) / np.sqrt(0.5 * (p.var() + n.var())))


@torch.no_grad()
def breakdown(model, prepared, cfg, device, genders, val_speaker_ids):
    """Repo validate() numbers unchanged, plus the same breakdowns face_cmp.py used (same code)."""
    out = dict(validate(model, prepared, cfg, device))
    g = np.array([genders[str(x)] for x in val_speaker_ids])
    for key, pairs in prepared.local_pairs.items():
        f, v = _embeddings(model, prepared.val_face[pairs.face_rows], prepared.val_voice[pairs.voice_rows],
                           cfg.eval_batch_size, device)
        sc = match_scores(f, v).numpy(); y = pairs.labels; pos = y == 1
        same_g = g[pairs.face_rows] == g[pairs.voice_rows]
        out[f"{key}_n_genuine"] = int(pos.sum()); out[f"{key}_n_impostor"] = int((~pos).sum())
        out[f"{key}_n_impostor_same_gender"] = int(((~pos) & same_g).sum())
        out[f"{key}_dprime"] = _dprime(sc[pos], sc[~pos])
        if key == "local_standard_english":
            for name, neg in (("same_gender_neg", (~pos) & same_g), ("cross_gender_neg", (~pos) & ~same_g)):
                m = pos | neg
                out[f"{key}_{name}_eer_percent"] = _eer(sc[m], y[m]); out[f"{key}_{name}_n_neg"] = int(neg.sum())
                out[f"{key}_{name}_dprime"] = _dprime(sc[pos], sc[neg])
        for sex in ("f", "m"):
            m = g[pairs.voice_rows] == sex
            out[f"{key}_voice_{sex}_eer_percent"] = _eer(sc[m], y[m])
            out[f"{key}_voice_{sex}_n_genuine"] = int((pos & m).sum()); out[f"{key}_voice_{sex}_n_impostor"] = int((~pos & m).sum())
    return out


def evaluate_one(training, ckpt_dir, genders, device):
    state = load_checkpoint(ckpt_dir / BEST_CHECKPOINT, torch.device("cpu"))
    cfg = TrainConfig.from_dict(state["config"])
    prepared = prepare(training, genders, cfg)
    if state["val_speakers"] != list(prepared.val_speakers):
        raise RuntimeError("checkpoint split differs")
    model = build_model(cfg, len(prepared.class_mapping), device)
    model.load_state_dict(state["model"]); model.eval()
    val = np.isin(training.speaker_ids, prepared.val_speakers)
    r = breakdown(model, prepared, cfg, device, genders, training.speaker_ids[val])
    r.update(best_epoch=state["best_epoch"], checkpoint_epoch=state["epoch"], logged_best_selection=state["best_eer_percent"],
             voice_dim=cfg.voice_dim)
    ms = [json.loads(l) for l in (ckpt_dir / "metrics.jsonl").read_text().splitlines() if l.strip()]
    r["last_epoch"] = ms[-1]["epoch"]
    info = json.loads((ckpt_dir / "run_info.json").read_text())
    r["runtime_seconds"] = info.get("runtime_seconds"); r["peak_vram_allocated_mib"] = info.get("peak_vram_allocated_mib")
    return r


def cmd_evaluate(_):
    base, res, prov = load_sets()
    genders = read_gender_metadata(DatasetPaths(DATA_ROOT).gender_metadata)
    device = resolve_device("auto")
    out = {"provenance": prov, "control": {}, "resnet293": {}}
    for s in SPLITS:
        out["control"][s] = evaluate_one(base, control_dir(s), genders, device)
        out["resnet293"][s] = evaluate_one(res, run_dir(s), genders, device)
        print(s, {a: round(out[a][s]["selection_eer_percent"], 3) for a in ("control", "resnet293")}, flush=True)
    keys = ["local_standard_english_eer_percent", "local_gender_english_eer_percent", "selection_eer_percent",
            "local_standard_english_same_gender_neg_eer_percent", "local_standard_english_cross_gender_neg_eer_percent",
            "local_standard_english_voice_f_eer_percent", "local_standard_english_voice_m_eer_percent",
            "local_gender_english_voice_f_eer_percent", "local_gender_english_voice_m_eer_percent",
            "local_standard_english_same_gender_neg_dprime"]
    cmp = {}
    for k in keys:
        c = np.array([out["control"][s][k] for s in SPLITS]); r = np.array([out["resnet293"][s][k] for s in SPLITS])
        d = r - c
        cmp[k] = {"control_mean": float(c.mean()), "resnet_mean": float(r.mean()), "delta_mean_pp": float(d.mean()),
                  "delta_sd": float(d.std(ddof=1)), "delta_per_split": d.tolist(),
                  "resnet_wins": int((d < 0).sum()) if "dprime" not in k else int((d > 0).sum())}
    sel = cmp["selection_eer_percent"]; gen = cmp["local_gender_english_eer_percent"]
    sg = cmp["local_standard_english_same_gender_neg_eer_percent"]
    crit = {"c1_selection_improves_ge_1pp": sel["delta_mean_pp"] <= -1.0,
            "c2_wins_ge_3_of_4": sel["resnet_wins"] >= 3,
            "c3_same_gender_not_worse_gender_constrained": gen["delta_mean_pp"] <= 0.0,
            "c3b_same_gender_not_worse_standard_sg_negatives": sg["delta_mean_pp"] <= 0.0}
    crit["success"] = crit["c1_selection_improves_ge_1pp"] and crit["c2_wins_ge_3_of_4"] and crit["c3_same_gender_not_worse_gender_constrained"] and crit["c3b_same_gender_not_worse_standard_sg_negatives"]
    out["comparison"] = cmp; out["criteria"] = crit
    p = G6 / "g6_evaluation.json"
    if p.exists():
        raise SystemExit("g6_evaluation.json exists")
    p.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({"comparison": cmp, "criteria": crit}, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    t = sub.add_parser("train"); t.add_argument("--split", type=int, choices=SPLITS, required=True)
    t.add_argument("--resume", action="store_true")
    sub.add_parser("evaluate")
    a = ap.parse_args()
    return {"verify": cmd_verify, "train": cmd_train, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
