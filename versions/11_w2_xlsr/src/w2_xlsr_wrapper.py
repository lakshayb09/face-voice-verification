"""W2-T / W2-E: A1 retrained with XLS-R 300M (layers 5-12 mean) voice features (PREREGISTRATION_W2.md sections 7.5-8).

External wrapper (G6 pattern); the repository is imported read-only and never edited. The repository's own
load_training_set(), prepare(), run_training(), validate() and EER code are used unchanged. The ONLY difference from
the A1 control of the same split and seed: the training voice matrix (each training-list row's ECAPA row is replaced by
the XLS-R vector of the SAME audio file, mapped via pair_map and verified row by row) and config voice_dim 192 -> 1024.
Features are fed as-is (no scaling).

Subcommands (each requires --execution-approved; pinned files verified first; nothing is overwritten)
  gate                      mapping gate (keys, speakers, paths, SHA-256 re-hash of every training WAV; tensors other
                            than the voice matrix identical to the control; validation trials/speakers identical;
                            config diff == {voice_dim}) for all 12 (split, seed) -> mapping_gate.json
  train --split S --seed M  one run into xlsr_split{S}_seed{M}\\ (requires mapping gate PASS; no resume)
  evaluate                  24 checkpoints with g10_a1_42.evaluate_one (one code path) + the W2 non-inferiority rule
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(r"<PROJECT_ROOT>")
DATA_ROOT = Path(r"D:\FLAG2027")
WORK = Path(r"D:\FLAG2027_work")
OUT = WORK / "runs" / "w2_xlsr"
FEAT = WORK / "features" / "xlsr300m_l5-12_mean_v1"
PROTOCOL = WORK / "runs" / "research_programme_w123" / "PROTOCOL_SHARED.md"
PREREG = OUT / "PREREGISTRATION_W2.md"
SUBSETS = WORK / "runs" / "g10_a1_42_identities" / "subsets.json"
G10_SCRIPT = WORK / "runs" / "g10_a1_42_identities" / "g10_a1_42.py"
PINS = {
    PREREG: "4c270ef1",  # prefix check; full hash read from the .sha256 file below
    PROTOCOL: "350b08af4193f7dfe443537ef4a7ffda537a00c29ddb77874d985d3eea95db35",
    REPO / "flag2027" / "train.py": "b0c9daa9a332df0807155ef960eb0fead58a3df9094d6a0a0769c35f883d811c",
    REPO / "flag2027" / "model.py": "0a04fafdb0955594541e3ec515e2f116d0df63f902997d58af356e7651a59dfb",
    REPO / "flag2027" / "splits.py": "f7e70d17e73f46868a2956cae85f5ca393b0ad63a8fcc2f3b96f1e32375ab396",
    REPO / "flag2027" / "config.py": "213926d3ba2ebb3f39c5e8661a785084913ba97e0e65a1671900ecab5a6cc739",
    REPO / "flag2027" / "data.py": "1e338c04633b067ffb209a09a67d90edf91f5e356d507a3e8136252aef8733fe",
    REPO / "flag2027" / "evaluation.py": "b3f6afcb8902d03754793c6b129f4d20180aa56924e1a1e38b9294ef130bd7b9",
    REPO / "flag2027" / "eer.py": "102325fc87a48649582787a5e6ae34a1f36c03f4c4a00dd32ad82acf39a29248",
    REPO / "flag2027" / "paths.py": "054ec4d9f59e7b5f0ae527619f882e8d9920508ec57e763d1efc1233627b1ece",
    REPO / "flag2027" / "pairwise.py": "3885e2db87ca62dcefd6b6185d4236c5dfcc035309e5550735ce6025ddf3e570",
    SUBSETS: "16afd8961dcfa655540529c5936308f0c2bbbeb9047420af90a8e43d5950ab31",
    G10_SCRIPT: "43e4fd81e4888b40a475a3a14893845084e5142b3d95d8de5879204893984480",
}
FEATURE_FILES = ("embeddings.npy", "index.csv", "pair_map.csv")
SPLITS, SEEDS = (1, 2, 3, 4), (1, 2, 3)
XLSR_DIM = 1024

sys.path.insert(0, str(REPO))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def arr_sha(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def verify_pins():
    full_prereg = (OUT / "PREREGISTRATION_W2.sha256").read_text().split()[0]
    if sha_file(PREREG) != full_prereg or not full_prereg.startswith(PINS[PREREG]):
        raise SystemExit("pinned file mismatch: preregistration")
    bad = {str(p): sha_file(p) for p, h in PINS.items() if p != PREREG and sha_file(p) != h}
    if bad:
        raise SystemExit(f"pinned file mismatch: {bad}")
    summ = json.loads((FEAT / "extraction_summary.json").read_text())
    for f in FEATURE_FILES:
        if sha_file(FEAT / f) != summ["files_sha256"][f]:
            raise SystemExit(f"feature file changed since extraction: {f}")
    return {f: summ["files_sha256"][f] for f in FEATURE_FILES}


def write_new(path: Path, obj):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def control_dir(s, m):
    if m == 1:
        return REPO / "runs" / "a1_pair" / f"split{s}_seed1_w1_m0.2_lr1e-4"
    return WORK / "runs" / "g6b_seed_replication" / f"ecapa_split{s}_seed{m}_lr1e-4"


def treatment_dir(s, m):
    return OUT / f"xlsr_split{s}_seed{m}"


def load_sets(rehash=False):
    """(ECAPA TrainingSet, XLS-R TrainingSet, provenance). Aborts on any mapping inconsistency."""
    import numpy as np
    from flag2027.data import TrainingSet, load_training_set, read_train_list
    from flag2027.paths import DatasetPaths
    paths = DatasetPaths(DATA_ROOT)
    ctrl = json.loads((control_dir(1, 1) / "config.json").read_text())
    base = load_training_set(paths, ctrl["face_dim"], ctrl["voice_dim"])
    pm = sorted((r for r in csv.DictReader(open(FEAT / "pair_map.csv", newline="", encoding="utf-8")) if r["split"] == "train"),
                key=lambda r: int(r["row_index"]))
    idx = {int(r["audio_id"]): r for r in csv.DictReader(open(FEAT / "index.csv", newline="", encoding="utf-8"))}
    recs = read_train_list(paths.train_list)
    if len(pm) != len(base.keys) or [int(r["row_index"]) for r in pm] != list(range(len(base.keys))):
        raise SystemExit("pair_map train rows are not the training list in order")
    rows, rehash_mismatch, disk = [], 0, {}
    for i, (r, rec) in enumerate(zip(pm, recs)):
        ix = idx[int(r["audio_id"])]
        if (r["key"] != base.keys[i] or r["speaker_id"] != str(base.speaker_ids[i]) or r["status"] != "ok"
                or r["voice_rel_path"].replace("\\", "/") != rec.voice_path.replace("\\", "/")
                or ix["status"] != "ok" or ix["sha256"] != r["voice_sha256"] or int(ix["emb_row"]) != int(r["emb_row"])):
            raise SystemExit(f"XLS-R mapping mismatch at training row {i}")
        if rehash:
            p = str(paths.train_media_root / rec.voice_path)
            disk.setdefault(p, sha_file(p))
            rehash_mismatch += disk[p] != r["voice_sha256"]
        rows.append(int(r["emb_row"]))
    if rehash_mismatch:
        raise SystemExit(f"{rehash_mismatch} training WAVs differ from their recorded SHA-256")
    E = np.load(FEAT / "embeddings.npy")
    if E.dtype != np.float32 or E.shape != (len(idx), XLSR_DIM) or not np.isfinite(E).all():
        raise SystemExit(f"unexpected XLS-R embeddings {E.dtype} {E.shape}")
    voice = np.ascontiguousarray(E[np.array(rows)])
    x = TrainingSet(face=base.face, voice=voice, class_index=base.class_index, speaker_ids=base.speaker_ids, keys=base.keys)
    by_sha = {}
    for i, r in enumerate(pm):
        by_sha.setdefault(r["voice_sha256"], []).append(i)
    groups = [g for g in by_sha.values() if len(g) > 1]
    prov = {"n_rows": len(rows), "voice_dim": int(voice.shape[1]), "face_dim": int(base.face.shape[1]),
            "unique_audio_files": len(by_sha), "repeated_file_groups": len(groups),
            "repeated_groups_identical_ecapa": sum(all(np.array_equal(base.voice[g[0]], base.voice[j]) for j in g) for g in groups),
            "repeated_groups_identical_xlsr": sum(all(np.array_equal(voice[g[0]], voice[j]) for j in g) for g in groups),
            "training_wavs_rehashed": len(disk) if rehash else 0, "rehash_mismatches": rehash_mismatch,
            "face_matrix_sha256": arr_sha(base.face), "ecapa_voice_matrix_sha256": arr_sha(base.voice),
            "xlsr_voice_matrix_sha256": arr_sha(voice), "emb_rows_sha256": arr_sha(np.array(rows, dtype=np.int64))}
    return base, x, prov


def make_config(s, m):
    from flag2027.config import TrainConfig
    ctrl = json.loads((control_dir(s, m) / "config.json").read_text())
    cfg = TrainConfig.from_dict({**ctrl, "voice_dim": XLSR_DIM})
    diff = {k: (ctrl.get(k), v) for k, v in asdict(cfg).items() if ctrl.get(k) != v}
    if set(diff) != {"voice_dim"} or set(ctrl) != set(asdict(cfg)):
        raise SystemExit(f"config differs from control beyond voice_dim: {diff}")
    if not (cfg.seed == m and cfg.pair_sampling_seed == m and cfg.split_seed == s):
        raise SystemExit("control config seed/split fields unexpected")
    return cfg, ctrl, diff


def check_equivalence(base, x, genders, s, m):
    import numpy as np
    import torch
    from flag2027.config import TrainConfig
    from flag2027.train import BEST_CHECKPOINT, load_checkpoint, prepare
    ctrl_cfg = TrainConfig.from_dict(json.loads((control_dir(s, m) / "config.json").read_text()))
    cfg, _, diff = make_config(s, m)
    pa, pb = prepare(base, genders, ctrl_cfg), prepare(x, genders, cfg)
    out = {"train_speakers_equal": pa.train_speakers == pb.train_speakers, "val_speakers_equal": pa.val_speakers == pb.val_speakers,
           "class_mapping_equal": pa.class_mapping == pb.class_mapping}
    for name in ("train_face", "val_face", "train_targets", "train_genders"):
        out[f"{name}_equal"] = bool(torch.equal(getattr(pa, name), getattr(pb, name)))
    sub = json.loads(SUBSETS.read_text())["splits"][str(s)]
    out["val_speakers_equal_subsets_json"] = list(pb.val_speakers) == sub["val_speakers"]
    for k in pa.local_pairs:
        a, b = pa.local_pairs[k], pb.local_pairs[k]
        out[f"{k}_trials_equal"] = bool(np.array_equal(a.voice_rows, b.voice_rows) and np.array_equal(a.face_rows, b.face_rows)
                                        and np.array_equal(a.labels, b.labels))
        # same fingerprint definition as subsets.json (sha256 over voice_rows, face_rows, labels bytes in sequence)
        fp = hashlib.sha256(b"".join(np.ascontiguousarray(t).tobytes() for t in (b.voice_rows, b.face_rows, b.labels))).hexdigest()
        out[f"{k}_trials_equal_subsets_json"] = fp == sub[f"{k}_sha256"]
    out["voice_shapes"] = [list(pa.train_voice.shape), list(pb.train_voice.shape)]
    out["voice_matrix_differs"] = not torch.equal(pa.train_voice, pb.train_voice) if pa.train_voice.shape == pb.train_voice.shape else True
    st = load_checkpoint(control_dir(s, m) / BEST_CHECKPOINT, torch.device("cpu"))
    out["control_checkpoint_speakers_equal"] = st["val_speakers"] == list(pb.val_speakers) and st["train_speakers"] == list(pb.train_speakers)
    out["config_diff_vs_control"] = {k: list(v) for k, v in diff.items()}
    ok = all(v for k, v in out.items() if k.endswith("_equal") or k.endswith("_subsets_json")) and out["voice_matrix_differs"]
    return ok, out, pb, cfg


def cmd_gate(_):
    from flag2027.data import read_gender_metadata
    from flag2027.paths import DatasetPaths
    feats = verify_pins()
    base, x, prov = load_sets(rehash=True)
    genders = read_gender_metadata(DatasetPaths(DATA_ROOT).gender_metadata)
    rep = {"feature_files_sha256": feats, "provenance": prov, "runs": {}}
    allok = prov["repeated_groups_identical_xlsr"] == prov["repeated_file_groups"] and prov["rehash_mismatches"] == 0
    for s in SPLITS:
        for m in SEEDS:
            ok, out, _, _ = check_equivalence(base, x, genders, s, m)
            rep["runs"][f"{s}|{m}"] = {"pass": ok, **out}
            allok &= ok
            print(s, m, "OK" if ok else "FAIL", flush=True)
    rep["pass"] = bool(allok)
    write_new(OUT / "mapping_gate.json", rep)
    print("MAPPING GATE", "PASS" if allok else "FAIL")
    return 0 if allok else 1


def cmd_train(a):
    import torch
    from flag2027.config import resolve_device
    from flag2027.data import read_gender_metadata
    from flag2027.paths import DatasetPaths
    from flag2027.train import run_training
    feats = verify_pins()
    gate = OUT / "mapping_gate.json"
    if not (gate.exists() and json.loads(gate.read_text()).get("pass") is True
            and json.loads(gate.read_text())["feature_files_sha256"] == feats):
        raise SystemExit("mapping gate not recorded PASS for the current feature files")
    s, m = a.split, a.seed
    d = treatment_dir(s, m)
    if d.exists():
        raise SystemExit(f"refusing: {d} exists")
    base, x, prov = load_sets()
    genders = read_gender_metadata(DatasetPaths(DATA_ROOT).gender_metadata)
    ok, out, prepared, cfg = check_equivalence(base, x, genders, s, m)
    if not ok:
        raise SystemExit(f"equivalence failed: {out}")
    device = resolve_device("auto")
    if device.type != "cuda":
        raise SystemExit("CUDA not available")
    d.mkdir(parents=True)
    write_new(d / "w2_provenance.json", {"provenance": prov, "equivalence": out, "feature_files_sha256": feats,
                                         "control_dir": str(control_dir(s, m)), "wrapper_sha256": sha_file(Path(__file__)),
                                         "preregistration_sha256": sha_file(PREREG), "protocol_sha256": PINS[PROTOCOL],
                                         "torch": torch.__version__, "command": " ".join(sys.argv), "resume_allowed": False})
    result = run_training(prepared, cfg, d, device, resume=False)
    ctrl = json.loads((control_dir(s, m) / "config.json").read_text())
    got = json.loads((d / "config.json").read_text())
    cfg_ok = {k for k in set(ctrl) | set(got) if ctrl.get(k) != got.get(k)} == {"voice_dim"} and got["voice_dim"] == XLSR_DIM
    for f in ("best.pt", "last.pt"):
        (d / f"{f}.sha256").write_text(sha_file(d / f) + "\n")
    write_new(d / "run_provenance.json", {"result": result, "config_differs_from_control_only_in_voice_dim": cfg_ok})
    print(json.dumps({"result": result, "config_differs_only_voice_dim": cfg_ok}))
    return 0 if cfg_ok else 1


def decide(D, dg, ds):
    """PREREGISTRATION_W2.md section 8 (approved non-inferiority rule). D: per-split deltas (4)."""
    import numpy as np
    D = np.asarray(D, float); delta = float(D.mean())
    c = {"delta_le_0.3": delta <= 0.3, "delta_gen_le_0.5": dg <= 0.5, "max_split_delta_le_2.0": float(D.max()) <= 2.0}
    return {"delta": delta, "split_deltas": D.tolist(), "max_split_delta": float(D.max()), "delta_gen": dg, "delta_std": ds,
            "n_splits_better": int((D < 0).sum()), "conditions": c,
            "outcome": "QUALIFIES FOR LEADERBOARD PROBE" if all(c.values()) else "NOT QUALIFIED"}


def cmd_evaluate(_):
    import numpy as np
    from flag2027.data import read_gender_metadata
    from flag2027.paths import DatasetPaths
    feats = verify_pins()
    for s in SPLITS:
        for m in SEEDS:
            if not (treatment_dir(s, m) / "best.pt").exists():
                raise SystemExit(f"missing W2 run split {s} seed {m}")
    spec = importlib.util.spec_from_file_location("g10", G10_SCRIPT)
    g10 = importlib.util.module_from_spec(spec); sys.modules["g10"] = g10; spec.loader.exec_module(g10)
    base, x, prov = load_sets()
    genders = read_gender_metadata(DatasetPaths(DATA_ROOT).gender_metadata)
    runs = {"control": {}, "w2": {}}
    for s in SPLITS:
        for m in SEEDS:
            rc = g10.evaluate_one(base, genders, control_dir(s, m))
            rt = g10.evaluate_one(x, genders, treatment_dir(s, m))
            fc, ft = dict(rc["validation_fingerprint"]), dict(rt["validation_fingerprint"])
            fc.pop("val_features_sha256"); ft.pop("val_features_sha256")  # differs by design (voice matrix)
            assert fc == ft, "validation trials/speakers differ"
            assert rc["reproduction_max_abs_diff"] == 0.0 and rt["reproduction_max_abs_diff"] == 0.0
            runs["control"][f"{s}|{m}"], runs["w2"][f"{s}|{m}"] = rc, rt
            print(s, m, round(rc["selection_eer_percent"], 3), round(rt["selection_eer_percent"], 3), rt["best_epoch"], flush=True)
    keys = {"sel": "selection_eer_percent", "gen": "local_gender_english_eer_percent", "std": "local_standard_english_eer_percent",
            "sg_neg": "local_standard_english_same_gender_neg_eer_percent", "cg_neg": "local_standard_english_cross_gender_neg_eer_percent",
            "sg_dprime": "local_standard_english_same_gender_neg_dprime"}
    summ = {}
    for short, k in keys.items():
        c = np.array([[runs["control"][f"{s}|{m}"][k] for m in SEEDS] for s in SPLITS])
        t = np.array([[runs["w2"][f"{s}|{m}"][k] for m in SEEDS] for s in SPLITS])
        summ[short] = {"control": c.tolist(), "w2": t.tolist(), "split_delta": (t.mean(1) - c.mean(1)).tolist(),
                       "delta": float((t.mean(1) - c.mean(1)).mean()), "control_mean": float(c.mean()), "w2_mean": float(t.mean())}
    crit = decide(summ["sel"]["split_delta"], summ["gen"]["delta"], summ["std"]["delta"])
    out = {"preregistration_sha256": sha_file(PREREG), "protocol_sha256": PINS[PROTOCOL], "feature_files_sha256": feats,
           "label": "local English-only selection EER on held-out training identities; not official scores",
           "runs": runs, "summary": summ, "criteria": crit}
    write_new(OUT / "w2_evaluation.json", out)
    print(json.dumps(crit, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gate", "evaluate"):
        p = sub.add_parser(name); p.add_argument("--execution-approved", action="store_true")
    t = sub.add_parser("train"); t.add_argument("--split", type=int, choices=SPLITS, required=True)
    t.add_argument("--seed", type=int, choices=SEEDS, required=True); t.add_argument("--execution-approved", action="store_true")
    a = ap.parse_args()
    if not a.execution_approved:
        raise SystemExit("refusing: --execution-approved is required")
    return {"gate": cmd_gate, "train": cmd_train, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
