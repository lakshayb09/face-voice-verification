"""G6B: seed replication (seeds 2, 3) of A1 lr 1e-4 with ECAPA vs ResNet293-LM voice, splits 1-4.

Reuse, not re-implementation:
  * ECAPA arm  -> trained by the EXACT control command (scripts/phase1_resume.sh run_one for a1_pair lr1e-4):
                  python -m flag2027.train --data-root D:\\FLAG2027 --output-dir D --max-epochs 800 --patience 100
                    --pair-loss-weight 1.0 --pair-margin 0.2 --learning-rate 1e-4 --split-seed S --seed M --pair-sampling-seed M
                  (launched by run_g6b.sh; this file only verifies its config afterwards).
  * ResNet arm -> the G6 wrapper's load_sets() (row-verified ResNet voice swap) + repo prepare()/run_training().
  * Evaluation -> the G6 wrapper's evaluate_one()/breakdown() for every run (identical code for both arms).
Seed convention (docs/A3_COSINE_SHARED_EXPERIMENT.md step 3): seed = pair_sampling_seed = M; local_pairs_seed stays 1,
so the validation trials are identical across seeds and arms (asserted).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.dont_write_bytecode = True
G6_DIR = Path(r"D:\FLAG2027_work\runs\g6_a1_resnet293_seed1")
OUT = Path(r"D:\FLAG2027_work\runs\g6b_seed_replication")
sys.path.insert(0, str(G6_DIR))
import g6_a1_resnet293 as g6  # noqa: E402  (read-only reuse)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from flag2027.config import TrainConfig, resolve_device  # noqa: E402
from flag2027.data import read_gender_metadata  # noqa: E402
from flag2027.paths import DatasetPaths  # noqa: E402
from flag2027.train import prepare, run_training  # noqa: E402

SEEDS = (2, 3)
ARMS = ("ecapa", "resnet293")
VOICE_DIM = {"ecapa": 192, "resnet293": 256}


def run_dir(arm, s, m):
    return OUT / f"{arm}_split{s}_seed{m}_lr1e-4"


def expected_config(arm, s, m):
    ctrl = json.loads((g6.control_dir(s) / "config.json").read_text())
    cfg = TrainConfig.from_dict({**ctrl, "seed": m, "pair_sampling_seed": m, "voice_dim": VOICE_DIM[arm]})
    diff = {k: [ctrl.get(k), v] for k, v in asdict(cfg).items() if ctrl.get(k) != v}
    allowed = {"seed", "pair_sampling_seed"} | ({"voice_dim"} if arm == "resnet293" else set())
    if set(diff) != allowed or set(ctrl) != set(asdict(cfg)):
        raise RuntimeError(f"{arm} s{s} m{m}: config differs from control beyond seed/voice: {diff}")
    return cfg, diff


def equivalence(base, res, genders, s, m):
    ce, _ = expected_config("ecapa", s, m)
    cr, _ = expected_config("resnet293", s, m)
    c1 = TrainConfig.from_dict(json.loads((g6.control_dir(s) / "config.json").read_text()))
    pe, pr, p1 = prepare(base, genders, ce), prepare(res, genders, cr), prepare(base, genders, c1)
    out = {}
    for tag, other in (("vs_resnet", pr), ("vs_seed1_control", p1)):
        out[f"speakers_equal_{tag}"] = pe.train_speakers == other.train_speakers and pe.val_speakers == other.val_speakers
        out[f"class_mapping_equal_{tag}"] = pe.class_mapping == other.class_mapping
        for n in ("train_face", "val_face", "train_targets", "train_genders"):
            out[f"{n}_equal_{tag}"] = bool(torch.equal(getattr(pe, n), getattr(other, n)))
        for k in pe.local_pairs:
            a, b = pe.local_pairs[k], other.local_pairs[k]
            out[f"{k}_trials_equal_{tag}"] = bool(np.array_equal(a.voice_rows, b.voice_rows)
                                                  and np.array_equal(a.face_rows, b.face_rows) and np.array_equal(a.labels, b.labels))
    out["ecapa_voice_equal_seed1_control"] = bool(torch.equal(pe.train_voice, p1.train_voice) and torch.equal(pe.val_voice, p1.val_voice))
    out["voice_shapes"] = [list(pe.train_voice.shape), list(pr.train_voice.shape)]
    ok = all(v for k, v in out.items() if "equal" in k)
    return ok, out, pr, cr


def cmd_verify(_):
    base, res, prov = g6.load_sets()
    genders = read_gender_metadata(DatasetPaths(g6.DATA_ROOT).gender_metadata)
    rep, allok = {"provenance": prov, "runs": {}}, True
    for m in SEEDS:
        for s in g6.SPLITS:
            ok, out, _, _ = equivalence(base, res, genders, s, m)
            out["config_diff_vs_control"] = {a: expected_config(a, s, m)[1] for a in ARMS}
            rep["runs"][f"split{s}_seed{m}"] = out
            allok &= ok
            print(f"split{s} seed{m}", "OK" if ok else "FAIL", out["config_diff_vs_control"], flush=True)
    rep["all_passed"] = bool(allok)
    p = OUT / "g6b_verify.json"
    p.write_text(json.dumps(rep, indent=2, default=str))
    print("ALL PASSED" if allok else "VERIFY FAILED")
    return 0 if allok else 1


def cmd_train_resnet(a):
    s, m = a.split, a.seed
    d = run_dir("resnet293", s, m)
    if d.exists():
        raise SystemExit(f"{d} exists; refusing")
    base, res, prov = g6.load_sets()
    genders = read_gender_metadata(DatasetPaths(g6.DATA_ROOT).gender_metadata)
    ok, out, prepared, cfg = equivalence(base, res, genders, s, m)
    if not ok:
        raise SystemExit(f"equivalence failed {out}")
    d.mkdir(parents=True)
    (d / "g6b_provenance.json").write_text(json.dumps({"provenance": prov, "equivalence": out, "command": sys.argv,
                                                       "voice_feature": "resnet293_lm_v1"}, indent=2, default=str))
    device = resolve_device("auto")
    if device.type != "cuda":
        raise SystemExit("CUDA unavailable; stopping")
    t = time.perf_counter()
    print(json.dumps(run_training(prepared, cfg, d, device, False), indent=2))
    (d / "g6b_wall_seconds.txt").write_text(f"{time.perf_counter() - t:.1f}\n")
    return 0


def cmd_check_config(a):
    """After an ECAPA CLI run: its saved config must equal the expected (control + seed) config exactly."""
    cfg, _ = expected_config(a.arm, a.split, a.seed)
    saved = json.loads((run_dir(a.arm, a.split, a.seed) / "config.json").read_text())
    if saved != asdict(cfg):
        raise SystemExit(f"saved config differs: { {k: (saved.get(k), v) for k, v in asdict(cfg).items() if saved.get(k) != v} }")
    print("config OK")
    return 0


def cmd_evaluate(_):
    base, res, prov = g6.load_sets()
    genders = read_gender_metadata(DatasetPaths(g6.DATA_ROOT).gender_metadata)
    device = resolve_device("auto")
    R = {"provenance": prov, "runs": {}}
    for m in SEEDS:
        for s in g6.SPLITS:
            for arm in ARMS:
                cfg, _ = expected_config(arm, s, m)
                d = run_dir(arm, s, m)
                saved = json.loads((d / "config.json").read_text())
                if saved != asdict(cfg):
                    raise SystemExit(f"{d}: saved config differs from expected")
                r = g6.evaluate_one(base if arm == "ecapa" else res, d, genders, device)
                if abs(r["selection_eer_percent"] - r["logged_best_selection"]) > 1e-4:
                    raise SystemExit(f"{d}: re-evaluation does not reproduce logged best")
                R["runs"][f"{arm}_split{s}_seed{m}"] = r
                print(arm, s, m, round(r["selection_eer_percent"], 3), flush=True)
    p = OUT / "g6b_evaluation.json"
    if p.exists():
        raise SystemExit("g6b_evaluation.json exists")
    p.write_text(json.dumps(R, indent=2, default=float))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    t = sub.add_parser("train-resnet"); t.add_argument("--split", type=int, required=True); t.add_argument("--seed", type=int, choices=SEEDS, required=True)
    c = sub.add_parser("check-config"); c.add_argument("--arm", choices=ARMS, required=True)
    c.add_argument("--split", type=int, required=True); c.add_argument("--seed", type=int, choices=SEEDS, required=True)
    sub.add_parser("evaluate")
    a = ap.parse_args()
    return {"verify": cmd_verify, "train-resnet": cmd_train_resnet, "check-config": cmd_check_config,
            "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
