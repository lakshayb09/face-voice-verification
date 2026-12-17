"""W1 -- ArcFace identity objective on A1's fused embedding (s=16, m=0.2). External wrapper; no repository edits.

Implements PREREGISTRATION_W1.md and research_programme_w123/PROTOCOL_SHARED.md exactly. Nothing runs on import.
Every executing subcommand requires --execution-approved (pass only after the user's explicit approval of that step),
verifies the pinned files, and refuses to overwrite outputs.

In-memory changes during a run (all restored afterwards):
  1. flag2027.train.train_one_epoch: exactly one source line replaced
        "        ce_loss = F.cross_entropy(logits, targets)"  ->  "        ce_loss, logits = _ID_LOSS(fused, logits, targets)"
  2. flag2027.train.build_model (ArcFace mode only): original model + `arc_head` (W in R^{n_classes x dim_embed}, own RNG)
  3. flag2027.train.validate: original result returned unchanged; afterwards a read-only training-pair EER monitor.

Subcommands
  gate-c   --execution-approved                     unit tests (w1_gate_c_tests.py), no training
  gate-a   --execution-approved                     ArcFace OFF, 3 epochs, split 1 seeds 1,2: byte-identity vs references
  gate-b   --execution-approved                     ArcFace OFF, full run split 1 seed 1: byte-identity vs A1 (fail-closed)
  train    --split S --seed M --execution-approved  one ArcFace run (requires gates C, A, B recorded PASS)
  evaluate --execution-approved                     24-checkpoint evaluation + pre-registered criteria
"""
from __future__ import annotations

import __future__ as _future
import argparse
import contextlib
import difflib
import hashlib
import importlib.util
import inspect
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.dont_write_bytecode = True

REPO = Path(r"<PROJECT_ROOT>")
DATA_ROOT = Path(r"D:\FLAG2027")
WORK = Path(r"D:\FLAG2027_work")
OUT = WORK / "runs" / "w1_arcface"
PROTOCOL = WORK / "runs" / "research_programme_w123" / "PROTOCOL_SHARED.md"
PREREG = OUT / "PREREGISTRATION_W1.md"
SUBSETS = WORK / "runs" / "g10_a1_42_identities" / "subsets.json"
G10_SCRIPT = WORK / "runs" / "g10_a1_42_identities" / "g10_a1_42.py"
MANIFEST = WORK / "manifests" / "train_dedup_v1" / "train_full_manifest.csv"
PINS = {
    PREREG: "21454116f46e041d5dcd264a025c69c7f6e9b40cb085b6a7d1172cdf87bac5e5",
    PROTOCOL: "350b08af4193f7dfe443537ef4a7ffda537a00c29ddb77874d985d3eea95db35",
    REPO / "flag2027" / "train.py": "b0c9daa9a332df0807155ef960eb0fead58a3df9094d6a0a0769c35f883d811c",
    REPO / "flag2027" / "pairwise.py": "3885e2db87ca62dcefd6b6185d4236c5dfcc035309e5550735ce6025ddf3e570",
    REPO / "flag2027" / "model.py": "0a04fafdb0955594541e3ec515e2f116d0df63f902997d58af356e7651a59dfb",
    REPO / "flag2027" / "splits.py": "f7e70d17e73f46868a2956cae85f5ca393b0ad63a8fcc2f3b96f1e32375ab396",
    REPO / "flag2027" / "config.py": "213926d3ba2ebb3f39c5e8661a785084913ba97e0e65a1671900ecab5a6cc739",
    REPO / "flag2027" / "data.py": "1e338c04633b067ffb209a09a67d90edf91f5e356d507a3e8136252aef8733fe",
    REPO / "flag2027" / "evaluation.py": "b3f6afcb8902d03754793c6b129f4d20180aa56924e1a1e38b9294ef130bd7b9",
    REPO / "flag2027" / "eer.py": "102325fc87a48649582787a5e6ae34a1f36c03f4c4a00dd32ad82acf39a29248",
    REPO / "flag2027" / "paths.py": "054ec4d9f59e7b5f0ae527619f882e8d9920508ec57e763d1efc1233627b1ece",
    MANIFEST: "96b8b0d54b1b744798ff75deca63f2ac1a737f43d25717a853e989328d086aa9",
    SUBSETS: "16afd8961dcfa655540529c5936308f0c2bbbeb9047420af90a8e43d5950ab31",
    G10_SCRIPT: "43e4fd81e4888b40a475a3a14893845084e5142b3d95d8de5879204893984480",
}
SPLITS, SEEDS = (1, 2, 3, 4), (1, 2, 3)
ORIGINAL_LINE = "        ce_loss = F.cross_entropy(logits, targets)\n"
PATCHED_LINE = "        ce_loss, logits = _ID_LOSS(fused, logits, targets)\n"
S_SCALE, MARGIN = 16.0, 0.2
COS_M, SIN_M = math.cos(MARGIN), math.sin(MARGIN)
TH = math.cos(math.pi - MARGIN)          # fallback threshold: theta + m > pi  <=>  cos(theta) < cos(pi - m)
MM = math.sin(math.pi - MARGIN) * MARGIN
CLAMP = 1e-7
HEAD_SEED_BASE = 2000

GATE_A_REFS = {
    (1, 1): (WORK / "runs" / "g10_a1_42_identities" / "preflight" / "equivalence_split1_56ids_3epochs", {
        "best.pt": "9024fef096fb144f361e37849c0a3fc471a33d56848c316d29a776099c4f0568",
        "last.pt": "7ea906a16609d7442fdc00d085c21ff3862a25577739f7d074ed2f8d192a6c9d",
        "metrics.jsonl": "b717265aec3c23ca807fbd3fa013b93b7d0a507443c48bc737143e4bdb2513ea",
        "config.json": "33c640c40bbb4096d36e6e5d59e2fb5617bc90c67fff0045739d24b5c8c3314a"}),
    (1, 2): (WORK / "runs" / "g10_2_a1_42_identities_seeds23" / "preflight" / "original_cli_split1_seed2_56ids_3epochs", {
        "best.pt": "218a16159a3a49a1e8c901906e769508170726992a891ce073263b5044382b27",
        "last.pt": "b55e0303c0a9b29a0eb4d315a9346342e674516b6392f3e6e908b7cc095fbdb2",
        "metrics.jsonl": "9ec78134c12576d4f52e184ba26f948ebbc62ef9c3c1d82c11ad6d085538db01",
        "config.json": "27250243d4ec785b5f18b35b84389c9b1d476843d44426d3b86db566c92c3773"}),
}
GATE_B_REF = (REPO / "runs" / "a1_pair" / "split1_seed1_w1_m0.2_lr1e-4", {
    "best.pt": "954092b931651d829fc84a4bdcc1524788eb6fb9cffe77fb4c4c250b78f0ad8b",
    "last.pt": "e79effcb7e2f12ac6bc04efad556b6f44defd9cb29418b21c42925aafd75fcb3",
    "metrics.jsonl": "18f1bd693ea2345275e532b3cca42fd5b0e644119cc3c2b83c7495f2205c3d01",
    "config.json": "c217ad8db0fe8a464cf14ca9d4d5a7d5c2915f0f52d004505d6f7104b0d55d9f"})


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_pins():
    bad = {str(p): sha_file(p) for p, h in PINS.items() if sha_file(p) != h}
    if bad:
        raise SystemExit(f"pinned file mismatch: {bad}")


def write_new(path: Path, obj):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _repo():
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import flag2027.train as train_mod
    return train_mod


def control_dir(s, m):
    if m == 1:
        return REPO / "runs" / "a1_pair" / f"split{s}_seed1_w1_m0.2_lr1e-4"
    return WORK / "runs" / "g6b_seed_replication" / f"ecapa_split{s}_seed{m}_lr1e-4"


def treatment_dir(s, m):
    return OUT / f"arc_split{s}_seed{m}"


# ================================================================================================= ArcFace maths
def arcface_terms(x, W, targets, s=S_SCALE, m=MARGIN):
    """Return (margin logits, plain logits s*cos, cos, target-fallback mask). Float32; no RNG; no acos."""
    import torch
    import torch.nn.functional as F
    cos_m, sin_m = math.cos(m), math.sin(m)
    th, mm = math.cos(math.pi - m), math.sin(math.pi - m) * m
    xn = F.normalize(x.float(), dim=1, eps=1e-12)
    wn = F.normalize(W.float(), dim=1, eps=1e-12)
    cos = (xn @ wn.t()).clamp(-1.0 + CLAMP, 1.0 - CLAMP)
    sin = torch.sqrt((1.0 - cos * cos).clamp(min=0.0))
    phi = cos * cos_m - sin * sin_m                      # cos(theta + m)
    phi = torch.where(cos > th, phi, cos - mm)           # standard ArcFace fallback for theta + m > pi
    onehot = F.one_hot(targets, num_classes=W.size(0)).to(cos.dtype)
    margin_logits = s * (onehot * phi + (1.0 - onehot) * cos)
    tgt_cos = cos.gather(1, targets.view(-1, 1)).squeeze(1)
    return margin_logits, s * cos, cos, tgt_cos <= th


def make_head(n_classes, dim, seed):
    """ArcFace head W in R^{n_classes x dim}; Xavier-uniform bound; own CPU generator (global RNG untouched)."""
    import torch
    import torch.nn as nn

    class ArcHead(nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            a = math.sqrt(6.0 / (n_classes + dim))
            w = torch.empty(n_classes, dim, dtype=torch.float32)
            w.uniform_(-a, a, generator=g)
            self.weight = nn.Parameter(w)

    return ArcHead()


class IdLoss:
    """_ID_LOSS for the patched line. mode 'off' = original CE (bit-identical); mode 'arc' = ArcFace."""

    def __init__(self, mode, head_ref, monitor, monitor_head=None):
        assert mode in ("off", "arc")
        self.mode, self.head_ref, self.monitor, self.monitor_head = mode, head_ref, monitor, monitor_head

    def __call__(self, fused, logits, targets):
        import torch
        import torch.nn.functional as F
        if self.mode == "off":
            ce = F.cross_entropy(logits, targets)
            if self.monitor is not None and self.monitor_head is not None:
                with torch.no_grad():
                    _, _, cos, fb = arcface_terms(fused.detach(), self.monitor_head.to(fused.device), targets)
                    self.monitor.on_batch(cos, targets, fb, None)
            return ce, logits
        head = self.head_ref["head"]
        margin_logits, plain, cos, fb = arcface_terms(fused, head.weight, targets)
        ce = F.cross_entropy(margin_logits, targets)
        if self.monitor is not None:
            with torch.no_grad():
                self.monitor.on_batch(cos.detach(), targets, fb, float(head.weight.detach().norm()))
        return ce, plain


# ================================================================================================= context and monitor
class Context:
    def __init__(self, s, m, max_epochs=None):
        import numpy as np
        train_mod = _repo()
        from flag2027.config import TrainConfig
        from flag2027.data import load_training_set, read_gender_metadata
        from flag2027.paths import DatasetPaths
        from flag2027.splits import build_local_pairs
        self.s, self.m = s, m
        self.cfg = TrainConfig.from_dict(json.loads((control_dir(s, m) / "config.json").read_text()))
        assert self.cfg.seed == m and self.cfg.pair_sampling_seed == m and self.cfg.split_seed == s
        if max_epochs is not None:
            self.cfg = replace(self.cfg, max_epochs=max_epochs)
        paths = DatasetPaths(DATA_ROOT)
        self.training = load_training_set(paths, self.cfg.face_dim, self.cfg.voice_dim)
        self.genders = read_gender_metadata(paths.gender_metadata)
        self.prepared = train_mod.prepare(self.training, self.genders, self.cfg)
        spk = self.training.speaker_ids
        self.train_rows = np.flatnonzero(np.isin(spk, self.prepared.train_speakers))
        assert np.array_equal(self.prepared.train_face.numpy(), self.training.face[self.train_rows])
        # fixed training-pair set for the memorisation monitor (repo builder, local numpy RNG only)
        self.train_pairs = build_local_pairs(spk[self.train_rows], self.genders, 1, same_gender_negatives=False)
        sub = json.loads(SUBSETS.read_text())["splits"][str(s)]
        fp = val_fingerprint(self.prepared)
        for k, v in fp.items():
            assert sub[k] == v, f"validation fingerprint mismatch: {k}"
        self.val_fingerprint = fp


def arr_sha(*arrays):
    import numpy as np
    import torch
    h = hashlib.sha256()
    for a in arrays:
        a = a.numpy() if torch.is_tensor(a) else np.asarray(a)
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def val_fingerprint(prepared):
    return {"val_speakers": list(prepared.val_speakers), "val_features_sha256": arr_sha(prepared.val_face, prepared.val_voice),
            **{f"{k}_sha256": arr_sha(p.voice_rows, p.face_rows, p.labels) for k, p in prepared.local_pairs.items()}}


class Monitor:
    """Read-only per-epoch statistics. Draws no RNG; never modifies tensors used by training."""

    def __init__(self, ctx, out_path=None):
        self.ctx, self.out_path, self.epoch, self.records = ctx, out_path, 0, []
        self._reset()

    def _reset(self):
        self.tgt, self.non, self.fb, self.n, self.wn = 0.0, 0.0, 0, 0, None

    def on_batch(self, cos, targets, fb, wnorm):
        import torch
        onehot = torch.nn.functional.one_hot(targets, num_classes=cos.size(1)).bool()
        self.tgt += float(cos[onehot].sum()); self.non += float(cos[~onehot].mean()) * cos.size(0)
        self.fb += int(fb.sum()); self.n += int(cos.size(0)); self.wn = wnorm

    def on_validate(self, model, prepared, config, device):
        import torch
        train_mod = _repo()
        from flag2027.eer import HIGHER_IS_MATCH, compute_eer
        from flag2027.model import match_scores
        tp = self.ctx.train_pairs
        with torch.no_grad():
            f, v = train_mod._embeddings(model, prepared.train_face[tp.face_rows], prepared.train_voice[tp.voice_rows],
                                         config.eval_batch_size, device)
            sc = match_scores(f, v).numpy()
        self.epoch += 1
        rec = {"epoch": self.epoch, "train_pair_eer_percent": float(compute_eer(sc, tp.labels, score_direction=HIGHER_IS_MATCH).eer_percent),
               "mean_target_cos": self.tgt / max(self.n, 1), "mean_nontarget_cos": self.non / max(self.n, 1),
               "fallback_fraction": self.fb / max(self.n, 1), "head_weight_norm": self.wn}
        self.records.append(rec)
        if self.out_path is not None:
            with open(self.out_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        self._reset()


# ================================================================================================= the patch
def build_patched_train_one_epoch(id_loss):
    train_mod = _repo()
    src = inspect.getsource(train_mod.train_one_epoch)
    if src.count(ORIGINAL_LINE) != 1:
        raise SystemExit("original CE line not found exactly once")
    new_src = src.replace(ORIGINAL_LINE, PATCHED_LINE)
    diff = [l for l in difflib.unified_diff(src.splitlines(), new_src.splitlines(), lineterm="", n=0)
            if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))]
    if diff != ["-" + ORIGINAL_LINE.rstrip("\n"), "+" + PATCHED_LINE.rstrip("\n")]:
        raise SystemExit(f"unexpected diff: {diff}")
    g = dict(train_mod.__dict__)
    g["_ID_LOSS"] = id_loss
    code = compile(new_src, "<w1 patched train_one_epoch>", "exec", flags=_future.annotations.compiler_flag, dont_inherit=True)
    exec(code, g)
    return g["train_one_epoch"], {"original_source_sha256": hashlib.sha256(src.encode()).hexdigest(),
                                  "patched_source_sha256": hashlib.sha256(new_src.encode()).hexdigest(), "diff": diff}


@contextlib.contextmanager
def patched(mode, m, monitor):
    """Install the W1 patch for one run and restore everything afterwards."""
    train_mod = _repo()
    orig_toe, orig_build, orig_validate = train_mod.train_one_epoch, train_mod.build_model, train_mod.validate
    head_ref = {"head": None}
    monitor_head = None
    if mode == "off":
        monitor_head = make_head(56, 128, HEAD_SEED_BASE + m).weight.detach()  # stand-alone; not in any optimizer
    fn, info = build_patched_train_one_epoch(IdLoss(mode, head_ref, monitor, monitor_head))

    def build_w1(config, n_classes, device, prepared=None):
        model = orig_build(config, n_classes, device, prepared)
        head = make_head(n_classes, config.dim_embed, HEAD_SEED_BASE + m).to(device)
        model.add_module("arc_head", head)
        head_ref["head"] = head
        return model

    def validate_w1(model, prepared, config, device):
        out = orig_validate(model, prepared, config, device)
        if monitor is not None:
            monitor.on_validate(model, prepared, config, device)
        return out

    train_mod.train_one_epoch = fn
    train_mod.validate = validate_w1
    if mode == "arc":
        train_mod.build_model = build_w1
    try:
        yield info
    finally:
        train_mod.train_one_epoch, train_mod.build_model, train_mod.validate = orig_toe, orig_build, orig_validate


def run_patched(ctx, mode, out_dir: Path, monitor_name="arc_epochs.jsonl"):
    train_mod = _repo()
    from flag2027.config import resolve_device
    if out_dir.exists():
        raise SystemExit(f"refusing: {out_dir} exists")
    out_dir.mkdir(parents=True)
    mon = Monitor(ctx, out_dir / monitor_name)
    with patched(mode, ctx.m, mon) as info:
        result = train_mod.run_training(ctx.prepared, ctx.cfg, out_dir, resolve_device("auto"), resume=False)
    return result, info, mon


# ================================================================================================= comparisons
def compare_checkpoints(a, b):
    import torch
    A = torch.load(a, map_location="cpu", weights_only=True); B = torch.load(b, map_location="cpu", weights_only=True)
    diffs = []

    def cmp(x, y, path):
        if torch.is_tensor(x) or torch.is_tensor(y):
            if not (torch.is_tensor(x) and torch.is_tensor(y) and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)):
                diffs.append(path)
        elif isinstance(x, dict) and isinstance(y, dict):
            if set(x) != set(y):
                diffs.append(path + ".<keys>")
            for k in set(x) & set(y):
                cmp(x[k], y[k], f"{path}.{k}")
        elif isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            if len(x) != len(y):
                diffs.append(path + ".<len>")
            for i, (u, v) in enumerate(zip(x, y)):
                cmp(u, v, f"{path}[{i}]")
        elif x != y:
            diffs.append(path)
    cmp(A, B, "ckpt")
    return diffs


def first_metrics_divergence(a: Path, b: Path):
    la, lb = a.read_text().splitlines(), b.read_text().splitlines()
    for i, (x, y) in enumerate(zip(la, lb)):
        if x != y:
            ja, jb = json.loads(x), json.loads(y)
            return {"line": i + 1, "keys": sorted(k for k in set(ja) | set(jb) if ja.get(k) != jb.get(k))}
    return None if len(la) == len(lb) else {"line": min(len(la), len(lb)) + 1, "keys": ["<length>"]}


def gate_passed(name):
    p = OUT / f"gate_{name}_result.json"
    return p.exists() and json.loads(p.read_text()).get("pass") is True


# ================================================================================================= subcommands
def cmd_gate_c(_):
    spec = importlib.util.spec_from_file_location("w1_gate_c_tests", OUT / "w1_gate_c_tests.py")
    t = importlib.util.module_from_spec(spec); sys.modules["w1_gate_c_tests"] = t; spec.loader.exec_module(t)
    res = t.run_all(sys.modules[__name__])
    res["tests_sha256"] = sha_file(OUT / "w1_gate_c_tests.py"); res["wrapper_sha256"] = sha_file(Path(__file__))
    write_new(OUT / "gate_c_result.json", res)
    print("GATE C", "PASS" if res["pass"] else "FAIL", json.dumps({k: v["pass"] for k, v in res["tests"].items()}))
    return 0 if res["pass"] else 1


def _equivalence_run(s, m, max_epochs, refdir, expected, outdir):
    import torch
    ctx = Context(s, m, max_epochs=max_epochs)
    result, info, mon = run_patched(ctx, "off", outdir)
    hashes = {f: sha_file(outdir / f) for f in expected}
    ok = all(hashes[f] == expected[f] for f in expected)
    tensor_diffs = {f: compare_checkpoints(outdir / f, refdir / f) for f in ("best.pt", "last.pt")}
    ok = ok and not any(tensor_diffs.values())
    return {"dir": str(outdir), "reference": str(refdir), "hashes": hashes, "expected": expected,
            "byte_identical": {f: hashes[f] == expected[f] for f in expected}, "tensor_diffs": tensor_diffs,
            "first_metrics_divergence": None if ok else first_metrics_divergence(outdir / "metrics.jsonl", refdir / "metrics.jsonl"),
            "patch": info, "result": result, "pass": bool(ok)}


def cmd_gate_a(_):
    if not gate_passed("c"):
        raise SystemExit("gate C not recorded PASS")
    out = {"gate": "A", "mode": "ArcFace OFF", "runs": {}, "pass": False}
    ok_all = True
    for (s, m), (ref, expected) in GATE_A_REFS.items():
        r = _equivalence_run(s, m, 3, ref, expected, OUT / "gate_a" / f"split{s}_seed{m}_3ep")
        out["runs"][f"{s}|{m}"] = r; ok_all &= r["pass"]
        print(s, m, "PASS" if r["pass"] else "FAIL", r["byte_identical"], flush=True)
        if not r["pass"]:
            break
    out["pass"] = bool(ok_all)
    write_new(OUT / "gate_a_result.json", out)
    print("GATE A", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


def cmd_gate_b(_):
    if not (gate_passed("c") and gate_passed("a")):
        raise SystemExit("gates C and A not both recorded PASS")
    ref, expected = GATE_B_REF
    r = _equivalence_run(1, 1, None, ref, expected, OUT / "gate_b" / "split1_seed1_full")
    r.update(gate="B", mode="ArcFace OFF", policy="fail-closed: no automatic rerun; no relaxation; read-only investigation only")
    write_new(OUT / "gate_b_result.json", r)
    print("GATE B", "PASS" if r["pass"] else "FAIL", r["byte_identical"], r["first_metrics_divergence"])
    return 0 if r["pass"] else 1


def cmd_train(a):
    if not (gate_passed("c") and gate_passed("a") and gate_passed("b")):
        raise SystemExit("gates C, A and B must all be recorded PASS")
    import torch
    s, m = a.split, a.seed
    ctx = Context(s, m)
    d = treatment_dir(s, m)
    if d.exists():
        raise SystemExit(f"refusing: {d} exists")
    d.mkdir(parents=True)
    write_new(d / "arc.json", {"scale": S_SCALE, "margin": MARGIN, "head_seed": HEAD_SEED_BASE + m, "init": "uniform(+-sqrt(6/(C+D)))",
                               "insertion": "train.py:206 ce_loss line -> _ID_LOSS(fused, logits, targets)", "split": s, "seed": m,
                               "control_dir": str(control_dir(s, m)), "validation_fingerprint": ctx.val_fingerprint,
                               "wrapper_sha256": sha_file(Path(__file__)), "preregistration_sha256": PINS[PREREG],
                               "protocol_sha256": PINS[PROTOCOL], "torch": torch.__version__, "cuda": torch.version.cuda,
                               "command": " ".join(sys.argv), "resume_allowed": False})
    train_mod = _repo()
    from flag2027.config import resolve_device
    mon = Monitor(ctx, d / "arc_epochs.jsonl")
    with patched("arc", m, mon) as info:
        result = train_mod.run_training(ctx.prepared, ctx.cfg, d, resolve_device("auto"), resume=False)
    cfg_ok = sha_file(d / "config.json") == sha_file(control_dir(s, m) / "config.json")
    for f in ("best.pt", "last.pt"):
        (d / f"{f}.sha256").write_text(sha_file(d / f) + "\n")
    write_new(d / "run_provenance.json", {"patch": info, "result": result, "config_equals_control": cfg_ok})
    print(json.dumps({"result": result, "config_equals_control": cfg_ok}))
    return 0 if cfg_ok else 1


def evaluate_one_w1(g10, training, genders, d):
    """g10.evaluate_one with one documented difference: `arc_head.*` keys are removed (and recorded) before a strict
    load into the repository FOP. Scoring uses only face_out/voice_out, which never depend on the ArcFace head."""
    import numpy as np
    import torch
    state = g10.load_checkpoint(d / g10.BEST_CHECKPOINT, torch.device("cpu"))
    removed = sorted(k for k in state["model"] if k.startswith("arc_head."))
    sd = {k: v for k, v in state["model"].items() if not k.startswith("arc_head.")}
    cfg = g10.TrainConfig.from_dict(state["config"])
    prep = g10.prepare(training, genders, cfg)
    assert state["val_speakers"] == list(prep.val_speakers) and state["train_speakers"] == list(prep.train_speakers)
    device = g10.resolve_device("auto")
    model = g10.build_model(cfg, len(state["class_mapping"]), device); model.load_state_dict(sd, strict=True); model.eval()
    val = np.isin(training.speaker_ids, prep.val_speakers)
    r = g10.breakdown(model, prep, cfg, device, genders, training.speaker_ids[val])
    rows = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l.strip()]
    logged = next(x for x in rows if x["epoch"] == state["epoch"])
    keys = ("local_standard_english_eer_percent", "local_gender_english_eer_percent", "selection_eer_percent")
    r["reproduction_max_abs_diff"] = max(abs(r[k] - logged[k]) for k in keys)
    r.update(removed_keys=removed, checkpoint_epoch=int(state["epoch"]), last_epoch=rows[-1]["epoch"],
             best_sha256=sha_file(d / g10.BEST_CHECKPOINT), validation_fingerprint=g10.val_fingerprint(prep), path=str(d))
    return r


def decide(D, dg, ds):
    """Shared protocol section 4 (D1.2 rules) + provisional flag. D: per-split deltas (4)."""
    import numpy as np
    D = np.asarray(D, float); total = float(D.sum()); delta = float(D.mean())
    loso = [float(np.delete(D, i).mean()) for i in range(len(D))]
    contrib = [float(-x / -total) for x in D] if total < 0 else None
    rule60 = bool(contrib is not None and max(contrib) <= 0.60)
    supported = delta <= -1.0 and int((D < 0).sum()) >= 3 and all(x < 0 for x in loso) and rule60 and dg <= 0.25 and ds <= 0.5
    rejected = delta >= -0.3 or dg > 0.5 or int((D > 1.0).sum()) >= 2
    outcome = "SUPPORTED (PROVISIONAL - independent confirmation required)" if supported else ("REJECTED" if rejected else "INCONCLUSIVE")
    return {"delta": delta, "split_deltas": D.tolist(), "n_negative": int((D < 0).sum()), "loso": loso, "contributions": contrib,
            "rule60_pass": rule60, "delta_gen": dg, "delta_std": ds, "n_worse_gt_1pp": int((D > 1.0).sum()), "outcome": outcome}


def cmd_evaluate(_):
    import numpy as np
    for s in SPLITS:
        for m in SEEDS:
            if not (treatment_dir(s, m) / "best.pt").exists():
                raise SystemExit(f"missing W1 run split {s} seed {m}")
    spec = importlib.util.spec_from_file_location("g10", G10_SCRIPT)
    g10 = importlib.util.module_from_spec(spec); sys.modules["g10"] = g10; spec.loader.exec_module(g10)
    training, genders = g10.load()
    runs = {"control": {}, "w1": {}}
    for s in SPLITS:
        for m in SEEDS:
            rc = evaluate_one_w1(g10, training, genders, control_dir(s, m))
            rt = evaluate_one_w1(g10, training, genders, treatment_dir(s, m))
            assert rc["validation_fingerprint"] == rt["validation_fingerprint"]
            assert rc["reproduction_max_abs_diff"] == 0.0 and rt["reproduction_max_abs_diff"] == 0.0
            assert rc["removed_keys"] == [] and rt["removed_keys"] == ["arc_head.weight"]
            runs["control"][f"{s}|{m}"], runs["w1"][f"{s}|{m}"] = rc, rt
            print(s, m, round(rc["selection_eer_percent"], 3), round(rt["selection_eer_percent"], 3), flush=True)
    keys = {"sel": "selection_eer_percent", "gen": "local_gender_english_eer_percent", "std": "local_standard_english_eer_percent",
            "sg_neg": "local_standard_english_same_gender_neg_eer_percent", "cg_neg": "local_standard_english_cross_gender_neg_eer_percent",
            "sg_dprime": "local_standard_english_same_gender_neg_dprime"}
    summ = {}
    for short, k in keys.items():
        c = np.array([[runs["control"][f"{s}|{m}"][k] for m in SEEDS] for s in SPLITS])
        t = np.array([[runs["w1"][f"{s}|{m}"][k] for m in SEEDS] for s in SPLITS])
        summ[short] = {"control": c.tolist(), "w1": t.tolist(), "split_delta": (t.mean(1) - c.mean(1)).tolist(),
                       "delta": float((t.mean(1) - c.mean(1)).mean())}
    crit = decide(summ["sel"]["split_delta"], summ["gen"]["delta"], summ["std"]["delta"])
    out = {"preregistration_sha256": PINS[PREREG], "protocol_sha256": PINS[PROTOCOL],
           "label": "local English-only selection EER; not official scores", "runs": runs, "summary": summ, "criteria": crit}
    write_new(OUT / "w1_evaluation.json", out)
    print(json.dumps(crit, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gate-c", "gate-a", "gate-b", "evaluate"):
        p = sub.add_parser(name); p.add_argument("--execution-approved", action="store_true")
    t = sub.add_parser("train"); t.add_argument("--split", type=int, choices=SPLITS, required=True)
    t.add_argument("--seed", type=int, choices=SEEDS, required=True); t.add_argument("--execution-approved", action="store_true")
    a = ap.parse_args()
    if not a.execution_approved:
        raise SystemExit("refusing: --execution-approved is required (pass only after explicit user approval of this step)")
    verify_pins()
    return {"gate-c": cmd_gate_c, "gate-a": cmd_gate_a, "gate-b": cmd_gate_b, "train": cmd_train, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
